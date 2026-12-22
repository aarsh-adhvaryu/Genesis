"""watch.py - live browser dashboard for a training run.

    python -m genesis.watch runs/32/ckpt --fog        then open http://localhost:8000

Start it in a second terminal while training runs. It reads the checkpoint that training keeps
overwriting and shows three episode replays, the learning curve, and how often each action is used on
new maps, split into solved and failed episodes. It writes nothing to disk. The first picture takes
about a minute because JAX has to compile.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jax
import jax.numpy as jnp
import numpy as np

from genesis.env import ACTION_NAMES, N_ACTIONS, reset, step
from genesis.render import episode_gif_bytes
from genesis.runs import load_checkpoint
from genesis.train import greedy_action


def _rollout_states(net, norm, cfg, key):
    """One episode with the controller's best actions -> (the state at every step, solved)."""
    jit_step = jax.jit(step, static_argnums=2)
    act = jax.jit(greedy_action, static_argnums=2)
    state = jax.jit(reset, static_argnums=1)(key, cfg)
    states, solved = [state], bool(jnp.all(state.agent_pos == state.goal_pos))
    for _ in range(cfg.max_steps):
        if solved:
            break
        state, reward, done = jit_step(state, act(net, state, cfg, norm), cfg)
        states.append(state)
        if bool(done):
            solved = bool(reward > 0)
            break
    return states, solved


def _collect_actions(net, norm, cfg, key, n_episodes):
    """(T, N) arrays of action, done and reward over `n_episodes` new maps."""
    states = jax.vmap(reset, in_axes=(0, None))(jax.random.split(key, n_episodes), cfg)

    def body(states, _):
        actions = jax.vmap(greedy_action, in_axes=(None, 0, None, None))(net, states, cfg, norm)
        states, reward, done = jax.vmap(step, in_axes=(0, 0, None))(states, actions, cfg)
        return states, (actions, done, reward)

    _, out = jax.lax.scan(body, states, None, length=cfg.max_steps)
    return out


_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>GENESIS — live</title>
<style>
 body{background:#111;color:#eee;font-family:system-ui,sans-serif;margin:0;padding:20px;text-align:center}
 h1{font-weight:600;letter-spacing:.02em;margin:4px 0} .sub{color:#9aa}
 .row{display:flex;gap:18px;justify-content:center;flex-wrap:wrap;margin-top:14px}
 .card{background:#1b1b1b;border:1px solid #333;border-radius:12px;padding:12px}
 .card h3{margin:2px 0 8px;font-size:14px;color:#cde;font-weight:600}
 img{border-radius:8px;background:#000;max-width:92vw}
 .cap{color:#9ab;font-size:12px;margin-top:6px;min-height:15px}
 .k{color:#7fd1a0} #status{margin-top:8px;color:#bcd}
 .bars{width:340px;text-align:left;font-size:12px}
 .bar{display:flex;align-items:center;margin:3px 0}
 .bar .nm{width:110px;color:#cde} .bar .tr{flex:1;background:#262626;border-radius:4px;height:13px}
 .bar .fl{background:#2ca02c;height:13px;border-radius:4px} .bar .pc{width:44px;text-align:right;color:#9ab}
 .split{font-size:12px;color:#bcd;text-align:left;margin-top:8px;line-height:1.5}
 .warn{color:#e0b060}
</style></head><body>
 <h1>GENESIS</h1>
 <div class="sub">__CKPT__ · replays play to the end · analytics over a fresh eval batch · first render ~1 min</div>
 <div id="status">connecting…</div>
 <div class="row" id="eps">
   <div class="card"><h3 id="t0">episode A</h3><img id="ep0" width="360" height="360"><div class="cap" id="c0">rendering…</div></div>
   <div class="card"><h3 id="t1">episode B</h3><img id="ep1" width="360" height="360"><div class="cap" id="c1">rendering…</div></div>
   <div class="card"><h3 id="t2">episode C</h3><img id="ep2" width="360" height="360"><div class="cap" id="c2">rendering…</div></div>
 </div>
 <div class="row">
   <div class="card"><h3>learning curve</h3><img id="cv" width="420" height="315"></div>
   <div class="card"><h3>action usage (fresh eval batch)</h3><div class="bars" id="bars">computing…</div>
     <div class="split" id="split"></div></div>
 </div>
<script>
 const every=__EVERY__;
 function bust(u){return u+'?t='+Date.now();}
 async function loopCard(i){
   let wait = 5000;
   try{
     const r = await fetch(bust('/ep/'+i+'.gif'));
     if(r.ok){
       const ms = parseInt(r.headers.get('X-Playback-Ms'))||8000;
       const title = r.headers.get('X-Title')||'';
       const b = await r.blob();
       if(b.size>0){
         const img=document.getElementById('ep'+i);
         if(img.dataset.old) URL.revokeObjectURL(img.dataset.old);
         const u=URL.createObjectURL(b); img.src=u; img.dataset.old=u;
         document.getElementById('c'+i).innerText = title;
         wait = ms + 400;
       }
     }
   }catch(e){}
   setTimeout(()=>loopCard(i), wait);
 }
 function refreshMeta(){
   document.getElementById('cv').src=bust('/curve.png');
   fetch(bust('/status')).then(r=>r.json()).then(d=>{
     const lr = d.lr!=null ? ' · lr <span class=k>'+d.lr.toExponential(2)+'</span>' : '';
     const ent = d.entropy!=null ? ' · entropy <span class=k>'+d.entropy.toFixed(2)+'</span>' : '';
     document.getElementById('status').innerHTML =
       'update <span class=k>'+(d.update??'—')+'</span> · success <span class=k>'+
       (d.success!=null?(100*d.success).toFixed(1)+'%':'—')+'</span>'+lr+ent+
       ' · envs <span class=k>'+(d.n_envs??'—')+'</span> · eval batch <span class=k>'+
       (d.eval_eps??'—')+'</span>';
   }).catch(()=>{document.getElementById('status').innerText='waiting for a checkpoint…';});
   fetch(bust('/actions')).then(r=>r.json()).then(d=>{
     if(!d.usage) return;
     let h='';
     for(const [nm,pc] of d.usage){
       h+='<div class=bar><div class=nm>'+nm+'</div><div class=tr><div class=fl style="width:'+
          Math.max(1,Math.round(100*pc/d.usage[0][1]))+'%"></div></div><div class=pc>'+pc.toFixed(1)+'%</div></div>';
     }
     document.getElementById('bars').innerHTML=h;
     let s='<b>'+d.n_eps+' fresh episodes · solved '+d.solved+' ('+(100*d.success_rate).toFixed(0)+'%)</b><br>';
     s+='SOLVED top: '+d.solved_top+'<br>FAILED top: '+d.failed_top+'<br>';
     s+='distinct actions/episode: mean '+d.diversity_mean.toFixed(1)+' · ≥3 in '+(100*d.diversity_ge3).toFixed(0)+'% of episodes<br>';
     if(d.never.length) s+='<span class=warn>never used: '+d.never.join(', ')+'</span>';
     document.getElementById('split').innerHTML=s;
   }).catch(()=>{});
 }
 loopCard(0); loopCard(1); loopCard(2);
 refreshMeta(); setInterval(refreshMeta, every*1000);
</script></body></html>"""


class _Live:
    """Single background worker keeps caches (episode gifs, action stats) warm off the latest
    checkpoint; HTTP requests only ever read caches, so they return instantly."""

    def __init__(self, ckpt, fog, *, n_show=3, actions_every=150, action_eps=96):
        self.ckpt, self.fog = ckpt, fog
        self.n_show, self.actions_every, self.action_eps = n_show, actions_every, action_eps
        self.metrics = os.path.join(os.path.dirname(ckpt.rstrip("/")), "metrics.jsonl")
        self.run_cfg = os.path.join(os.path.dirname(ckpt.rstrip("/")), "config.json")
        self._mtime = None
        self._net = self._norm = self._cfg = self._meta = None
        self._cache_lock = threading.Lock()
        self._episodes = []          # [(gif_bytes, playback_ms, ascii_title), ...]
        self._actions = None           # analytics dict (JSON-ready)
        self._actions_t = 0.0

    # ------------------------------------------------------------------ checkpoint + worker
    def _maybe_reload(self):
        p = os.path.join(self.ckpt, "net.eqx")
        if not os.path.exists(p):
            return False
        mt = os.path.getmtime(p)
        if mt != self._mtime:
            self._net, self._norm, self._meta, self._cfg = load_checkpoint(self.ckpt)
            self._mtime = mt
        return True

    def start_worker(self):
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        while True:
            try:
                if self._maybe_reload():
                    eps = self._render_episode_set()
                    with self._cache_lock:
                        self._episodes = eps
                    if time.time() - self._actions_t > self.actions_every:
                        stats = self._action_stats()
                        with self._cache_lock:
                            self._actions = stats
                        self._actions_t = time.time()
                time.sleep(2)
            except Exception as e:  # keep the dashboard alive through transient errors
                print(f"[watch] worker error: {type(e).__name__}: {e}")
                time.sleep(5)

    # ------------------------------------------------------------------ episode replays
    def _render_episode_set(self):
        """Roll 6 new maps, rank by how informative they are, render the top n_show as GIFs."""
        base = int(time.time() * 1000) & 0x7fffffff
        cands = []
        for t in range(6):
            states, reached = _rollout_states(self._net, self._norm, self._cfg,
                                              jax.random.PRNGKey((base + t) & 0x7fffffff))
            s0 = states[0]
            dist = int(abs(s0.agent_pos[0] - s0.goal_pos[0]) + abs(s0.agent_pos[1] - s0.goal_pos[1]))
            # informative = solved after a real journey; then long struggles; then the rest
            score = (1 if (reached and dist >= 8) else 0, dist + len(states) / 10)
            cands.append((score, states, reached, dist))
        cands.sort(key=lambda c: c[0], reverse=True)

        fog = self.fog and self._cfg.fog_enabled
        grid = f"{self._cfg.height}x{self._cfg.width}{' fog' if self._cfg.fog_enabled else ''}"
        out = []
        for _, states, reached, dist in cands[: self.n_show]:
            title = (f"{grid} | start {dist} away | "
                     f"{'SOLVED' if reached else 'searching'} in {len(states) - 1} steps")
            gif, ms = episode_gif_bytes(states, fps=6, show_fog=fog, title=title, max_frames=48)
            out.append((gif, ms, title))
        return out

    # ------------------------------------------------------------------ action usage
    def _action_stats(self):
        """Fresh greedy eval batch -> usage %, solved/failed split, diversity, never-used."""
        key = jax.random.PRNGKey(int(time.time()) & 0x7fffffff)
        action, done, rew = (np.asarray(x) for x in _collect_actions(
            self._net, self._norm, self._cfg, key, self.action_eps))
        T, N = action.shape
        first_done = np.argmax(done, axis=0)
        first_done[~done.any(axis=0)] = T - 1
        active = np.arange(T)[:, None] <= first_done[None, :]
        solved = ((rew > 0) & done & active).any(axis=0)

        counts = np.bincount(action[active], minlength=N_ACTIONS)
        total = max(int(counts.sum()), 1)
        usage = [[ACTION_NAMES[i], 100.0 * counts[i] / total]
                 for i in np.argsort(-counts) if counts[i] > 0]
        never = [ACTION_NAMES[i] for i in range(N_ACTIONS) if counts[i] == 0]

        def top_str(mask):
            if mask.sum() == 0:
                return "-"
            c = np.bincount(action[:, mask][active[:, mask]], minlength=N_ACTIONS)
            tot = max(int(c.sum()), 1)
            return ", ".join(f"{ACTION_NAMES[i]} {100 * c[i] / tot:.0f}%"
                             for i in np.argsort(-c)[:4] if c[i] > 0)

        div = np.array([len(np.unique(action[active[:, j], j])) for j in range(N)])
        return {
            "n_eps": int(N), "solved": int(solved.sum()), "success_rate": float(solved.mean()),
            "usage": usage, "never": never,
            "solved_top": top_str(solved), "failed_top": top_str(~solved),
            "diversity_mean": float(div.mean()), "diversity_ge3": float((div >= 3).mean()),
        }

    # ------------------------------------------------------------------ cheap endpoints
    def episode(self, i):
        with self._cache_lock:
            return self._episodes[i] if i < len(self._episodes) else None

    def actions(self):
        with self._cache_lock:
            return self._actions

    def status(self):
        upd = self._meta.get("update") if self._meta else None
        succ = n_envs = None
        if os.path.exists(self.run_cfg):
            try:
                n_envs = json.load(open(self.run_cfg)).get("n_envs")
            except Exception:
                pass
        lr = ent = None
        if os.path.exists(self.metrics):
            try:
                last = json.loads(open(self.metrics).read().strip().splitlines()[-1])
                succ = last.get("success")
                lr = last.get("lr")
                ent = last.get("entropy")
                upd = last.get("step", upd)
            except Exception:
                pass
        return {"update": upd, "success": succ, "lr": lr, "entropy": ent,
                "n_envs": n_envs, "eval_eps": self.action_eps}

    def curve_png(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs, ys = [], []
        if os.path.exists(self.metrics):
            for line in open(self.metrics):
                try:
                    d = json.loads(line)
                    y = d.get("success")
                    if y is not None:
                        xs.append(d.get("step", len(xs)))
                        ys.append(100 * y)
                except Exception:
                    pass
        fig, ax = plt.subplots(figsize=(4.8, 3.5))
        ax.plot(xs, ys, "-o", color="#2ca02c", ms=3)
        ax.set_xlabel("update")
        ax.set_ylabel("success %")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=90)
        plt.close(fig)
        return buf.getvalue()


def _handler(live, every):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, body, ctype, headers=None, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                page = _PAGE.replace("__CKPT__", live.ckpt).replace("__EVERY__", str(every))
                self._send(page.encode(), "text/html")
            elif path.startswith("/ep/") and path.endswith(".gif"):
                try:
                    i = int(path[len("/ep/"):-len(".gif")])
                except ValueError:
                    self._send(b"", "image/gif", code=404)
                    return
                ep = live.episode(i)
                if ep is None:
                    self._send(b"", "image/gif", code=404)
                else:
                    gif, ms, title = ep
                    self._send(gif, "image/gif",
                               {"X-Playback-Ms": str(ms), "X-Title": title})
            elif path == "/curve.png":
                self._send(live.curve_png(), "image/png")
            elif path == "/actions":
                stats = live.actions()
                self._send(json.dumps(stats or {}).encode(), "application/json")
            elif path == "/status":
                self._send(json.dumps(live.status()).encode(), "application/json")
            else:
                self.send_response(404)
                self.end_headers()
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default="runs/32/ckpt")
    ap.add_argument("--fog", action="store_true", help="draw only what the robot has seen")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--every", type=int, default=10, help="status/curve/analytics refresh seconds")
    args = ap.parse_args()

    live = _Live(args.ckpt, args.fog)
    live.start_worker()
    server = ThreadingHTTPServer((args.host, args.port), _handler(live, args.every))
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}"
    print(f"GENESIS live dashboard: {url}   (watching {args.ckpt}; Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
        os._exit(0)  # hard-exit: the worker may be mid-render (jax); normal teardown aborts


if __name__ == "__main__":
    main()
