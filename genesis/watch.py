"""watch.py — LIVE browser dashboard for a training run. No files pile up, no wandb.

Start it in a second terminal while PAIRED (or any run) trains; it reads the checkpoint that training
overwrites every few iters and shows, in your browser, the CURRENT agent solving fresh mazes plus the
live learning curve. The page auto-refreshes, so you watch the bot improve in real time.

  python -m genesis.watch                                   # defaults to runs/paired/protag_ckpt
  python -m genesis.watch runs/paired/protag_ckpt --fog
  python -m genesis.watch runs/curriculum/rung4_ckpt --fog --port 8000
  python -m genesis.watch ... --host 0.0.0.0                # also reachable from other devices on wifi

Then open http://localhost:8000 . Nothing is written to disk — episodes are rendered in memory.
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

from genesis.instrument import load_checkpoint
from genesis.render import episode_gif_bytes
from genesis.visualize import _cfg_from_meta, rollout_states

_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>GENESIS — live</title>
<style>
 body{background:#111;color:#eee;font-family:system-ui,sans-serif;margin:0;padding:24px;text-align:center}
 h1{font-weight:600;letter-spacing:.02em} .sub{color:#9aa;margin-top:-8px}
 .row{display:flex;gap:24px;justify-content:center;flex-wrap:wrap;margin-top:16px}
 .card{background:#1b1b1b;border:1px solid #333;border-radius:12px;padding:14px}
 img{border-radius:8px;background:#000;max-width:92vw} .k{color:#7fd1a0} #status{margin-top:10px;color:#bcd}
</style></head><body>
 <h1>GENESIS — watching the bot</h1>
 <div class="sub">__CKPT__ · each replay plays to the end, then the next episode loads · nothing saved</div>
 <div id="status">connecting…</div>
 <div class="row">
   <div class="card"><div>current agent solving a fresh maze</div><img id="ep" width="440" height="440"></div>
   <div class="card"><div>learning curve</div><img id="cv" width="440" height="330"></div>
 </div>
<script>
 const every=__EVERY__;
 function bust(u){return u+'?t='+Date.now();}
 function refreshMeta(){
   document.getElementById('cv').src=bust('/curve.png');
   fetch(bust('/status')).then(r=>r.json()).then(d=>{
     document.getElementById('status').innerHTML =
       'iter <span class=k>'+(d.update??'—')+'</span> · protagonist success <span class=k>'+
       (d.success!=null?(100*d.success).toFixed(1)+'%':'—')+'</span> · mean regret <span class=k>'+
       (d.regret!=null?d.regret.toFixed(2):'—')+'</span>';
   }).catch(()=>{document.getElementById('status').innerText='waiting for a checkpoint…';});
 }
 // episode loop: fetch a replay, let it PLAY TO THE END (server reports its duration in
 // X-Playback-Ms), only then fetch the next episode — no more mid-scene restarts.
 async function loopEp(){
   let wait = 3000;
   try{
     const r = await fetch(bust('/episode.gif'));
     const ms = parseInt(r.headers.get('X-Playback-Ms')) || 8000;
     const b = await r.blob();
     if(b.size > 0){
       const img = document.getElementById('ep');
       if(img.dataset.old) URL.revokeObjectURL(img.dataset.old);
       const u = URL.createObjectURL(b);
       img.src = u; img.dataset.old = u;
       wait = ms + 300;
     }
   }catch(e){}
   setTimeout(loopEp, wait);
 }
 refreshMeta(); loopEp(); setInterval(refreshMeta, every*1000);
</script></body></html>"""


class _Live:
    """Loads the checkpoint and reloads it whenever training overwrites it (by net.eqx mtime)."""

    def __init__(self, ckpt, fog):
        self.ckpt, self.fog = ckpt, fog
        self.metrics = os.path.join(os.path.dirname(ckpt.rstrip("/")), "metrics.jsonl")
        self._mtime = None
        self._net = self._norm = self._cfg = self._meta = None
        self._render_lock = threading.Lock()   # serializes jax/matplotlib rendering
        self._cache_lock = threading.Lock()    # tiny: protects the cache pointer only
        self._cache = None            # last rendered (gif, ms) — served instantly, never blocks
        self._prefetching = False     # a background render is in flight

    def _maybe_reload(self):
        p = os.path.join(self.ckpt, "net.eqx")
        if not os.path.exists(p):
            return False
        mt = os.path.getmtime(p)
        if mt != self._mtime:
            self._net, self._norm, self._meta = load_checkpoint(self.ckpt)
            self._cfg = _cfg_from_meta(self._meta)
            self._mtime = mt
        return True

    def _render_episode(self):
        """Roll + render one representative episode. Caller must hold self._render_lock."""
        # A random maze can spawn the agent right next to the goal -> a trivial 3-step solve that
        # looks like "nothing happened". Search a few mazes and show a REPRESENTATIVE one: prefer
        # a SOLVED episode where the agent actually travelled a distance; else the longest attempt.
        base = int(time.time() * 1000) & 0x7fffffff
        best = None
        for t in range(4):
            cand, reached = rollout_states(self._net, self._norm, self._cfg,
                                           jax.random.PRNGKey((base + t) & 0x7fffffff))
            s0 = cand[0]
            dist = int(abs(s0.agent_pos[0] - s0.goal_pos[0]) + abs(s0.agent_pos[1] - s0.goal_pos[1]))
            # rank: solved-and-not-trivial first, then by distance travelled
            score = (1 if (reached and dist >= 8) else 0, dist)
            if best is None or score > best[0]:
                best = (score, cand, reached, dist)
        _, states, reached, dist = best
        fog = self.fog and self._cfg.fog_enabled
        grid = f"{self._cfg.height}x{self._cfg.width}{' fog' if self._cfg.fog_enabled else ''}"
        tag = f"{grid} · start {dist} away · {'SOLVED' if reached else 'searching'} in {len(states) - 1}"
        return episode_gif_bytes(states, fps=6, show_fog=fog, title=tag)  # (bytes, playback_ms)

    def _prefetch(self):
        """Background render of the NEXT episode, so the page never waits between replays."""
        try:
            with self._render_lock:
                if self._maybe_reload():
                    out = self._render_episode()
                    with self._cache_lock:
                        self._cache = out
        finally:
            self._prefetching = False

    def _kick_prefetch(self):
        if not self._prefetching:
            self._prefetching = True
            threading.Thread(target=self._prefetch, daemon=True).start()

    def episode_gif(self):
        # serve the newest pre-rendered episode INSTANTLY (never blocks on a render in progress);
        # if the background render hasn't finished, the same replay repeats once — better than a
        # frozen page. Only the very first request renders synchronously.
        with self._cache_lock:
            cached = self._cache
        if cached is not None:
            self._kick_prefetch()
            return cached
        with self._render_lock:
            if not self._maybe_reload():
                return None
            out = self._render_episode()
        with self._cache_lock:
            self._cache = out
        self._kick_prefetch()
        return out

    def status(self):
        upd = self._meta.get("update") if self._meta else None
        succ = reg = None
        if os.path.exists(self.metrics):
            try:
                last = json.loads(open(self.metrics).read().strip().splitlines()[-1])
                succ = last.get("protag_success", last.get("greedy_success"))
                reg = last.get("mean_regret")
                upd = last.get("step", upd)
            except Exception:
                pass
        return {"update": upd, "success": succ, "regret": reg}

    def curve_png(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs, ys = [], []
        if os.path.exists(self.metrics):
            for line in open(self.metrics):
                try:
                    d = json.loads(line)
                    y = d.get("protag_success", d.get("greedy_success"))
                    if y is not None:
                        xs.append(d.get("step", len(xs))); ys.append(100 * y)
                except Exception:
                    pass
        fig, ax = plt.subplots(figsize=(5, 3.6))
        ax.plot(xs, ys, "-o", color="#2ca02c", ms=3)
        ax.set_xlabel("iter"); ax.set_ylabel("protagonist success %"); ax.set_ylim(0, 100)
        ax.grid(alpha=0.3); fig.tight_layout()
        buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=90); plt.close(fig)
        return buf.getvalue()


def _handler(live, every):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, body, ctype, headers=None):
            self.send_response(200); self.send_header("Content-Type", ctype)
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
            elif path == "/episode.gif":
                res = live.episode_gif()
                if res is None:
                    self._send(b"", "image/gif")
                else:
                    gif, ms = res
                    self._send(gif, "image/gif", {"X-Playback-Ms": str(ms)})
            elif path == "/curve.png":
                self._send(live.curve_png(), "image/png")
            elif path == "/status":
                self._send(json.dumps(live.status()).encode(), "application/json")
            else:
                self.send_response(404); self.end_headers()
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default="runs/paired/protag_ckpt")
    ap.add_argument("--fog", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--every", type=int, default=8, help="page refresh seconds")
    args = ap.parse_args()

    live = _Live(args.ckpt, args.fog)
    server = ThreadingHTTPServer((args.host, args.port), _handler(live, args.every))
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}"
    print(f"GENESIS live dashboard: {url}   (watching {args.ckpt}; Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
        os._exit(0)  # hard-exit: a daemon thread may be mid-render (jax); normal teardown aborts


if __name__ == "__main__":
    main()
