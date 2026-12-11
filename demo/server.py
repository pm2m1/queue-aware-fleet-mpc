"""Demo server: works offline, standard library only (plus our simulator).

    source env.sh
    python -W ignore demo/server.py            # then open http://localhost:8007

Serves demo/index.html and the recorded episodes in demo/data/, and runs brand-new episodes live on the real simulator
(/api/live: all five controllers in parallel, one process each, streamed step by step as server-sent events).
"""
import os, sys, json, argparse, multiprocessing as mp, queue, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
HEAD = (b'<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        b'<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">'
        b'<style>:root{padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}[hidden]{display:none!important}</style>'
        b'</head><body>\n')
LIVE_LOCK = threading.Lock()


def _worker(city, regime, seed, pol, q):
    try:
        from demo.sim_stream import stream_episode
        for kind, x in stream_episode(city, regime, seed, pol):
            if kind == "step": q.put(("step", pol, x))
        q.put(("end", pol, None))
    except Exception as e:  # report and finish this controller
        q.put(("error", pol, repr(e)))


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, code, body, ctype):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path); p = u.path
        if p in ("/", "/index.html"):
            return self._send(200, HEAD + open(os.path.join(HERE, "index.html"), "rb").read() + b"\n</body></html>", "text/html; charset=utf-8")
        if p.startswith("/data/") and p.endswith(".json") and "/" not in p[6:]:
            f = os.path.join(HERE, "data", p[6:])
            if os.path.exists(f): return self._send(200, open(f, "rb").read(), "application/json")
            return self._send(404, b"not found", "text/plain")
        if p == "/api/ping": return self._send(200, b'{"ok":true}', "application/json")
        if p == "/api/live": return self.live(parse_qs(u.query))
        return self._send(404, b"not found", "text/plain")

    def live(self, qs):
        from demo.sim_stream import POLICY_ORDER, REGIMES, CITIES
        city = qs.get("city", ["brooklyn"])[0]; regime = qs.get("regime", ["surge"])[0]
        try: seed = int(qs.get("seed", ["4242"])[0])
        except ValueError: seed = 4242
        if city not in CITIES or regime not in REGIMES: return self._send(400, b"bad city or regime", "text/plain")
        if not LIVE_LOCK.acquire(blocking=False): return self._send(409, b"a live run is already going", "text/plain")
        try:
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-store")
            self.end_headers()
            ctx = mp.get_context("spawn"); q = ctx.Queue()
            procs = [ctx.Process(target=_worker, args=(city, regime, seed, p, q), daemon=True) for p in POLICY_ORDER]
            for pr in procs: pr.start()
            left = len(procs)
            while left:
                try: kind, pol, x = q.get(timeout=600)
                except queue.Empty: break
                if kind == "step": msg = f"event: step\ndata: {json.dumps({'policy': pol, 'frame': x})}\n\n"
                else:
                    left -= 1
                    if kind == "error": print(f"live run: {pol} failed: {x}", flush=True)
                    continue
                self.wfile.write(msg.encode()); self.wfile.flush()
            self.wfile.write(b"event: done\ndata: {}\n\n"); self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            for pr in locals().get("procs", []):
                if pr.is_alive(): pr.terminate()
            LIVE_LOCK.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8007); a = ap.parse_args()
    if not os.environ.get("RL4AMOD_DIR"): print("Note: RL4AMOD_DIR not set (run `source env.sh`); live runs will fail, replays work.")
    missing = [c for c in ("brooklyn", "shenzhen") if not os.path.exists(os.path.join(HERE, "data", f"{c}.json"))]
    if missing: print("Missing recorded episodes for:", ", ".join(missing), "-> run demo/precompute.py --city <city>")
    print(f"Demo running: open http://localhost:{a.port}   (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
