"""Demo web app: analyse an email by hand, and watch the real-time mailbox routing.

Run from the project root, then open http://127.0.0.1:5000
    .venv/bin/python -m firewall.app
"""

import argparse
import shutil
import threading
import time
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request

from .engine import Firewall
from .realtime import MailboxWatcher

SAMPLES = Path(__file__).resolve().parent / "samples"

app = Flask(__name__)
fw = None
watcher = None


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/analyze")
def analyze():
    raw = (request.get_json(silent=True) or {}).get("raw", "")
    if not raw.strip():
        abort(400, "empty email")
    return jsonify(fw.analyze_raw(raw))


@app.get("/api/samples")
def samples():
    return jsonify([p.name for p in sorted(SAMPLES.glob("*.eml"))])


@app.get("/api/samples/<name>")
def sample(name):
    path = SAMPLES / Path(name).name
    if not path.exists():
        abort(404)
    return path.read_text(encoding="utf-8")


@app.post("/api/simulate")
def simulate():
    """Drop every sample into mailbox/incoming, one every 0.8 s, like a mail server would."""
    def drop():
        for p in sorted(SAMPLES.glob("*.eml")):
            dest = watcher.root / "incoming" / f"{int(time.time() * 1000)}_{p.name}"
            tmp = dest.with_suffix(".tmp")
            shutil.copy(p, tmp)
            tmp.rename(dest)
            time.sleep(0.8)
    threading.Thread(target=drop, daemon=True).start()
    return jsonify({"queued": len(list(SAMPLES.glob("*.eml")))})


@app.get("/api/feed")
def feed():
    return jsonify({"counts": watcher.counts(), "events": watcher.recent(30)})


def main():
    global fw, watcher
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    print("Loading models ...", flush=True)
    fw = Firewall.load()
    watcher = MailboxWatcher(fw)
    threading.Thread(target=watcher.run, daemon=True).start()
    app.run(host="127.0.0.1", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
