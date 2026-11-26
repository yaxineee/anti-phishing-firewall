"""Real-time mode: watch a mail drop folder and route each new email.

    mailbox/incoming/    the mail server (or the demo) drops .eml files here
    mailbox/inbox/       DELIVER
    mailbox/review/      REVIEW      (held for an administrator)
    mailbox/quarantine/  QUARANTINE  (never reaches the user)
    mailbox/log.jsonl    one JSON verdict per processed email

Run from the project root:
    .venv/bin/python -m firewall.realtime            # watches until Ctrl+C
    cp firewall/samples/*.eml mailbox/incoming/      # in another terminal
"""

import argparse
import json
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

from common.paths import ROOT

MAILBOX = ROOT / "mailbox"
FOLDERS = {"DELIVER": "inbox", "REVIEW": "review", "QUARANTINE": "quarantine"}


class MailboxWatcher:
    def __init__(self, firewall, root=MAILBOX, poll_seconds=0.5):
        self.fw = firewall
        self.root = Path(root)
        self.poll_seconds = poll_seconds
        self.lock = threading.Lock()
        for d in ["incoming", *FOLDERS.values()]:
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.log_path = self.root / "log.jsonl"

    def process(self, path):
        verdict = self.fw.analyze_raw(path.read_bytes())
        dest = self.root / FOLDERS[verdict["action"]] / path.name
        if dest.exists():
            dest = dest.with_name(f"{dest.stem}_{int(time.time() * 1000)}{dest.suffix}")
        shutil.move(str(path), dest)
        entry = {"time": datetime.now().isoformat(timespec="seconds"), "file": dest.name,
                 "folder": dest.parent.name, **verdict}
        with self.lock, self.log_path.open("a") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def process_pending(self):
        done = []
        for path in sorted((self.root / "incoming").glob("*.eml")):
            # Skip files still being written (size changing between two polls).
            size = path.stat().st_size
            time.sleep(0.05)
            if path.exists() and path.stat().st_size == size:
                done.append(self.process(path))
        return done

    def run(self, stop_event=None):
        while not (stop_event and stop_event.is_set()):
            for e in self.process_pending():
                print(f"[{e['time']}] {e['action']:10s} {e['score']:.3f}  "
                      f"{(e['subject'] or '')[:60]}  ({e['latency_ms']['total']:.0f} ms)", flush=True)
            time.sleep(self.poll_seconds)

    def recent(self, n=50):
        if not self.log_path.exists():
            return []
        with self.lock:
            lines = self.log_path.read_text().splitlines()[-n:]
        return [json.loads(line) for line in reversed(lines)]

    def counts(self):
        return {d: len(list((self.root / d).glob("*.eml"))) for d in ["incoming", *FOLDERS.values()]}


def main():
    from .engine import Firewall

    ap = argparse.ArgumentParser(description="Watch mailbox/incoming and route new emails")
    ap.add_argument("--root", default=str(MAILBOX))
    args = ap.parse_args()
    print("Loading models ...", flush=True)
    watcher = MailboxWatcher(Firewall.load(), args.root)
    print(f"Watching {watcher.root / 'incoming'} (Ctrl+C to stop)", flush=True)
    try:
        watcher.run()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
