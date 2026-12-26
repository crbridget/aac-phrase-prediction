"""Try the predictions in a browser: a local mock-up of the app.

Runs a small server on this machine only (127.0.0.1) and opens demo/index.html.
The page asks the server for suggestions after every tap; her messages never
leave the computer.

--lan lets an iPad on the same Wi-Fi open it, to try it on her iPad. The
server is then reachable from the local network, so it requires a secret
link (printed when it starts) and should only be run on a trusted home
network, and stopped afterwards.

By default the models use all her messages plus Imagine train, like the app
would. --train-only uses her train split instead, matching the evaluation.

    uv run python scripts/demo.py
"""

import argparse
import json
import secrets
import socket
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
from aac.evaluation.harness import CORE_WORDS
from aac.evaluation.setups import BLEND_LAMBDA, NGRAM_ORDER, build_setups
from aac.text import units

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "demo" / "index.html"
SETUP = "phrase_bank+ngram_blend:4"
K = 10


def load_her_messages(train_only: bool) -> pd.DataFrame:
    if train_only:
        return pd.read_csv(ROOT / "data" / "splits" / "train.csv")
    m = pd.read_csv(ROOT / "data" / "processed" / "messages.csv")
    is_her = m["is_her"].astype(str).str.lower().isin(["1", "true"])
    return m[is_her & (m["kind"] == "text")][["id", "timestamp", "text"]]


def load_aac() -> pd.DataFrame:
    path = ROOT / "data" / "external" / "imagine.csv"
    if not path.exists():
        raise SystemExit("Missing data/external/imagine.csv: run clean_aac_corpus.py first.")
    aac = pd.read_csv(path)
    return aac[aac["split"] == "train"]


def lan_ip() -> str:
    """This computer's address on the local network (no packets are sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]


def make_handler(predictor, token: str | None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if token and parse_qs(url.query).get("t", [""])[0] != token:
                self.send(403, "text/plain", b"forbidden")
                return
            if url.path in ("/", "/index.html"):
                self.send(200, "text/html; charset=utf-8", PAGE.read_bytes())
            elif url.path == "/api/predict":
                q = parse_qs(url.query)
                words = units(q.get("words", [""])[0])
                partial = q.get("partial", [""])[0].lower()
                suggestions = predictor.predict(words, partial, K)[:K]
                body = {
                    "core": list(CORE_WORDS),
                    "suggestions": [{"text": s.text, "insert": list(s.units),
                                     "phrase": len(s.units) > 1 or s.text.lower() != s.units[0]}
                                    for s in suggestions],
                }
                self.send(200, "application/json", json.dumps(body).encode())
            else:
                self.send(404, "text/plain", b"not found")

        def send(self, code, kind, body):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass  # keep typed text out of the terminal

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--train-only", action="store_true",
                        help="use her train split instead of all her messages")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    parser.add_argument("--lan", action="store_true",
                        help="let devices on the same Wi-Fi open it (e.g. her iPad), with a secret link")
    args = parser.parse_args()

    her = load_her_messages(args.train_only)
    predictor, = build_setups([SETUP], her, aac=load_aac(), order=NGRAM_ORDER, lam=BLEND_LAMBDA)
    print(f"{predictor.name} from {len(her)} of her messages "
          f"({'train split' if args.train_only else 'all'}) and Imagine train")

    token = secrets.token_urlsafe(8) if args.lan else None
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    server = ThreadingHTTPServer((host, args.port), make_handler(predictor, token))
    if args.lan:
        url = f"http://{lan_ip()}:{args.port}/?t={token}"
        print(f"On her iPad (same Wi-Fi), open in Safari:\n\n    {url}\n")
        print("Anyone on this Wi-Fi with the link can use it: home network only. Ctrl+C to stop.")
        print("If macOS asks whether Python may accept incoming connections, allow it.")
    else:
        url = f"http://127.0.0.1:{args.port}/"
        print(f"Open {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
