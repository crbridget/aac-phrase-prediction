"""Run the app: an iPad-style keyboard with predictions, in the browser.

    uv run scripts/demo.py              her messages (private), this computer only
    uv run scripts/demo.py --public     no private data: safe to share your screen
    uv run scripts/demo.py --lan        open it on her iPad over home Wi-Fi
    uv run scripts/demo.py --log        also save every message and tap to data/usage.db

The server listens on this computer only (127.0.0.1); her messages never
leave it. --lan makes it reachable from the local network, so it requires a
secret link (printed when it starts); use it only on a trusted home network
and stop it afterwards.

--log keeps a local SQLite log of real use (see src/aac/app/usage.py); in
public mode it goes to data/usage_public.db, apart from hers. See the totals
with scripts/usage_report.py.

The API docs are at /api/docs (not with --lan).
"""

import argparse
import secrets
import socket
import webbrowser

import uvicorn

from aac.app.build import MODES, ROOT, build_predictor
from aac.app.server import create_app
from aac.app.usage import UsageLog

LOGS = {"private": ROOT / "data" / "usage.db", "public": ROOT / "data" / "usage_public.db"}


def lan_ip() -> str:
    """This computer's address on the local network (no packets are sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]


def main():
    """Build the predictor, start the server and open the page."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--public", action="store_true",
                        help="no private data: sample phrases and the Imagine-only model")
    parser.add_argument("--setup", help="a setup name from evaluation/setups.py (default: the main one)")
    parser.add_argument("--train-only", action="store_true",
                        help="private mode: use her train split instead of all her messages")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    parser.add_argument("--lan", action="store_true",
                        help="let devices on the same Wi-Fi open it (e.g. her iPad), with a secret link")
    parser.add_argument("--log", action="store_true",
                        help="save every message and tap to a local SQLite file in data/")
    args = parser.parse_args()

    mode = MODES[1] if args.public else MODES[0]
    print(f"Loading the {mode} predictor...")
    predictor, n_phrases = build_predictor(mode, args.setup, args.train_only)
    print(f"{predictor.name}: {n_phrases} phrases ({mode} mode)")

    token = secrets.token_urlsafe(8) if args.lan else None
    usage = UsageLog(LOGS[mode], mode, predictor.name) if args.log else None
    if usage:
        print(f"Logging messages and taps to {usage.path.relative_to(ROOT)}")
    app = create_app(predictor, mode, n_phrases, token, usage)
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    if args.lan:
        url = f"http://{lan_ip()}:{args.port}/?t={token}"
        print(f"On her iPad (same Wi-Fi), open in Safari:\n\n    {url}\n")
        print("Anyone on this Wi-Fi with the link can use it: home network only.")
        print("If macOS asks whether Python may accept incoming connections, allow it.")
    else:
        url = f"http://127.0.0.1:{args.port}/"
        print(f"Open {url}   (API docs: {url}api/docs)")
    print("Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    # access_log off: request URLs never reach the terminal
    uvicorn.run(app, host=host, port=args.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
