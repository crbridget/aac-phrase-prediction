"""Print the totals from the app's usage log (written by demo.py --log).

    uv run scripts/usage_report.py              her log: data/usage.db
    uv run scripts/usage_report.py --public     the public demo's log

Prints numbers only, never what she said. To read the messages themselves,
open the file with any SQLite tool, e.g. `sqlite3 data/usage.db`.
"""

import argparse

from aac.app.build import ROOT
from aac.app.usage import UsageLog
from aac.evaluation.harness import TAP_SECONDS

LOGS = {False: ROOT / "data" / "usage.db", True: ROOT / "data" / "usage_public.db"}


def main():
    """Read the log and print savings, speed, and which buttons she uses."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--public", action="store_true", help="the public demo's log")
    args = parser.parse_args()

    path = LOGS[args.public]
    if not path.exists():
        raise SystemExit(f"No log at {path.relative_to(ROOT)}: start the app with --log first.")
    s = UsageLog(path).summary()  # no mode: opens for reading, starts no session

    def show(x, fmt):
        return "-" if x is None else fmt.format(x)

    print(f"Log: {path.relative_to(ROOT)}")
    print(f"  messages spoken      {s.spoken}   (cleared without speaking: {s.abandoned})")
    print(f"  keystroke savings    {show(s.ksr, '{:.1%}')}")
    print(f"  words per minute     {show(s.words_per_minute, '{:.1f}')}")
    print(f"  seconds per tap      {show(s.seconds_per_tap, '{:.2f}')}   (the harness assumes {TAP_SECONDS})")
    print("  taps by kind         " + ", ".join(f"{k} {n}" for k, n in s.taps_by_kind.items()))
    print("  picks by grid slot   " + ", ".join(f"#{k + 1}: {n}" for k, n in s.picks_by_slot.items()))
    for run in s.runs:
        print(f"  runs                 {run}")


if __name__ == "__main__":
    main()
