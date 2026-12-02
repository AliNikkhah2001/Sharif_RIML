"""Explicit, read-only Kaggle status/logs/files/quota and output retrieval.

Examples (after a separately approved run):
  python src/kaggle_monitor.py status OWNER/SLUG/VERSION
  python src/kaggle_monitor.py output OWNER/SLUG/VERSION --destination /safe/new/path
  python src/kaggle_monitor.py verify /safe/new/path/RUN_ID
Output is from Kaggle's documented kernel output interface; verify version and
completeness manually, especially if the server returns only the latest run.
Retrieval can fail or be partial and never implies retention by Kaggle.
"""
import argparse
from pathlib import Path

try:
    from .kaggle_workflow import run_cli, verify_run
except ImportError:
    from kaggle_workflow import run_cli, verify_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "logs", "files", "quota", "output", "verify"))
    parser.add_argument("target", nargs="?", help="owner/slug[/version], or run directory for verify")
    parser.add_argument("--destination", type=Path, help="new local directory for downloaded outputs")
    args = parser.parse_args()
    if args.action == "verify":
        if not args.target or args.destination:
            parser.error("verify requires a run directory and no destination")
        print(verify_run(args.target))
        return
    if args.action != "quota" and not args.target:
        parser.error("a kernel reference is required")
    result = run_cli(args.action, kernel=args.target, destination=args.destination)
    print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="")
    if args.action == "output":
        print("\nDownload requested; locate and verify the run manifest, version, and complete inventory locally.")


if __name__ == "__main__":
    main()
