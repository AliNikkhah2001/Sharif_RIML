"""Monitor the explicitly launched first Kaggle smoke run; never submit or retry.

Run with the same authenticated Kaggle configuration used for submission. This
observer is not a watchdog and cannot enforce or guarantee a quota or stop.
"""
from pathlib import Path
import subprocess
import sys
import time

KERNEL = "alinikkhah2001/sd-turbo-research-gpu-smoke"
DESTINATION = Path("artifacts/kaggle_sd_turbo_smoke_v2")
TERMINAL = ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED")


def command(*args):
    return subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=30)


def main():
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        try:
            result = command("kernels", "status", KERNEL)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print("Status check failed:", type(exc).__name__, flush=True)
            time.sleep(30)
            continue
        status = result.stdout.strip()
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), status or "status unavailable", flush=True)
        if result.returncode == 0 and any(state in status for state in TERMINAL):
            DESTINATION.mkdir(parents=True, exist_ok=False)
            for args, filename in [(('kernels', 'logs', KERNEL), 'execution.log'),
                                   (('quota',), 'quota_after.txt')]:
                item = command(*args)
                (DESTINATION / filename).write_text(item.stdout, encoding="utf-8")
                if item.returncode:
                    print("Command failed:", args[0], args[1] if len(args) > 1 else "", flush=True)
            download = command("kernels", "output", KERNEL, "--path", str(DESTINATION / "output"))
            print("Output retrieval exit:", download.returncode, download.stdout.strip(), flush=True)
            if download.returncode:
                print(download.stderr, file=sys.stderr, flush=True)
                return 1
            return 0 if "COMPLETE" in status else 2
        time.sleep(30)
    print("Monitoring timed out: investigate actual run status and quota manually.", flush=True)
    return 3


if __name__ == "__main__":
    sys.exit(main())
