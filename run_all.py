"""Run the 37 Sanskrit-to-Hindi translation jobs in README order."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SCRIPTS = [
    "zs/translategemma_12b_it.py",
    "zs/translategemma_4b_it.py",
    "zs/gemma_3_12b_it.py",
    "zs/gemma_3_4b_it.py",
    "zs/qwen3_8b.py",
    "os/translategemma_12b_it.py",
    "os/translategemma_4b_it.py",
    "os/gemma_3_12b_it.py",
    "os/gemma_3_4b_it.py",
    "os/qwen3_8b.py",
    "fs/translategemma_12b_it.py",
    "fs/translategemma_4b_it.py",
    "fs/gemma_3_12b_it.py",
    "fs/gemma_3_4b_it.py",
    "fs/qwen3_8b.py",
    "se/r1/translategemma_12b_it.py",
    "se/r1/translategemma_4b_it.py",
    "se/r1/gemma_3_12b_it.py",
    "se/r1/gemma_3_4b_it.py",
    "se/r1/qwen3_8b.py",
    "seh/r1/translategemma_12b_it.py",
    "seh/r1/translategemma_4b_it.py",
    "seh/r1/gemma_3_12b_it.py",
    "seh/r1/gemma_3_4b_it.py",
    "seh/r1/qwen3_8b.py",
    "sh/r1/translategemma_12b_it.py",
    "sh/r1/translategemma_4b_it.py",
    "sh/r1/gemma_3_12b_it.py",
    "sh/r1/gemma_3_4b_it.py",
    "sh/r1/qwen3_8b.py",
    "she/r1/translategemma_12b_it.py",
    "she/r1/translategemma_4b_it.py",
    "she/r1/gemma_3_12b_it.py",
    "she/r1/gemma_3_4b_it.py",
    "she/r1/qwen3_8b.py",
    "nmt/madlad400_3b_mt.py",
    "nmt/madlad400_7b_mt.py",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="List jobs without loading models.")
    parser.add_argument("--start-at", type=int, default=1, help="First job number to run (1-based).")
    args = parser.parse_args()

    if not 1 <= args.start_at <= len(SCRIPTS):
        parser.error(f"--start-at must be between 1 and {len(SCRIPTS)}")

    jobs = SCRIPTS[args.start_at - 1:]
    for script in jobs:
        if not (ROOT / script).is_file():
            parser.error(f"Missing script: {script}")

    for number, script in enumerate(jobs, start=args.start_at):
        print(f"[{number}/{len(SCRIPTS)}] python {script}", flush=True)
        if args.dry_run:
            continue

        result = subprocess.run([sys.executable, script], cwd=ROOT)
        if result.returncode:
            print(f"Job {number} failed. Check for partial output before retrying "
                  f"with --start-at {number}.", file=sys.stderr)
            return result.returncode

    return 0


if __name__ == "__main__":
    sys.exit(main())
