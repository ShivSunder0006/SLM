"""Download the newest complete checkpoint from the private HF Hub repo.

    python scripts/fetch_checkpoint.py --repo-id <user>/edgelm-ckpt --dest /kaggle/working/ckpt

The token comes from the HF_TOKEN environment variable (Kaggle Secrets), never from arguments.
Prints the local path; exits 1 if the repo holds no complete checkpoint.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from edgelm.training.hub_sync import HubSync


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--dest", required=True, type=Path)
    args = p.parse_args(argv)

    hub = HubSync(args.repo_id, token=os.environ.get("HF_TOKEN"))
    try:
        path = hub.download_latest(args.dest)
    finally:
        hub.close()
    if path is None:
        print(f"no complete checkpoint in {args.repo_id}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
