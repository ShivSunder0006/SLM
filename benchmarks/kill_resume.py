"""Kill/resume test for the Phase 5 pilot (P5-AC3), runnable unattended in a Kaggle commit run.

    python benchmarks/kill_resume.py --metrics /kaggle/working/ckpt_pilot/metrics.jsonl \\
        --kill-at-step 1100 -- torchrun --standalone --nproc_per_node=2 scripts/train.py \\
        --config configs/pilot_10m.yaml --resume auto ...

1. Launch the command after ``--``.
2. Poll ``--metrics`` until a training record reaches ``--kill-at-step``, then SIGKILL the whole
   process tree (torchrun and its workers, which torchrun puts in their own sessions). That is a
   hard kill like a dying Kaggle session: no graceful save.
3. Copy the pre-kill metrics to ``metrics_prekill.jsonl`` and write ``kill_report.json`` (the
   step at the kill and the newest complete checkpoint).
4. Relaunch the same command (it must contain ``--resume auto``) and wait for it to finish.

If the run finishes before reaching the kill step, nothing is killed and the report says so.
Exit code: the relaunched (or only) run's exit code.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

__all__ = ["last_train_step", "descendants", "kill_process_tree", "latest_complete_step"]


def last_train_step(metrics: Path) -> int | None:
    """Highest ``step`` of a training record (one with ``loss``); tolerates a torn last line."""
    metrics = Path(metrics)
    if not metrics.is_file():
        return None
    best = None
    for line in metrics.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "loss" in rec and isinstance(rec.get("step"), int):
            best = rec["step"] if best is None else max(best, rec["step"])
    return best


def latest_complete_step(ckpt_dir: Path) -> int | None:
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        return None
    steps = [
        int(p.name[5:])
        for p in ckpt_dir.iterdir()
        if p.is_dir()
        and p.name.startswith("step_")
        and p.name[5:].isdigit()
        and (p / "COMPLETE").is_file()
    ]
    return max(steps) if steps else None


def descendants(pid: int, proc_root: Path = Path("/proc")) -> list[int]:
    """All descendant pids of ``pid`` (Linux ``/proc``), children before grandchildren."""
    children: dict[int, list[int]] = {}
    for entry in proc_root.iterdir() if proc_root.is_dir() else []:
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        # "pid (comm) state ppid ..." - comm may contain spaces/parens, so split after the last ")"
        fields = stat.rsplit(")", 1)[-1].split()
        if len(fields) >= 2:
            children.setdefault(int(fields[1]), []).append(int(entry.name))
    out, frontier = [], [pid]
    while frontier:
        nxt = []
        for p in frontier:
            for c in children.get(p, []):
                out.append(c)
                nxt.append(c)
        frontier = nxt
    return out


def kill_process_tree(pid: int) -> list[int]:
    """SIGKILL ``pid`` and all its descendants (collected first, so none are re-parented away)."""
    victims = [pid, *descendants(pid)]
    for p in victims:
        try:
            os.kill(p, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return victims


def _launch(cmd: list[str]) -> subprocess.Popen:
    return subprocess.Popen(cmd, start_new_session=True)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit("usage: kill_resume.py [options] -- <training command>")
    split = argv.index("--")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--metrics", required=True, type=Path)
    p.add_argument("--kill-at-step", required=True, type=int)
    p.add_argument("--ckpt-dir", type=Path, help="default: the metrics file's directory")
    p.add_argument("--poll-s", type=float, default=5.0)
    args = p.parse_args(argv[:split])
    cmd = argv[split + 1 :]
    if "auto" not in cmd or "--resume" not in cmd:
        raise SystemExit("the training command must contain --resume auto")
    ckpt_dir = args.ckpt_dir or args.metrics.parent

    report: dict = {"kill_at_step": args.kill_at_step, "command": cmd}
    t0 = time.time()
    proc = _launch(cmd)
    killed = False
    while True:
        rc = proc.poll()
        if rc is not None:
            break
        step = last_train_step(args.metrics)
        if step is not None and step >= args.kill_at_step:
            victims = kill_process_tree(proc.pid)
            proc.wait()
            killed = True
            report.update(
                step_at_kill=step,
                killed_pids=len(victims),
                seconds_to_kill=round(time.time() - t0, 1),
            )
            break
        time.sleep(args.poll_s)

    report["killed"] = killed
    if not killed:
        report["note"] = "run ended before the kill step; no kill/resume performed"
        report["first_returncode"] = proc.returncode
        (ckpt_dir / "kill_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[kill_resume] {report['note']} (exit {proc.returncode})", flush=True)
        return int(proc.returncode or 0)

    time.sleep(5)  # let the driver release GPU memory of the killed workers
    report["latest_complete_step_after_kill"] = latest_complete_step(ckpt_dir)
    if report["latest_complete_step_after_kill"] is not None:
        meta = ckpt_dir / f"step_{report['latest_complete_step_after_kill']}" / "meta.json"
        if meta.is_file():  # kept here because later pruning deletes that checkpoint
            report["checkpoint_meta"] = json.loads(meta.read_text(encoding="utf-8"))
    shutil.copyfile(args.metrics, args.metrics.with_name("metrics_prekill.jsonl"))
    (ckpt_dir / "kill_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    newest = report["latest_complete_step_after_kill"]
    print(
        f"[kill_resume] SIGKILLed {report['killed_pids']} processes at step "
        f"{report['step_at_kill']}; newest complete checkpoint: step_{newest}. "
        "Relaunching with --resume auto.",
        flush=True,
    )
    proc = _launch(cmd)
    rc = proc.wait()
    report["resume_returncode"] = rc
    (ckpt_dir / "kill_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
