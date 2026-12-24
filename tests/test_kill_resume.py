"""benchmarks/kill_resume.py: metrics polling, process-tree kill, and an end-to-end run with a
fake trainer whose worker lives in its own session (as torchrun's workers do)."""

from __future__ import annotations

import json
import sys
import textwrap
import time

import pytest
from bench_helpers import load_bench

kr = load_bench("kill_resume")

linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc")


def test_last_train_step_ignores_events_and_torn_lines(tmp_path):
    m = tmp_path / "metrics.jsonl"
    assert kr.last_train_step(m) is None
    m.write_text(
        json.dumps({"step": 0, "event": "start"})
        + "\n"
        + json.dumps({"step": 5, "loss": 1.0})
        + "\n"
        + json.dumps({"step": 900, "event": "checkpoint"})
        + "\n"
        + '{"step": 7, "lo'  # torn by a kill
    )
    assert kr.last_train_step(m) == 5


def test_latest_complete_step(tmp_path):
    for name, complete in (
        ("step_500", True),
        ("step_1000", True),
        ("step_1500", False),
        ("step_2000.tmp", False),
    ):
        (tmp_path / name).mkdir()
        if complete:
            (tmp_path / name / "COMPLETE").write_text("{}")
    assert kr.latest_complete_step(tmp_path) == 1000
    assert kr.latest_complete_step(tmp_path / "missing") is None


def test_descendants_from_fake_proc(tmp_path):
    # 10 -> 11 -> 13, 10 -> 12; 20 unrelated. comm may contain spaces and parens.
    tree = {10: 1, 11: 10, 12: 10, 13: 11, 20: 1}
    for pid, ppid in tree.items():
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "stat").write_text(f"{pid} (py (w) {pid}) S {ppid} 0 0")
    (tmp_path / "self").mkdir()
    assert sorted(kr.descendants(10, tmp_path)) == [11, 12, 13]
    assert kr.descendants(13, tmp_path) == []


FAKE_TRAINER = textwrap.dedent(
    '''
    """Fake trainer: a launcher whose worker runs in its own session, like torchrun."""
    import json, subprocess, sys, time
    from pathlib import Path

    metrics, pidfile = Path(sys.argv[1]), Path(sys.argv[2])
    if sys.argv[-1] == "worker":
        start = 0
        if metrics.exists():  # "resume": continue after the last logged step
            start = max(json.loads(l)["step"] for l in metrics.read_text().splitlines())
        with open(pidfile, "a") as f:
            f.write(f"{__import__('os').getpid()}\\n")
        for step in range(start + 1, 41):
            with open(metrics, "a") as f:
                f.write(json.dumps({"step": step, "loss": 1.0}) + "\\n")
            time.sleep(0.05)
        sys.exit(0)
    worker = subprocess.Popen([sys.executable, __file__, *sys.argv[1:], "worker"],
                              start_new_session=True)
    sys.exit(worker.wait())
    '''
)


def _alive(pid: int) -> bool:
    """Running (not a zombie waiting for a non-reaping PID 1, as in some containers)."""
    try:
        stat = open(f"/proc/{pid}/stat").read()
    except FileNotFoundError:
        return False
    return stat.rsplit(")", 1)[-1].split()[0] != "Z"


@linux_only
def test_kill_and_relaunch_end_to_end(tmp_path):
    script = tmp_path / "fake_train.py"
    script.write_text(FAKE_TRAINER)
    metrics, pids = tmp_path / "metrics.jsonl", tmp_path / "pids.txt"
    (tmp_path / "step_10").mkdir()
    (tmp_path / "step_10" / "COMPLETE").write_text("{}")
    (tmp_path / "step_10" / "meta.json").write_text(json.dumps({"step": 10, "wandb_run_id": "x"}))
    rc = kr.main(
        [
            "--metrics",
            str(metrics),
            "--kill-at-step",
            "15",
            "--poll-s",
            "0.05",
            "--",
            sys.executable,
            str(script),
            str(metrics),
            str(pids),
            "--resume",
            "auto",
        ]
    )
    assert rc == 0
    report = json.loads((tmp_path / "kill_report.json").read_text())
    assert report["killed"] is True and report["step_at_kill"] >= 15
    assert report["killed_pids"] >= 2  # launcher + its own-session worker
    assert report["latest_complete_step_after_kill"] == 10
    assert report["checkpoint_meta"]["wandb_run_id"] == "x"
    assert report["resume_returncode"] == 0
    assert (tmp_path / "metrics_prekill.jsonl").is_file()
    first_worker = int(pids.read_text().split()[0])
    time.sleep(0.2)
    assert not _alive(first_worker)  # the own-session worker of the killed run is gone
    steps = [json.loads(line)["step"] for line in metrics.read_text().splitlines()]
    assert steps[-1] == 40


def test_requires_resume_auto(tmp_path):
    with pytest.raises(SystemExit, match="--resume auto"):
        kr.main(["--metrics", str(tmp_path / "m"), "--kill-at-step", "1", "--", "echo", "hi"])
