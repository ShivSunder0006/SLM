"""Run a Phase 7 training session unattended and stop it on the roadmap's kill criteria.

    python scripts/pretrain_guard.py --metrics /kaggle/working/ckpt/metrics.jsonl \\
        --config configs/edgelm_100m.yaml --data-meta <data_dir>/meta.json \\
        --ref-tok-s 45280 --report /kaggle/working/results/guard_report.json \\
        -- torchrun --standalone --nproc_per_node=2 scripts/train.py ... --resume auto

In a Kaggle commit run nobody watches W&B, so this does the playbook checks (roadmap 6.3 and
Phase 7 steps 3, 5 and 6) while the run is going. It launches the command after ``--`` and
polls ``--metrics``. The checks only look at the session this guard launched (the ``start``
event written after launch):

Kill (SIGKILL of torchrun and its workers, so no bad checkpoint is saved or uploaded):
- a resumed session fails a continuity check: resume step, first step, LR, W&B run id, data
  state, or loss within 0.05 of the pre-stop EMA (P7-AC2);
- a fresh session's step-0 loss is more than 0.3 from ln(vocab);
- the loss scale drops below 1, or 3 losses in a row are non-finite;
- a spike more than 0.5 nats above the EMA has not recovered after 100 steps. The roadmap's
  fix is a rollback to the checkpoint before the spike with ``train.lr_peak x 0.7``: a logged
  deviation, done by hand in the next session.

Warn only (in the report and the log): throughput more than 10% below the reference (the previous
session's median, else ``--ref-tok-s``), and val loss rising across an epoch boundary (the
early-stop rule is applied when the run is reviewed; the best-val checkpoint is always kept).

Exit code: the training command's; 3 if the guard killed it; 4 if a kill criterion was first
seen after the run had ended. ``--no-kill`` reports only.
The check rules live in ``summarize_pretrain.py``. Linux only (the kill uses ``/proc``).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import summarize_pretrain as sp  # noqa: E402
from kill_resume import kill_process_tree  # noqa: E402

from edgelm.utils.config import load_config  # noqa: E402

KILLED_RC = 3
FAILED_RC = 4  # a kill criterion was met only after the run had ended


class Guard:
    """The checks for one session; ``update(records)`` returns a kill reason or None."""

    def __init__(
        self, cfg: Any, train_tokens: int, ref_tok_s: float | None, launch_time: float
    ) -> None:
        t = cfg.train
        self.cfg = cfg
        self.launch_time = launch_time
        self.ref_tok_s = ref_tok_s
        self.train_cfg = {"warmup_steps": t.warmup_steps, "lr_peak": t.lr_peak, "lr_min": t.lr_min}
        self.data = {
            "train_tokens": train_tokens,
            "seq_len": cfg.data.seq_len,
            "micro_batch_size": t.micro_batch_size,
            "world_size": 2,
            "grad_accum": t.grad_accum_steps,
        }
        self.report: dict[str, Any] = {"warnings": [], "start_check": None, "kill_reason": None}
        self._warned: set[str] = set()
        self._start_checked = False

    def _warn(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            self.report["warnings"].append(msg)
            print(f"[guard] WARNING: {msg}", flush=True)

    def _session_index(self, records: list[dict]) -> int | None:
        starts = sp.start_events(records)
        for n in range(len(starts) - 1, -1, -1):
            ev = starts[n][1]
            # the trainer runs on this machine, so its start event is stamped after launch;
            # an earlier start (a previous session, maybe seconds ago) is never this session's
            if sp.finite(ev.get("time")) and ev["time"] >= self.launch_time:
                return n
        return None

    def update(self, records: list[dict]) -> str | None:
        n = self._session_index(records)
        if n is None:
            return None
        seg = sp.session_segments(records)[n]
        ev = seg["start"]
        if "world_size" in ev:
            self.data["world_size"] = int(ev["world_size"])
        start_step = int(ev["step"])
        self.report.update(
            session_index=n, session_start_step=start_step, resumed_from=ev.get("resumed_from")
        )
        mine = sp.train_records(seg["records"])
        if not mine:
            return None
        self.report["last_step"] = mine[-1]["step"]

        if not self._start_checked:
            if ev.get("resumed_from"):
                chk = sp.resume_check(records, n, self.train_cfg, self.cfg.log.log_every, self.data)
            else:
                chk = sp.step0_check(records, n, self.cfg.model.vocab_size)
            if chk["status"] != "pending":
                self._start_checked = True
                self.report["start_check"] = chk
                print(
                    f"[guard] start check: {chk['status']} {json.dumps(chk.get('checks', chk))}",
                    flush=True,
                )
                if chk["status"] == "fail":
                    return (
                        "resume continuity check failed"
                        if ev.get("resumed_from")
                        else "step-0 loss check failed"
                    )

        scales = [r["loss_scale"] for r in mine if sp.finite(r.get("loss_scale"))]
        if scales and min(scales) < sp.MIN_LOSS_SCALE:
            return f"loss scale {min(scales)} < {sp.MIN_LOSS_SCALE}"
        if sp.max_consecutive_nonfinite(mine) >= sp.NONFINITE_PERSIST:
            return f"{sp.NONFINITE_PERSIST} consecutive non-finite losses"
        all_train = sp.train_records(records)
        for s in sp.spikes(all_train, self.cfg.train.warmup_steps):
            if s["step"] > start_step and s.get("recovered") is False:
                return (
                    f"unrecovered spike at step {s['step']} (+{s['excess']:.3f} nats over EMA "
                    f"{s['ema_before']:.4f}): roll back and resume with lr_peak x 0.7"
                )

        ref = self.ref_tok_s
        if n > 0:
            prev = sp.session_segments(records)[n - 1]
            prev_ref = sp.session_throughput(
                sp.train_records(prev["records"]), int(prev["start"]["step"])
            )
            ref = prev_ref or ref
        tok = sp.session_throughput(mine, start_step)
        if tok is not None and "tok_s" not in self.report:
            self.report["tok_s"] = {"session_median": tok, "reference": ref}
            if ref and tok < (1 - sp.THROUGHPUT_TOL) * ref:
                self._warn(
                    "tok_s", f"throughput {tok:,.0f} tok/s is more than 10% below {ref:,.0f}"
                )
        for b in sp.epoch_boundaries(all_train, sp.val_records(records)):
            if b["rose"]:
                self._warn(
                    f"epoch{b['boundary']}",
                    f"val loss rose across epoch boundary {b['boundary']}: "
                    f"{b['val_before']:.4f} (step {b['val_step_before']}) -> "
                    f"{b['val_after']:.4f} (step {b['val_step_after']})",
                )
        return None


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit("usage: pretrain_guard.py [options] -- <training command>")
    split = argv.index("--")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--metrics", required=True, type=Path)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--data-meta", required=True, type=Path)
    p.add_argument(
        "--override",
        action="append",
        default=[],
        help="the same --override values the training command gets (e.g. an LR change)",
    )
    p.add_argument("--ref-tok-s", type=float, help="reference throughput for a fresh session")
    p.add_argument("--report", type=Path)
    p.add_argument("--poll-s", type=float, default=20.0)
    p.add_argument("--no-kill", action="store_true", help="report failures, never kill")
    args = p.parse_args(argv[:split])
    cmd = argv[split + 1 :]
    if not cmd:
        raise SystemExit("no training command after --")

    cfg = load_config(args.config, args.override)
    meta = json.loads(args.data_meta.read_text(encoding="utf-8"))
    train_tokens = int(meta["splits"]["train"]["n_tokens"])
    launch = time.time()
    guard = Guard(cfg, train_tokens, args.ref_tok_s, launch)
    guard.report.update(command=cmd, launch_time=launch)

    def save() -> None:
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(guard.report, indent=2), encoding="utf-8")

    proc = subprocess.Popen(cmd, start_new_session=True)
    reason = None
    while True:
        rc = proc.poll()
        reason = guard.update(sp.read_jsonl(args.metrics))
        save()
        if reason and not args.no_kill and rc is None:
            print(f"[guard] KILL: {reason}", flush=True)
            victims = kill_process_tree(proc.pid)
            proc.wait()
            guard.report.update(kill_reason=reason, killed_pids=len(victims), killed=True)
            save()
            return KILLED_RC
        if reason and args.no_kill:
            guard._warn("kill:" + reason, f"would kill (--no-kill): {reason}")
            reason = None
        if rc is not None:
            break
        time.sleep(args.poll_s)
    if reason:  # found only in the last read, after the run had already ended
        guard.report["failed_after_exit"] = reason
        print(f"[guard] FAILED (run already ended): {reason}", flush=True)
    guard.report.update(returncode=rc, killed=False)
    save()
    print(f"[guard] training exited with code {rc}", flush=True)
    return int(rc) if rc or not reason else FAILED_RC


if __name__ == "__main__":
    sys.exit(main())
