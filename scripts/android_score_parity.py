"""P10-AC8 (ADR-026): phone vs desktop Q8_0 scoring parity on the game pool.

The phone runs the app's own ``scorePair`` (JNI, llama.cpp b13683, arm64 CPU backend) on the
22 Phase 8b contexts of each of the 87 pool triples (1,914). The desktop runs the same
Q8_0 GGUF through ``edgelm-logits`` (Phase 9) on the same texts. The game winner is the
sign of the relative score s - s0 (ADR-023), so the check compares signs on the 1,827
clue contexts (the 87 no-clue contexts are the s0 of each round). Pass: agreement >= 98%.

The phone tokenizes the text itself (llama.cpp's tokenizer, as in the game); the desktop
uses the HF tokenizer, which Phase 9 (P9-AC3) found identical to llama-tokenize.

Steps (the device ones need USB debugging; see docs/android.md):

    # 1. contexts file (any machine)
    python scripts/android_score_parity.py export --out build/android_parity/parity_contexts.jsonl
    # 2. desktop scores (edgelm-dev container: needs build/llamacpp/bin/edgelm-logits)
    python scripts/android_score_parity.py desktop --data-dir data/full \
        --gguf build/partb/edgelm-100m-q8_0.gguf --out build/android_parity/desktop_scores.jsonl
    # 3. phone scores: push the contexts, run the instrumented test with am instrument (not
    #    connectedDebugAndroidTest: it uninstalls the app afterwards, deleting the results)
    android/gradlew -p android assembleDebug assembleDebugAndroidTest
    adb install -r android/app/build/outputs/apk/debug/app-debug.apk
    adb install -r android/app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
    adb push build/android_parity/parity_contexts.jsonl \
        /sdcard/Android/data/dev.edgelm.story/files/parity_contexts.jsonl
    adb shell am instrument -w -e class dev.edgelm.story.ScoringParityTest \
        dev.edgelm.story.test/androidx.test.runner.AndroidJUnitRunner
    adb pull /sdcard/Android/data/dev.edgelm.story/files/phone_scores.jsonl build/android_parity/
    adb pull /sdcard/Android/data/dev.edgelm.story/files/phone_scores.meta.json \
        build/android_parity/
    # 4. compare -> benchmarks/results/android_<device>.json (section scoring_parity)
    python scripts/android_score_parity.py compare --phone build/android_parity/phone_scores.jsonl \
        --desktop build/android_parity/desktop_scores.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
POOL = REPO / "benchmarks" / "steering" / "game_pool.jsonl"
RESULTS = REPO / "benchmarks" / "results"
MIN_AGREEMENT = 0.98


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text("utf-8").splitlines() if x.strip()]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_contexts(pool: list[dict]) -> list[dict]:
    """One row per context: the key (id, kind, i), the text and the two target words."""
    sys.path.insert(0, str(REPO / "src"))
    from edgelm.evaluation.steering import contexts_for

    return [
        {"id": r["id"], "kind": kind, "i": i, "context": text, "a": r["a"], "b": r["b"]}
        for r in pool
        for kind, i, text in contexts_for(r)
    ]


def key(r: dict) -> tuple:
    return (r["id"], r["kind"], r["i"])


def relative(rows: list[dict]) -> dict[tuple, float]:
    """s - s0 for every clue context, s0 = the triple's no-clue score."""
    s0 = {r["id"]: r["score"] for r in rows if r["kind"] == "none"}
    return {key(r): r["score"] - s0[r["id"]] for r in rows if r["kind"] != "none"}


def sign(x: float) -> int:
    return (x > 0) - (x < 0)


def compare(phone: list[dict], desktop: list[dict]) -> dict:
    """Winner-sign agreement on relative scores and |Δ| on raw and relative scores."""
    pk, dk = {key(r): r for r in phone}, {key(r): r for r in desktop}
    if set(pk) != set(dk):
        raise ValueError(f"context sets differ: {len(set(pk) ^ set(dk))} keys in only one side")
    bad = [k for k, r in pk.items() if r["score"] is None or r["score"] != r["score"]]
    if bad:
        raise ValueError(f"{len(bad)} phone scores are NaN or missing, e.g. {bad[:3]}")
    for k in pk:
        if pk[k]["context"] != dk[k]["context"]:
            raise ValueError(f"{k}: context text differs between phone and desktop")
    pr, dr = relative(phone), relative(desktop)
    agree = [sign(pr[k]) == sign(dr[k]) for k in dr]
    raw_d = [abs(pk[k]["score"] - dk[k]["score"]) for k in dk]
    rel_d = [abs(pr[k] - dr[k]) for k in dr]
    flips = sorted(
        ({"id": k[0], "kind": k[1], "i": k[2], "phone": pr[k], "desktop": dr[k]}
         for k in dr if sign(pr[k]) != sign(dr[k])),
        key=lambda x: abs(x["desktop"]),
    )  # fmt: skip
    n_ok = sum(agree)
    return {
        "n_contexts": len(dk),
        "n_clue_contexts": len(dr),
        "rule": "winner = sign of the relative score s - s0 (ADR-023); exactly 0 is a draw",
        "winner_agreement": n_ok / len(dr),
        "n_disagree": len(dr) - n_ok,
        "min_agreement": MIN_AGREEMENT,
        "pass": n_ok / len(dr) >= MIN_AGREEMENT,
        "mean_abs_delta_log_odds": sum(raw_d) / len(raw_d),
        "max_abs_delta_log_odds": max(raw_d),
        "mean_abs_delta_relative": sum(rel_d) / len(rel_d),
        "max_abs_delta_relative": max(rel_d),
        "disagreements": flips,
    }


# ----------------------------------------------------------------------------- commands


def cmd_export(a) -> None:
    rows = build_contexts(load_jsonl(POOL))
    write_jsonl(a.out, rows)
    print(f"{len(rows)} contexts -> {a.out} (pool sha {sha256(POOL)[:12]})")


def cmd_desktop(a) -> None:
    import numpy as np
    from tokenizers import Tokenizer

    sys.path.insert(0, str(REPO / "src"))
    from edgelm.evaluation.steering import target_id
    from edgelm.export.logit_parity import llamacpp_last_logits

    tok = Tokenizer.from_file(str(Path(a.data_dir) / "tokenizer" / "tokenizer.json"))
    rows = build_contexts(load_jsonl(POOL))
    ids = [tok.encode(r["context"]).ids for r in rows]  # BOS from the post-processor
    lg = llamacpp_last_logits(a.gguf, ids, threads=a.threads).astype(np.float64)
    for n, r in enumerate(rows):
        r["score"] = float(lg[n, target_id(tok, r["a"])] - lg[n, target_id(tok, r["b"])])
        r["n_tokens"] = len(ids[n])
    write_jsonl(a.out, rows)
    meta = {"gguf_sha256": sha256(Path(a.gguf)), "cpu": platform.processor() or platform.machine(),
            "threads": a.threads, "tool": "edgelm-logits last (llama.cpp b13683)"}  # fmt: skip
    Path(a.out).with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
    print(f"{len(rows)} desktop scores -> {a.out}")


def cmd_compare(a) -> None:
    phone, desktop = load_jsonl(a.phone), load_jsonl(a.desktop)
    res = compare(phone, desktop)
    pmeta = json.loads(Path(a.phone).with_suffix(".meta.json").read_text("utf-8"))
    dmeta_path = Path(a.desktop).with_suffix(".meta.json")
    dmeta = json.loads(dmeta_path.read_text("utf-8")) if dmeta_path.exists() else {}
    if dmeta.get("gguf_sha256") and pmeta.get("model_sha256") != dmeta["gguf_sha256"]:
        raise ValueError("phone and desktop scored different model files")
    res["pool_sha256"] = sha256(POOL)
    res["phone"] = pmeta
    res["desktop"] = dmeta
    device = a.device or pmeta.get("model", "device").replace(" ", "_")
    out = RESULTS / f"android_{device}.json"
    doc = json.loads(out.read_text("utf-8")) if out.exists() else {"device": device}
    doc["scoring_parity"] = res
    out.write_text(json.dumps(doc, indent=2) + "\n", "utf-8")
    print(f"P10-AC8 winner agreement {res['winner_agreement']:.4%} on {res['n_clue_contexts']} "
          f"({res['n_disagree']} differ), mean |delta| {res['mean_abs_delta_log_odds']:.2e}: "
          f"{'PASS' if res['pass'] else 'FAIL'} -> {out}")  # fmt: skip


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--out", type=Path, default=REPO / "build/android_parity/parity_contexts.jsonl")
    d = sub.add_parser("desktop")
    d.add_argument("--data-dir", type=Path, default=REPO / "data/full")
    d.add_argument("--gguf", type=Path, default=REPO / "build/partb/edgelm-100m-q8_0.gguf")
    d.add_argument("--out", type=Path, default=REPO / "build/android_parity/desktop_scores.jsonl")
    d.add_argument("--threads", type=int, default=4)
    c = sub.add_parser("compare")
    c.add_argument("--phone", type=Path, default=REPO / "build/android_parity/phone_scores.jsonl")
    c.add_argument("--desktop", type=Path,
                   default=REPO / "build/android_parity/desktop_scores.jsonl")  # fmt: skip
    c.add_argument("--device", help="file suffix; default: the phone's Build.MODEL")
    a = p.parse_args(argv)
    {"export": cmd_export, "desktop": cmd_desktop, "compare": cmd_compare}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
