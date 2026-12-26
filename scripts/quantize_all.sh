#!/usr/bin/env bash
# F16 GGUF -> Q8_0 and Q4_K_M with the pinned llama-quantize (Phase 9 step 7; ADR-024: Docker).
#   docker exec -w /repo edgelm-dev bash scripts/quantize_all.sh <model-f16.gguf> <out.json>
# Writes <stem>-q8_0.gguf and <stem>-q4_k_m.gguf next to the input, and sizes + SHA-256s of all
# three files to <out.json> (benchmarks/results/quant_files.json for the trained model).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$REPO/build/llamacpp/bin"
F16="$1"
OUT_JSON="$2"
STEM="${F16%-f16.gguf}"
[ "$STEM" != "$F16" ] || STEM="${F16%.gguf}"
LOG="${OUT_JSON%.json}.log"
: > "$LOG"
for Q in Q8_0 Q4_K_M; do
  q="$(echo "$Q" | tr 'A-Z' 'a-z')"
  "$BIN/llama-quantize" "$F16" "$STEM-$q.gguf" "$Q" "$(nproc)" >> "$LOG" 2>&1
done
python - "$F16" "$STEM-q8_0.gguf" "$STEM-q4_k_m.gguf" "$OUT_JSON" "$(git -C "$REPO/third_party/llama.cpp" rev-parse HEAD)" <<'EOF'
import hashlib, json, os, sys
*files, out, commit = sys.argv[1:]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
res = {"llama_cpp_commit": commit, "files": {
    fmt: {"path": os.path.basename(p), "bytes": os.path.getsize(p), "sha256": sha(p)}
    for fmt, p in zip(("F16", "Q8_0", "Q4_K_M"), files)}}
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
json.dump(res, open(out, "w"), indent=2)
print(json.dumps(res, indent=2))
EOF
grep -iE "fallback|warning|error" "$LOG" || echo "no fallback, warning or error lines in $LOG"
