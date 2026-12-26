#!/usr/bin/env bash
# Build the pinned llama.cpp (third_party/llama.cpp, b13683) in Release for CPU (ADR-024).
# Runs inside the edgelm-dev container (Linux): the Windows host has no compiler.
#   docker exec -w /repo edgelm-dev bash scripts/build_llamacpp.sh
# Output: build/llamacpp/bin (gitignored), outside the submodule, which is never edited.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$REPO/third_party/llama.cpp"
OUT="$REPO/build/llamacpp"
command -v cmake >/dev/null || python -m pip install -q "cmake>=3.28"
cmake -S "$SRC" -B "$OUT" -DCMAKE_BUILD_TYPE=Release -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_NATIVE=ON
cmake --build "$OUT" --config Release -j"$(nproc)" \
  --target llama-tokenize llama-perplexity llama-quantize llama-bench llama-debug \
  llama-completion
echo "commit: $(git -C "$SRC" rev-parse HEAD)"
ls -1 "$OUT/bin"
# EdgeLM's all-position logit dump (tools/edgelm_logits), linked against the same libllama.
g++ -O2 -std=c++17 -Wno-deprecated-declarations -I"$SRC/include" -I"$SRC/ggml/include" \
  "$REPO/tools/edgelm_logits/edgelm_logits.cpp" -L"$OUT/bin" -lllama -lggml -lggml-base \
  -Wl,-rpath,"$OUT/bin" -o "$OUT/bin/edgelm-logits"
echo "built $OUT/bin/edgelm-logits"
