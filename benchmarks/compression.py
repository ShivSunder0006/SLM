"""Lossless text compression with EdgeLM-100M's next-token probabilities (blog experiment).

An arithmetic coder turns the model's probability for each token into bits. Encoder and decoder
run the same incremental forward passes, so the decoder rebuilds the text exactly. Uses held-out
**val** stories only (never the test split). Run each part in the ``edgelm-dev`` container:

    # real encode + decode, size per story, bits per token
    python benchmarks/compression.py codec 0
    python benchmarks/compression.py classic    # gzip, xz, zstd, brotli, PPMd on the same stories
    python benchmarks/compression.py domains    # unfamiliar text (ideal code length)
    python benchmarks/compression.py quant      # F16 vs Q8_0 vs Q4_K_M (ideal code length)
    python benchmarks/compression.py drift      # encode in a batch, decode alone: rounding differs
    python benchmarks/compression.py merge      # -> benchmarks/results/compression.json

``classic`` needs zstandard, brotli and pyppmd (``pip install --target /tmp/pylibs ...``).
"""

from __future__ import annotations

import bz2
import gzip
import hashlib
import json
import lzma
import math
import random
import string
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
WORK = REPO / "build" / "compression"
RESULTS = REPO / "benchmarks" / "results" / "compression.json"
HF = REPO / "build" / "partb" / "hf"
GGUF = REPO / "build" / "partb"
DEV = REPO / "data" / "dev01_a"
BOS, EOS, PAD = 0, 1, 2
MAX_LEN = 512
PASSAGE_BYTES, N_PASSAGES = 400, 10
FREQ_SCALE = 1 << 32
# codec: processes, threads each, stories per batch. Memory bandwidth is the limit on CPU, so one
# process with big batches beats several small ones.
N_SHARDS, SHARD_THREADS, ROWS = 1, 8, 48


# ------------------------------------------------------------------ arithmetic coder (64-bit state)

BITS = 64
FULL, HALF, QUARTER = 1 << BITS, 1 << (BITS - 1), 1 << (BITS - 2)
MASK = FULL - 1


class Encoder:
    def __init__(self):
        self.low, self.high, self.pending, self.bits = 0, MASK, 0, []

    def _emit(self, b):
        self.bits.append(b)
        self.bits.extend([1 - b] * self.pending)
        self.pending = 0

    def encode(self, lo: int, hi: int, total: int):
        r = self.high - self.low + 1
        self.high = self.low + r * hi // total - 1
        self.low = self.low + r * lo // total
        while True:
            if self.high < HALF:
                self._emit(0)
            elif self.low >= HALF:
                self._emit(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < 3 * QUARTER:
                self.pending += 1
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                return
            self.low, self.high = self.low * 2, self.high * 2 + 1

    def finish(self) -> bytes:
        self.pending += 1
        self._emit(0 if self.low < QUARTER else 1)
        b = self.bits + [0] * (-len(self.bits) % 8)
        return np.packbits(np.array(b, dtype=np.uint8)).tobytes()


class Decoder:
    def __init__(self, data: bytes):
        self.bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8)).tolist()
        self.pos, self.low, self.high, self.code = 0, 0, MASK, 0
        for _ in range(BITS):
            self.code = self.code * 2 + self._bit()

    def _bit(self):
        b = self.bits[self.pos] if self.pos < len(self.bits) else 0
        self.pos += 1
        return b

    def decode(self, cum: np.ndarray) -> int:
        total = int(cum[-1])
        r = self.high - self.low + 1
        v = ((self.code - self.low + 1) * total - 1) // r
        sym = int(np.searchsorted(cum, v, side="right")) - 1
        self.high = self.low + r * int(cum[sym + 1]) // total - 1
        self.low = self.low + r * int(cum[sym]) // total
        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.low, self.high, self.code = self.low - HALF, self.high - HALF, self.code - HALF
            elif self.low >= QUARTER and self.high < 3 * QUARTER:
                self.low -= QUARTER
                self.high -= QUARTER
                self.code -= QUARTER
            else:
                return sym
            self.low, self.high = self.low * 2, self.high * 2 + 1
            self.code = self.code * 2 + self._bit()


def cumulative(logits: np.ndarray) -> np.ndarray:
    """Integer cumulative frequencies [V+1]; every token gets at least 1, so all text is codable."""
    x = logits.astype(np.float64)
    p = np.exp(x - x.max())
    f = (p / p.sum() * FREQ_SCALE).astype(np.int64) + 1
    return np.concatenate([[0], np.cumsum(f)])


# ------------------------------------------------------------------ data


def tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(REPO / "data" / "full" / "tokenizer" / "tokenizer.json"))


def encode_text(tok, text: str) -> list[int]:
    return [BOS, *tok.encode(text, add_special_tokens=False).ids, EOS]


def dev_docs(split: str, limit: int | None = None) -> list[str]:
    """Stories from the 1% dev sample. Its splits use the same hash rule as the full data."""
    from tokenizers import Tokenizer

    t = Tokenizer.from_file(str(DEV / "tokenizer" / "tokenizer.json"))
    data = np.fromfile(DEV / f"{split}.bin", dtype=np.uint16)
    off = np.load(DEV / f"{split}_doc_offsets.npy")
    ends = np.append(off[1:], len(data))
    return [
        t.decode(data[a:b].tolist(), skip_special_tokens=True)
        for a, b in list(zip(off, ends, strict=True))[:limit]
    ]


def val_stories(tok) -> tuple[list[str], int]:
    """Val stories that fit the 512-token context, and how many were left out."""
    from edgelm.data.split import assign_split, story_key

    docs = dev_docs("val")
    assert all(assign_split(story_key(d)) == "val" for d in docs), "not all stories are val"
    keep = [d for d in docs if len(encode_text(tok, d)) <= MAX_LEN + 1]
    return keep, len(docs) - len(keep)


# ------------------------------------------------------------------ parts


def load_model(threads: int = 8):
    import torch
    from transformers import LlamaForCausalLM

    torch.set_num_threads(threads)
    return LlamaForCausalLM.from_pretrained(HF, dtype=torch.float32).eval()


def run_lockstep(model, n_rows: int, next_tokens, max_steps: int):
    """Feed one token per row per step; ``next_tokens(step, logits)`` returns the next column."""
    import torch
    from transformers import DynamicCache

    cache, col = DynamicCache(), [BOS] * n_rows
    with torch.inference_mode():
        for step in range(max_steps):
            out = model(input_ids=torch.tensor(col)[:, None], past_key_values=cache, use_cache=True)
            col = next_tokens(step, out.logits[:, -1].float().numpy())
            if col is None:
                return


def compress(model, seqs):
    encs = [Encoder() for _ in seqs]
    ideal = [[] for _ in seqs]

    def step(i, logits):
        col, alive = [], False
        for r, s in enumerate(seqs):
            if i + 1 < len(s):
                c = cumulative(logits[r])
                t = s[i + 1]
                encs[r].encode(int(c[t]), int(c[t + 1]), int(c[-1]))
                ideal[r].append(-math.log2((c[t + 1] - c[t]) / c[-1]))
                alive = alive or i + 2 < len(s)
                col.append(t)
            else:
                col.append(PAD)
        return col if alive else None

    run_lockstep(model, len(seqs), step, MAX_LEN)
    return [e.finish() for e in encs], ideal


def decompress(model, blobs, n_steps=MAX_LEN):
    decs, out = [Decoder(b) for b in blobs], [[BOS] for _ in blobs]

    def step(i, logits):
        col = []
        for r, d in enumerate(decs):
            if out[r][-1] == EOS:
                col.append(PAD)
                continue
            t = d.decode(cumulative(logits[r]))
            out[r].append(t)
            col.append(t)
        return col if any(o[-1] != EOS for o in out) else None

    run_lockstep(model, len(blobs), step, n_steps)
    return out


def part_codec(shard: int):
    """Batches of ROWS stories of similar length; shard ``i`` takes every N_SHARDS-th batch."""
    tok = tokenizer()
    texts, skipped = val_stories(tok)
    seqs = [encode_text(tok, t) for t in texts]
    order = sorted(range(len(seqs)), key=lambda i: (len(seqs[i]), i))
    batches = [order[i : i + ROWS] for i in range(0, len(order), ROWS)][shard::N_SHARDS]
    model, rows, alone, enc_s, dec_s = load_model(SHARD_THREADS), [], [], 0.0, 0.0
    for idx in batches:
        t0 = time.time()
        blobs, ideal = compress(model, [seqs[i] for i in idx])
        t1 = time.time()
        back = decompress(model, blobs)
        t2 = time.time()
        enc_s, dec_s = enc_s + t1 - t0, dec_s + t2 - t1
        if not alone:  # same weights and machine, but one story at a time instead of in a batch
            alone = [
                decompress(model, [b], len(seqs[i]))[0] == seqs[i]
                for i, b in list(zip(idx, blobs, strict=True))[:8]
            ]
        for i, blob, x, o in zip(idx, blobs, ideal, back, strict=True):
            text = tok.decode(o[1:-1], skip_special_tokens=False) if o[-1] == EOS else ""
            rows.append(
                {
                    "i": i,
                    "text": texts[i],
                    "blob": len(blob),
                    "bits": x,
                    "ok": text.encode() == texts[i].encode(),
                }
            )
        print(f"shard {shard}: {len(rows)} stories, {sum(r['ok'] for r in rows)} ok", flush=True)
    return {"rows": rows, "skipped": skipped, "encode_s": enc_s, "decode_s": dec_s, "alone": alone}


def part_drift():
    """Does a file written in a batch decode one story at a time? Checks the codec itself too."""
    tok = tokenizer()
    seqs = sorted((encode_text(tok, t) for t in val_stories(tok)[0]), key=len)[:48]
    rows, model = seqs[:48:16] + seqs[:5], load_model()
    blobs, _ = compress(model, rows)
    out = {"same_batch_ok": decompress(model, blobs) == rows, "stories": []}
    for s, b in list(zip(rows, blobs, strict=True))[:3]:
        solo, _ = compress(model, [s])
        cross = decompress(model, [b], len(s))[0]
        diff = (i for i, (x, y) in enumerate(zip(cross, s, strict=False)) if x != y)
        out["stories"].append(
            {
                "alone_to_alone_ok": decompress(model, solo)[0] == s,
                "batch_to_alone_ok": cross == s,
                "first_wrong_token": next(diff, None),
                "original": tok.decode(s[1:-1]),
                "decoded": tok.decode(cross[1:]),
            }
        )
    return out


def join_codec() -> dict:
    tok = tokenizer()
    shards = [
        json.loads((WORK / f"codec{i}.json").read_text(encoding="utf-8")) for i in range(N_SHARDS)
    ]
    rows = sorted((r for s in shards for r in s["rows"]), key=lambda r: r["i"])
    assert [r["i"] for r in rows] == list(range(len(rows))), "missing stories"
    pos_sum, pos_n = np.zeros(MAX_LEN), np.zeros(MAX_LEN, dtype=int)
    for r in rows:
        pos_sum[: len(r["bits"])] += r["bits"]
        pos_n[: len(r["bits"])] += 1
    alone = [a for s in shards for a in s["alone"]]
    return {
        "n_stories": len(rows),
        "n_skipped_too_long": shards[0]["skipped"],
        "text_bytes": sum(len(r["text"].encode()) for r in rows),
        "compressed_bytes": sum(r["blob"] for r in rows),
        "ideal_bits": sum(sum(r["bits"]) for r in rows),
        "n_tokens": sum(len(r["bits"]) for r in rows),
        "round_trip_ok": sum(r["ok"] for r in rows),
        "settings": {
            "processes": N_SHARDS,
            "threads_each": SHARD_THREADS,
            "stories_per_batch": ROWS,
        },
        "encode_s_slowest_process": max(s["encode_s"] for s in shards),
        "decode_s_slowest_process": max(s["decode_s"] for s in shards),
        "decode_alone": {"n": len(alone), "ok": sum(alone)},
        "per_story": [
            {"text_bytes": len(r["text"].encode()), "compressed": r["blob"]} for r in rows
        ],
        "bits_by_position": {"sum": pos_sum.round(3).tolist(), "n": pos_n.tolist()},
        "stories": [
            {
                "text": r["text"],
                "tokens": [tok.decode([t]) for t in encode_text(tok, r["text"])[1:-1]],
                "bits": [round(b, 3) for b in r["bits"]],
            }
            for r in rows
            if len(r["bits"]) < 170
        ],
    }


def part_classic():
    import brotli
    import pyppmd
    import zstandard as zstd

    texts, _ = val_stories(tokenizer())
    raw = [t.encode() for t in texts]
    train = [t.encode() for t in dev_docs("train")]
    zdict = zstd.train_dictionary(112_640, train)
    codecs = {
        "gzip": (lambda b: gzip.compress(b, 9, mtime=0), gzip.decompress),
        "bzip2": (lambda b: bz2.compress(b, 9), bz2.decompress),
        "xz": (lambda b: lzma.compress(b, preset=9 | lzma.PRESET_EXTREME), lzma.decompress),
        "zstd": (
            lambda b: zstd.ZstdCompressor(level=22).compress(b),
            zstd.ZstdDecompressor().decompress,
        ),
        "brotli": (
            lambda b: brotli.compress(b, quality=11, mode=brotli.MODE_TEXT),
            brotli.decompress,
        ),
        "ppmd": (
            lambda b: pyppmd.compress(b, max_order=6, mem_size=64 << 20),
            lambda b: pyppmd.decompress_str(b, max_order=6, mem_size=64 << 20).encode(),
        ),
        "zstd_dict": (
            lambda b: zstd.ZstdCompressor(level=22, dict_data=zdict).compress(b),
            zstd.ZstdDecompressor(dict_data=zdict).decompress,
        ),
    }
    joined = b"\n\n".join(raw)
    out = {
        "text_bytes": sum(map(len, raw)),
        "joined_bytes": len(joined),
        "dict_bytes": len(zdict.as_bytes()),
        "dict_train_stories": len(train),
        "codecs": {},
    }
    for name, (c, d) in codecs.items():
        blobs = [c(b) for b in raw]
        j = c(joined)
        assert all(d(x) == b for x, b in zip(blobs, raw, strict=True)) and d(j) == joined, name
        out["codecs"][name] = {"each": sum(map(len, blobs)), "joined": len(j)}
    return out


def passages(text: str, rng: random.Random) -> list[str]:
    """N_PASSAGES pieces of about PASSAGE_BYTES UTF-8 bytes, cut on character boundaries."""
    raw, out = text.encode(), []
    for _ in range(N_PASSAGES):
        a = rng.randrange(0, len(raw) - PASSAGE_BYTES - 8)
        out.append(raw[a : a + PASSAGE_BYTES].decode(errors="ignore"))
    return out


def part_domains():
    import brotli
    import torch

    tok, rng = tokenizer(), random.Random(0)
    stories = [t for t in val_stories(tok)[0] if len(t) > 450]
    code = "\n".join(
        p.read_text(encoding="utf-8") for p in sorted((REPO / "src/edgelm/data").glob("*.py"))
    )
    sources = {
        "stories": [t[:PASSAGE_BYTES] for t in rng.sample(stories, N_PASSAGES)],
        "alice": passages((WORK / "alice.txt").read_text(encoding="utf-8"), rng),
        "licence": passages((REPO / "LICENSE").read_text(encoding="utf-8"), rng),
        "python": passages(code, rng),
        "hindi": passages((WORK / "hindi.txt").read_text(encoding="utf-8"), rng),
        "random": [
            "".join(rng.choices(string.ascii_letters + string.digits, k=PASSAGE_BYTES))
            for _ in range(N_PASSAGES)
        ],
    }
    model, res = load_model(), {}
    for name, ps in sources.items():
        bits = n_tok = 0
        for p in ps:
            ids = encode_text(tok, p)
            assert tok.decode(ids[1:-1], skip_special_tokens=False) == p, name
            assert len(ids) <= MAX_LEN + 1, (name, len(ids))
            with torch.inference_mode():
                lg = model(input_ids=torch.tensor(ids[:-1])[None]).logits[0].double()
            bits += -lg.log_softmax(-1)[range(len(ids) - 1), ids[1:]].sum().item() / math.log(2)
            n_tok += len(ids) - 1
        n = sum(len(p.encode()) for p in ps)
        br = sum(len(brotli.compress(p.encode(), quality=11, mode=brotli.MODE_TEXT)) for p in ps)
        res[name] = {
            "bytes": n,
            "tokens": n_tok,
            "model_bits_per_byte": bits / n,
            "brotli_bits_per_byte": 8 * br / n,
            "example": ps[0][:120],
        }
        print(name, res[name], flush=True)
    return {"passage_bytes": PASSAGE_BYTES, "n_passages": N_PASSAGES, "domains": res}


def part_quant():
    from edgelm.export.logit_parity import run_tool

    tok = tokenizer()
    texts, _ = val_stories(tok)
    seqs = [encode_text(tok, t) for t in texts]
    n_bytes, out = sum(len(t.encode()) for t in texts), {}
    for name in ("f16", "q8_0", "q4_k_m"):
        path, bits = GGUF / f"edgelm-100m-{name}.gguf", 0.0
        for i in range(0, len(seqs), 24):
            batch = [s[:-1] for s in seqs[i : i + 24]]
            tgt = np.concatenate([s[1:] for s in seqs[i : i + 24]])
            lg = run_tool("all", path, batch, threads=8).reshape(len(tgt), -1).astype(np.float64)
            m = lg.max(1, keepdims=True)
            lse = m[:, 0] + np.log(np.exp(lg - m).sum(1))
            bits += float((lse - lg[np.arange(len(tgt)), tgt]).sum() / math.log(2))
        out[name] = {
            "file_bytes": path.stat().st_size,
            "ideal_bits": bits,
            "bits_per_byte": bits / n_bytes,
        }
        print(name, out[name], flush=True)
    return out


def merge():
    r = {
        p: json.loads((WORK / f"{p}.json").read_text(encoding="utf-8"))
        for p in ("classic", "domains", "quant", "drift")
    }
    r["codec"] = join_codec()
    r["about"] = {
        "data": "val-split stories from data/dev01_a (1% sample), at most 512 predicted tokens",
        "model_safetensors_sha256": hashlib.sha256(
            (HF / "model.safetensors").read_bytes()
        ).hexdigest(),
        "texts": {
            f: hashlib.sha256((WORK / f).read_bytes()).hexdigest()
            for f in ("alice.txt", "hindi.txt")
        },
        "note": "codec, classic: real bytes, decoded and compared; domains, quant: ideal length",
    }
    RESULTS.write_text(
        json.dumps(r, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    part = sys.argv[1]
    WORK.mkdir(parents=True, exist_ok=True)
    if part == "merge":
        merge()
    else:
        args = [int(a) for a in sys.argv[2:]]
        res = globals()[f"part_{part}"](*args)
        (WORK / f"{part}{''.join(map(str, args))}.json").write_text(
            json.dumps(res, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps({k: v for k, v in res.items() if k not in ("rows",)})[:1500])
