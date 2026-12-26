"""Synthesise the app's three short sounds (ADR-027) into android/app/src/main/res/raw.

Our own work, standard library only, and deterministic, so the WAV files need no licence note.
"""

import math
import random
import struct
import wave
from pathlib import Path

RATE = 22050
OUT = Path(__file__).resolve().parents[1] / "android/app/src/main/res/raw"


def tone(freq: float, seconds: float, decay: float) -> list[float]:
    n = int(RATE * seconds)
    return [
        (math.sin(2 * math.pi * freq * i / RATE) + 0.3 * math.sin(4 * math.pi * freq * i / RATE))
        * min(1.0, i / 100)
        * math.exp(-decay * i / RATE)
        * (1 - i / n)
        for i in range(n)
    ]


def win() -> list[float]:
    """Four rising notes."""
    out = [0.0] * int(RATE * 0.95)
    for k, f in enumerate((523.25, 659.25, 783.99, 1046.5)):
        start = int(RATE * 0.12 * k)
        for i, v in enumerate(tone(f, 0.55, 5)):
            out[start + i] += v
    return out


def pull() -> list[float]:
    """A soft whoosh: smoothed noise that swells and fades."""
    rng, n, level, out = random.Random(0), int(RATE * 0.35), 0.0, []
    for i in range(n):
        level += 0.12 * (rng.uniform(-1, 1) - level)
        out.append(level * math.sin(math.pi * i / n) ** 2)
    return out


def ribbit() -> list[float]:
    """Two short croaks: a low buzz switched on and off quickly."""
    out: list[float] = []
    for freq, seconds in ((190, 0.11), (240, 0.15)):
        n = int(RATE * seconds)
        for i in range(n):
            t = i / RATE
            buzz = sum(math.sin(2 * math.pi * freq * h * t) / h for h in (1, 2, 3, 4))
            gate = 0.5 + 0.5 * math.sin(2 * math.pi * 45 * t)
            out.append(buzz * gate * math.sin(math.pi * i / n))
        out += [0.0] * int(RATE * 0.05)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, samples in (("win", win()), ("pull", pull()), ("ribbit", ribbit())):
        peak = max(abs(s) for s in samples)
        with wave.open(str(OUT / f"{name}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(b"".join(struct.pack("<h", int(s / peak * 0.5 * 32767)) for s in samples))


if __name__ == "__main__":
    main()
