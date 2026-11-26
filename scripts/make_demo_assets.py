#!/usr/bin/env python3
"""生成演示用 WAV 素材到指定目录（48kHz/16bit/单声道 PCM）。

用法：python scripts/make_demo_assets.py <输出目录>
"""

import sys
import wave
from pathlib import Path

import numpy as np

SR = 48000


def write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(samples.astype(np.int16).tobytes())


def tone(duration_ms: int, freq: float, amp: int = 8000) -> np.ndarray:
    n = SR * duration_ms // 1000
    t = np.arange(n) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.int16)


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 12 秒原声：轻微底噪，便于验证未叠加区域采样不变
    n = SR * 12
    rng = np.random.default_rng(7)
    original = (rng.integers(-50, 50, n)).astype(np.int16)
    write_wav(out / "original.wav", original)

    # 三条口述：长版 2000ms、短版 900ms；窗口均为 [0, 6000)
    for i in range(1, 4):
        write_wav(out / f"ad{i}_long.wav", tone(2000, 440 * i, amp=12000))
        write_wav(out / f"ad{i}_short.wav", tone(900, 660 * i, amp=12000))

    print(f"素材已写入 {out}/")
    for p in sorted(out.iterdir()):
        print(" ", p.name, p.stat().st_size, "bytes")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("用法: python scripts/make_demo_assets.py <输出目录>")
    main(sys.argv[1])
