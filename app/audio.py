"""WAV 读写与混音。

约束：全部音频为 48 kHz、16 位、单声道 PCM WAV。混音 = 原声 + 口述，
相加后按 int16 范围限幅（饱和裁剪），原声其余采样与总长度保持不变。
"""

import io
import wave

import numpy as np

from . import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH_BYTES


class AudioFormatError(ValueError):
    """音频格式不符合 48kHz/16bit/单声道 PCM WAV 要求。"""


def read_wav(data: bytes, *, label: str = "音频") -> np.ndarray:
    """读取 WAV 字节并校验格式，返回 int16 一维数组。"""
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            params = wf.getparams()
            frames = wf.readframes(wf.getnframes())
    except (wave.Error, EOFError) as exc:
        raise AudioFormatError(f"{label} 不是合法的 WAV 文件：{exc}") from exc

    if params.nchannels != CHANNELS:
        raise AudioFormatError(
            f"{label} 必须为单声道，实际 {params.nchannels} 声道"
        )
    if params.sampwidth != SAMPLE_WIDTH_BYTES:
        raise AudioFormatError(
            f"{label} 必须为 16 位 PCM，实际 {params.sampwidth * 8} 位"
        )
    if params.framerate != SAMPLE_RATE:
        raise AudioFormatError(
            f"{label} 采样率必须为 {SAMPLE_RATE} Hz，实际 {params.framerate} Hz"
        )
    if params.comptype != "NONE":
        raise AudioFormatError(f"{label} 必须为未压缩 PCM，实际压缩类型 {params.comptype}")

    samples = np.frombuffer(frames, dtype="<i2")
    expected = params.nframes * params.nchannels
    if samples.size != expected:
        raise AudioFormatError(
            f"{label} 数据长度 {samples.size} 与帧头声明 {expected} 不一致"
        )
    return np.ascontiguousarray(samples, dtype=np.int16)


def write_wav(samples: np.ndarray) -> bytes:
    """将 int16 一维数组写成 48kHz/16bit/单声道 PCM WAV。"""
    if samples.dtype != np.int16:
        raise ValueError("write_wav 仅接受 int16 数组")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH_BYTES)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples.tobytes())
    return buffer.getvalue()


def mix(
    original: np.ndarray,
    overlays: list[tuple[int, np.ndarray]],
) -> np.ndarray:
    """把口述片段叠加到原声上并限幅。

    overlays 为 (start_sample, int16 片段) 列表。调用方保证片段之间、片段与
    对白之间不重叠且不越界；这里仍做防御性长度检查。输出与原声等长。
    """
    # int32 求和，避免 int16 溢出回绕
    mixed = original.astype(np.int32, copy=True)
    for start, clip in overlays:
        end = start + clip.size
        if start < 0 or end > mixed.size:
            raise ValueError(
                f"口述片段越界：start={start}, end={end}, 原声长度={mixed.size}"
            )
        mixed[start:end] += clip.astype(np.int32)
    # 饱和限幅到 int16
    np.clip(mixed, -32768, 32767, out=mixed)
    return mixed.astype(np.int16, copy=False)
