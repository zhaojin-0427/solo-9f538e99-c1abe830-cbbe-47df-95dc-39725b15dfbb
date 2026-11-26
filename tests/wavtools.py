"""测试辅助：生成与解析 48kHz/16bit/单声道 PCM WAV。"""

import io
import wave

import numpy as np

SR = 48000


def make_wav(samples: np.ndarray) -> bytes:
    if samples.dtype != np.int16:
        samples = samples.astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def make_wav_ms(duration_ms: int, fill: int = 1000) -> bytes:
    n = duration_ms * SR // 1000
    return make_wav(np.full(n, fill, dtype=np.int16))


def parse_wav(data: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(data), "rb") as wf:
        assert wf.getframerate() == SR
        assert wf.getsampwidth() == 2
        assert wf.getnchannels() == 1
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").copy()


def silence_wav_ms(duration_ms: int) -> bytes:
    n = duration_ms * SR // 1000
    return make_wav(np.zeros(n, dtype=np.int16))
