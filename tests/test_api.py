"""FastAPI 端到端集成测试：上传、求解、混音限幅、下载、无解 422。"""

import io
import json
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests.wavtools import SR, make_wav, parse_wav


def _upload(
    original: bytes,
    narrations: list[dict],
    longs: list[bytes],
    shorts: list[bytes],
    dialogue: list[dict] | None = None,
):
    files = []
    for wav in longs:
        files.append(("long_files", ("long.wav", wav, "audio/wav")))
    for wav in shorts:
        files.append(("short_files", ("short.wav", wav, "audio/wav")))
    files.append(("original", ("original.wav", original, "audio/wav")))
    data = {
        "plan": json.dumps(
            {"dialogue": dialogue or [], "narrations": narrations},
            ensure_ascii=False,
        )
    }
    return TestClient(app).post(
        "/api/mix", data=data, files=files, follow_redirects=False
    )


def test_full_pipeline_long_yield_and_mix_clip():
    """三条口述共用 3000ms 窗口：只能保留 1 个长版；校验混音与清单。"""
    original = np.zeros(SR * 4000 // 1000, dtype=np.int16)  # 4000ms 原声（192000 采样）
    # 让原声带非零基底，验证“其他采样不变”
    original[:] = 200

    narrations = [
        {"id": f"n{i}", "window_start_ms": 0, "window_end_ms": 3000}
        for i in range(1, 4)
    ]
    longs = [make_wav(np.full(SR * 1200 // 1000, 1000, np.int16)) for _ in range(3)]
    shorts = [make_wav(np.full(SR * 700 // 1000, 500, np.int16)) for _ in range(3)]

    resp = _upload(make_wav(original), narrations, longs, shorts)
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["long_version_count"] == 1
    assert body["short_version_count"] == 2
    job_id = body["job_id"]

    manifest = body["manifest"]
    assert manifest["total_samples"] == original.size
    assert manifest["sample_rate_hz"] == SR
    versions = [it["selected_version"] for it in manifest["items"]]
    assert versions.count("long") == 1
    # 清单采样位置与时长自洽
    for it, spec in zip(manifest["items"], narrations):
        assert it["start_sample"] >= spec["window_start_ms"] * SR // 1000
        assert it["end_sample"] <= spec["window_end_ms"] * SR // 1000
        assert it["end_sample"] > it["start_sample"]
        assert it["end_ms"] > it["start_ms"]
    # 口述之间不重叠
    for prev, nxt in zip(manifest["items"], manifest["items"][1:]):
        assert nxt["start_sample"] >= prev["end_sample"]

    # 下载混音
    client = TestClient(app)
    dl = client.get(f"/api/jobs/{job_id}/mix.wav")
    assert dl.status_code == 200
    assert dl.headers["content-type"] == "audio/wav"
    mixed = parse_wav(dl.content)
    assert mixed.size == original.size  # 总长度不变

    # 未叠加区域原声采样保持不变
    covered = np.zeros(original.size, dtype=bool)
    for it in manifest["items"]:
        covered[it["start_sample"]:it["end_sample"]] = True
    np.testing.assert_array_equal(mixed[~covered], original[~covered])

    # 叠加区域数值正确（1000+200=1200；500+200=700），无溢出
    for it in manifest["items"]:
        seg = mixed[it["start_sample"]:it["end_sample"]]
        expected = 1200 if it["selected_version"] == "long" else 700
        assert np.all(seg == expected)

    # 清单与任务接口
    mf = client.get(f"/api/jobs/{job_id}/manifest")
    assert mf.status_code == 200
    assert mf.json()["items"] == manifest["items"]
    info = client.get(f"/api/jobs/{job_id}")
    assert info.status_code == 200
    assert info.json()["job_id"] == job_id


def test_clipping_saturates_without_wrap_around():
    """相加超 int16 范围时限幅到 32767 / -32768，不发生回绕。"""
    client = TestClient(app)
    duration_ms = 100
    narrations = [{"id": "loud", "window_start_ms": 0, "window_end_ms": duration_ms}]

    # 正向饱和：30000 + 10000 = 40000 -> 32767（长版被选中，铺满窗口）
    original_pos = np.full(SR // 10, 30000, np.int16)
    long_pos = make_wav(np.full(SR // 10, 10000, np.int16))
    short_pos = make_wav(np.full(SR // 20, 1, np.int16))
    resp = _upload(
        make_wav(original_pos), narrations, [long_pos], [short_pos]
    )
    assert resp.status_code == 201, resp.text
    mixed_pos = parse_wav(
        client.get(f"/api/jobs/{resp.json()['job_id']}/mix.wav").content
    )
    assert np.all(mixed_pos == 32767)

    # 负向饱和：-30000 + (-10000) = -40000 -> -32768
    original_neg = np.full(SR // 10, -30000, np.int16)
    long_neg = make_wav(np.full(SR // 10, -10000, np.int16))
    short_neg = make_wav(np.full(SR // 20, -1, np.int16))
    resp = _upload(
        make_wav(original_neg), narrations, [long_neg], [short_neg]
    )
    assert resp.status_code == 201, resp.text
    mixed_neg = parse_wav(
        client.get(f"/api/jobs/{resp.json()['job_id']}/mix.wav").content
    )
    assert np.all(mixed_neg == -32768)


def test_dialogue_protection_end_to_end():
    """对白 [1000,2000) 内不允许出现口述采样。"""
    original = np.zeros(SR * 6000 // 1000, np.int16)  # 6000ms
    narrations = [{"id": "a", "window_start_ms": 0, "window_end_ms": 5000}]
    long_wav = make_wav(np.full(SR * 1500 // 1000, 900, np.int16))
    short_wav = make_wav(np.full(SR * 500 // 1000, 300, np.int16))
    dialogue = [{"start_ms": 1000, "end_ms": 2000}]

    resp = _upload(
        make_wav(original), narrations, [long_wav], [short_wav], dialogue
    )
    assert resp.status_code == 201, resp.text
    item = resp.json()["manifest"]["items"][0]
    # 长版 1500ms 放不进对白前 1000ms 空隙 -> 整体移到对白之后
    assert item["selected_version"] == "long"
    assert item["start_ms"] == 2000
    assert item["end_ms"] == 3500

    mixed = parse_wav(
        TestClient(app)
        .get(f"/api/jobs/{resp.json()['job_id']}/mix.wav")
        .content
    )
    d0, d1 = SR, 2 * SR
    assert np.all(mixed[d0:d1] == 0)  # 对白时段保持原声（静音）
    assert np.all(mixed[2 * SR:2 * SR + SR * 1500 // 1000] == 900)


def test_no_solution_returns_422_and_creates_nothing():
    """排不下全部口述 -> 422，且不产生可下载任务。

    第二条短版本身放得进窗口，但第一条占满对白前空间、对白又占住后续时段，
    两条无法同时排入，由求解器判定无解。
    """
    original = np.zeros(SR * 2000 // 1000, np.int16)  # 2000ms
    narrations = [
        {"id": "ok", "window_start_ms": 0, "window_end_ms": 1500},
        {"id": "bad", "window_start_ms": 0, "window_end_ms": 1500},
    ]
    longs = [
        make_wav(np.full(SR, 10, np.int16)),  # 1000ms
        make_wav(np.full(SR, 10, np.int16)),
    ]
    shorts = [
        make_wav(np.full(SR // 2, 5, np.int16)),  # 500ms
        make_wav(np.full(SR * 600 // 1000, 5, np.int16)),  # 600ms
    ]
    # 对白 [1000,1500)：第一条最早 0 起播（短 500ms），第二条最早 500ms 起，
    # 需 600ms => 结束于 1100ms，压对白 => 无解
    dialogue = [{"start_ms": 1000, "end_ms": 1500}]
    resp = _upload(
        make_wav(original), narrations, longs, shorts, dialogue
    )
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert detail["error"] == "no_feasible_schedule"
    assert detail["failed_narration_index"] == 2
    assert detail["failed_narration_id"] == "bad"


def test_bad_audio_format_rejected():
    """非 48kHz/16bit/单声道 PCM 的文件返回 400。"""
    original = make_wav(np.zeros(SR // 10, np.int16))
    narrations = [{"id": "a", "window_start_ms": 0, "window_end_ms": 1000}]
    good = make_wav(np.full(SR // 20, 1, np.int16))

    # 手工拼一个双声道 WAV
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(np.zeros(SR // 10, dtype="<i2").tobytes())
    stereo = buf.getvalue()

    resp = _upload(stereo, narrations, [good], [good])
    assert resp.status_code == 400
    assert "单声道" in resp.text
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(np.zeros(100, dtype="<i2").tobytes())
    resp = _upload(original, narrations, [buf.getvalue()], [good])
    assert resp.status_code == 400
    assert "48000" in resp.text


def test_invalid_plan_and_count_mismatch():
    """plan JSON 非法、口述超限、文件数量不匹配均返回 4xx。"""
    client = TestClient(app)
    original = make_wav(np.zeros(SR // 10, np.int16))
    good = make_wav(np.full(SR // 20, 1, np.int16))

    # 坏 JSON
    resp = client.post(
        "/api/mix",
        data={"plan": "{not json"},
        files=[("original", ("o.wav", original, "audio/wav"))],
    )
    assert resp.status_code == 400

    # 33 条口述
    specs = [
        {"id": f"n{i}", "window_start_ms": 0, "window_end_ms": 1000}
        for i in range(33)
    ]
    resp = _upload(original, specs, [good] * 33, [good] * 33)
    assert resp.status_code == 400
    assert "32" in resp.text

    # 文件数量不匹配
    specs = [{"id": "n1", "window_start_ms": 0, "window_end_ms": 1000}]
    resp = _upload(original, specs, [good, good], [good])
    assert resp.status_code == 400


def test_job_lifecycle_and_404():
    """任务清单/下载/删除的生命周期。"""
    client = TestClient(app)
    original = make_wav(np.zeros(SR // 10, np.int16))
    specs = [{"id": "n1", "window_start_ms": 0, "window_end_ms": 50}]
    wav = make_wav(np.full(SR // 50, 7, np.int16))
    resp = _upload(original, specs, [wav], [wav])
    job_id = resp.json()["job_id"]
    assert client.get(f"/api/jobs/{job_id}").status_code == 200
    assert client.delete(f"/api/jobs/{job_id}").status_code == 200
    assert client.get(f"/api/jobs/{job_id}").status_code == 404
    assert client.get(f"/api/jobs/nonexistent/mix.wav").status_code == 404


def test_health_and_docs():
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    docs = client.get("/docs")
    assert docs.status_code == 200
    openapi = client.get("/openapi.json").json()
    assert "/api/mix" in openapi["paths"]


@pytest.mark.parametrize(
    "plan",
    [
        {"narrations": []},  # 空口述
        {
            "narrations": [
                {"id": "x", "window_start_ms": 100, "window_end_ms": 100}
            ]
        },  # 零长度窗口
        {
            "dialogue": [{"start_ms": 500, "end_ms": 200}],
            "narrations": [
                {"id": "x", "window_start_ms": 0, "window_end_ms": 1000}
            ],
        },  # 反向对白区间
    ],
)
def test_plan_validation_rules(plan):
    client = TestClient(app)
    original = make_wav(np.zeros(SR // 10, np.int16))
    good = make_wav(np.full(SR // 20, 1, np.int16))
    n = len(plan.get("narrations", []))
    resp = client.post(
        "/api/mix",
        data={"plan": json.dumps(plan)},
        files=[
            ("original", ("o.wav", original, "audio/wav")),
            *[("long_files", ("l.wav", good, "audio/wav")) for _ in range(n)],
            *[("short_files", ("s.wav", good, "audio/wav")) for _ in range(n)],
        ],
    )
    assert resp.status_code == 400
