"""试播功能测试：

- 停点规划纯函数（对白/口述避让、500ms 空档、期限、片尾边界）
- PreviewSession：标记、失败回滚、并发不重不漏、封装期间约停的竞态
- HTTP 端到端：开场、取段、约停、截断暂停、resume、409/404、故障钩子
"""

import base64
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.preview import (
    REQUIRED_GAP_SAMPLES as GAP,
    PreviewSession,
    StopAheadOfSegment,
    find_earliest_stop,
    plan_stop,
)
from app.state import job_store, preview_store
from tests.wavtools import SR, make_wav, parse_wav

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def ms(v: int) -> int:
    return v * SR // 1000


def upload_mix(
    client: TestClient,
    *,
    total_ms: int = 4000,
    dialogue: list[dict] | None = None,
    narrations: list[dict] | None = None,
    long_ms: int = 800,
    short_ms: int = 400,
):
    """通过真实 /api/mix 建任务，返回响应 JSON。"""
    original = np.zeros(ms(total_ms), dtype=np.int16)
    if narrations is None:
        narrations = [{"id": "a1", "window_start_ms": 0, "window_end_ms": total_ms}]
    longs = [make_wav(np.full(ms(long_ms), 1000, np.int16)) for _ in narrations]
    shorts = [make_wav(np.full(ms(short_ms), 500, np.int16)) for _ in narrations]
    files = [("original", ("o.wav", make_wav(original), "audio/wav"))]
    files += [("long_files", (f"l{i}.wav", w, "audio/wav")) for i, w in enumerate(longs)]
    files += [("short_files", (f"s{i}.wav", w, "audio/wav")) for i, w in enumerate(shorts)]
    data = {
        "plan": json.dumps(
            {"dialogue": dialogue or [], "narrations": narrations},
            ensure_ascii=False,
        )
    }
    resp = client.post("/api/mix", data=data, files=files)
    assert resp.status_code == 201, resp.text
    return resp.json()


@pytest.fixture(autouse=True)
def _clean_stores():
    yield
    # 每个测试后清空内存单例，避免相互干扰
    job_store._jobs.clear()
    preview_store._sessions.clear()


# ---------------------------------------------------------------------------
# find_earliest_stop 纯函数
# ---------------------------------------------------------------------------


def test_stop_at_cursor_when_initial_gap_long_enough():
    total = ms(5000)
    assert find_earliest_stop([], 0, total) == 0
    # 起点在长空档中央，也立即成立
    assert find_earliest_stop([(ms(100), ms(200))], ms(500), total) == ms(500)


def test_stop_waits_until_current_speech_ends():
    total = ms(5000)
    occupied = [(ms(1000), ms(2000))]
    # 从 0 起：区间与 [0,500ms) 不相交（1000ms 才开始）=> p=0 已满足
    assert find_earliest_stop(occupied, 0, total) == 0
    # 从区间内部起：必须等到 2000ms 说完
    assert find_earliest_stop(occupied, ms(1500), total) == ms(2000)
    # 从区间起点起同样让到终点
    assert find_earliest_stop(occupied, ms(1000), total) == ms(2000)


def test_stop_needs_full_500ms_gap_and_skips_short_gaps():
    total = ms(8000)
    # 说话 [1000,2000)，间隔只有 200ms，下一段 [2200,4000)
    occupied = [(ms(1000), ms(2000)), (ms(2200), ms(4000))]
    # p=0 时第一段在 1000ms > 500ms 窗口外 => 0 可行
    assert find_earliest_stop(occupied, 0, total) == 0
    # 从 1500ms（第一段中）起：让到 2000；但 [2000,2500) 被 2200 段侵入 => 让到 4000
    assert find_earliest_stop(occupied, ms(1500), total) == ms(4000)


def test_stop_accepts_gap_of_exactly_500ms():
    total = ms(5000)
    occupied = [(0, ms(1000)), (ms(1500), ms(3000))]  # 空档恰好 500ms
    p = find_earliest_stop(occupied, 0, total)
    assert p == ms(1000)
    # 空档 499ms 则不行，让到 3000
    occupied2 = [(0, ms(1000)), (ms(1499), ms(3000))]
    assert find_earliest_stop(occupied2, 0, total) == ms(3000)


def test_stop_none_when_tail_too_short():
    # 片尾只剩 400ms，凑不齐 500ms
    assert find_earliest_stop([], 0, ms(400)) is None
    occupied = [(0, ms(1000))]
    assert find_earliest_stop(occupied, 0, ms(1400)) is None
    # 恰好 500ms 片尾空档可以
    assert find_earliest_stop(occupied, 0, ms(1500)) == ms(1000)


def test_plan_stop_deadline_and_manifest():
    manifest = {
        "total_samples": ms(10000),
        "dialogue_ms": [{"start_ms": 1000, "end_ms": 2000}],
        "items": [{"start_sample": 0, "end_sample": ms(800)}],
    }
    # 口述 [0,800) 结束后，到对白 1000 只有 200ms；让过对白到 2000，其后空档足够
    plan = plan_stop(manifest, 0, ms(5000))
    assert plan["booked"] is True
    assert plan["stop_point"] == ms(2000)

    late = plan_stop(manifest, 0, ms(1500))
    assert late["booked"] is False
    assert late["reason"] == "past_deadline"
    assert late["earliest_possible_stop"] == ms(2000)

    no_gap = plan_stop({"total_samples": ms(400), "dialogue_ms": [], "items": []}, 0, 10**9)
    assert no_gap["booked"] is False
    assert no_gap["reason"] == "no_safe_gap"


# ---------------------------------------------------------------------------
# PreviewSession 状态机 / 并发
# ---------------------------------------------------------------------------


def _session(total: int = 100_000, occupied=None, encoder=None):
    samples = np.arange(total, dtype=np.int32).astype(np.int16)
    manifest = {"total_samples": total, "dialogue_ms": [], "items": []}
    if occupied:
        # 直接塞 items 形式的采样区间
        manifest["items"] = [
            {"start_sample": s, "end_sample": e} for s, e in occupied
        ]
    return PreviewSession(
        session_id="s1",
        job_id="j1",
        samples=samples,
        manifest=manifest,
        encoder=encoder or (lambda arr: make_wav(arr)),
    )


def test_session_fetch_marks_and_wav_contents():
    session = _session(10_000)
    r1 = session.fetch_segment(1500)
    assert (r1.start_sample, r1.end_sample) == (0, 1500)
    assert parse_wav(r1.wav).tolist() == list(range(1500))

    r2 = session.fetch_segment(2500)
    assert (r2.start_sample, r2.end_sample) == (1500, 4000)
    assert session.first_undelivered_sample() == 4000


def test_packaging_failure_releases_samples():
    session = _session(10_000)
    ok = session.fetch_segment(1000)
    assert ok.end_sample == 1000

    with pytest.raises(Exception):
        session.fetch_segment(3000, fail_packaging=True)
    # 失败不消耗采样：首个未交付仍是 1000
    assert session.first_undelivered_sample() == 1000

    again = session.fetch_segment(3000)
    assert (again.start_sample, again.end_sample) == (1000, 4000)


def test_real_encoder_exception_also_releases_samples(monkeypatch):
    import app.preview as pv

    def boom(_arr):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(pv, "write_wav", boom)
    # 新建会话在封装时动态解析到被 patch 的 write_wav
    session = PreviewSession("s", "j", np.zeros(5000, np.int16), {"total_samples": 5000})
    with pytest.raises(pv.PackagingFailed):
        session.fetch_segment(800)
    assert session.first_undelivered_sample() == 0  # 异常封装同样不消耗采样

    monkeypatch.undo()
    ok = session.fetch_segment(800)
    assert (ok.start_sample, ok.end_sample) == (0, 800)


def test_concurrent_fetches_are_disjoint_and_complete():
    total = 300_000
    session = _session(total)
    ranges: list[tuple[int, int]] = []
    lock = threading.Lock()
    barrier = threading.Barrier(8)

    def worker():
        barrier.wait()
        while True:
            try:
                r = session.fetch_segment(7777)
            except Exception:
                return
            with lock:
                ranges.append((r.start_sample, r.end_sample))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: worker(), range(8)))

    ranges.sort()
    assert ranges[0][0] == 0
    for (_, pe), (ns, _) in zip(ranges, ranges[1:]):
        assert ns == pe  # 不重不漏，首尾相接
    assert ranges[-1][1] == total
    assert sum(e - s for s, e in ranges) == total


def test_booked_stop_caps_fetches_and_resume_continues():
    total = ms(5000)
    # 人声 [1000,2000)：从 0 看 1000ms 才开始，500ms 空档在开头就成立 => 0；
    # 改为从首个未交付 1500 起约，停点应为 2000。
    session = _session(total, occupied=[(ms(1000), ms(2000))])
    session.fetch_segment(ms(1500))  # 交付 [0,1500)，首个未交付=1500
    booking = session.book_stop(deadline_sample=ms(4000))
    assert booking["booking"]["booked"] is True
    assert booking["stop_point"] == ms(2000)

    r = session.fetch_segment(ms(1000))  # 想拿 1000ms，越过停点
    assert r.start_sample == ms(1500)
    assert r.end_sample == ms(2000)
    assert r.reached_stop is True
    assert r.truncated_for_stop is True
    assert r.paused is True

    with pytest.raises(Exception):
        session.fetch_segment(10)  # paused

    snap = session.resume()
    assert snap["paused"] is False
    r2 = session.fetch_segment(ms(500))
    assert r2.start_sample == ms(2000)


def test_booking_during_packaging_truncates_inflight_segment():
    """封装进行中约停：先约成的停点截断尚在封装的跨点段。"""
    total = ms(6000)
    # 人声 [0,2000)，其后空档充足 => 从首个未交付采样 0 起最早停点为 2000
    session = _session(total, occupied=[(0, ms(2000))])
    entered = threading.Event()
    release = threading.Event()
    first = {"done": False}

    def encoder(arr: np.ndarray) -> bytes:
        if not first["done"]:
            first["done"] = True
            entered.set()
            release.wait(timeout=5)
        return make_wav(arr)

    session._encoder = encoder
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(session.fetch_segment, ms(4000))  # 认领 [0,4000ms)
        assert entered.wait(timeout=2)
        # 封装 WAV 期间约停，不被封装阻塞
        booking = session.book_stop(deadline_sample=ms(5000))
        assert booking["booking"]["stop_point"] == ms(2000)
        release.set()
        r = fut.result(timeout=5)

    assert (r.start_sample, r.end_sample) == (0, ms(2000))
    assert r.reached_stop and r.truncated_for_stop and r.paused
    assert session.first_undelivered_sample() == ms(2000)
    # 尾部 [2000,4000ms) 已归还：resume 后立刻可从 2000 取
    session.resume()
    r2 = session.fetch_segment(ms(500))
    assert r2.start_sample == ms(2000)


def test_out_of_order_claims_stop_ahead_release():
    """三个在途认领，停点 1500；最晚的 C 整体在停点之后，不交付并归还。"""
    total = 30000
    session = _session(total, occupied=[(0, 1500)])

    gate_a = threading.Event()
    gate_b = threading.Event()
    gate_c = threading.Event()
    a_started = threading.Event()
    b_started = threading.Event()
    c_started = threading.Event()

    def encoder(arr: np.ndarray) -> bytes:
        start = int(arr[0]) if arr.size else -1
        if start == 0:
            a_started.set(); gate_a.wait(5)
        elif start == 1000:
            b_started.set(); gate_b.wait(5)
        elif start == 2000:
            c_started.set(); gate_c.wait(5)
        return make_wav(arr)

    session._encoder = encoder
    with ThreadPoolExecutor(max_workers=3) as pool:
        fa = pool.submit(session.fetch_segment, 1000)
        assert a_started.wait(2)
        fb = pool.submit(session.fetch_segment, 1000)
        assert b_started.wait(2)
        fc = pool.submit(session.fetch_segment, 1000)
        assert c_started.wait(2)

        # 三个认领都在封装中，此时约停 1500
        assert session.book_stop(10**9)["stop_point"] == 1500

        gate_c.set()  # C=[2000,3000) 先完成决策 => 整体在停点之后
        with pytest.raises(StopAheadOfSegment):
            fc.result(timeout=5)

        gate_b.set()  # B=[1000,2000) 交付前缀到 1500 并暂停
        rb = fb.result(timeout=5)
        assert (rb.start_sample, rb.end_sample) == (1000, 1500)
        assert rb.reached_stop

        gate_a.set()  # A=[0,1000) 完整交付
        ra = fa.result(timeout=5)
        assert (ra.start_sample, ra.end_sample) == (0, 1000)

    # C 的采样已归还；B 的尾部 [1500,2000) 也归还；resume 后从 1500 连续取
    session.resume()
    r = session.fetch_segment(1000)
    assert (r.start_sample, r.end_sample) == (1500, 2500)


def test_concurrent_drain_after_stop_tiles_all_samples():
    """先约停：并发取段只覆盖 [0,S)；resume 后排空，整体仍不重不漏。"""
    total = ms(3000)
    stop = ms(1200)
    session = _session(total, occupied=[(0, stop)])
    assert session.book_stop(10**9)["stop_point"] == stop

    ranges: list[tuple[int, int]] = []
    lock = threading.Lock()

    def worker():
        while True:
            try:
                r = session.fetch_segment(4096)
            except Exception:
                return
            with lock:
                ranges.append((r.start_sample, r.end_sample))

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(worker) for _ in range(6)]
        for f in futs:
            f.result(timeout=10)

    assert sum(e - s for s, e in ranges) == stop
    ranges.sort()
    for (_, pe), (ns, _) in zip(ranges, ranges[1:]):
        assert ns == pe

    session.resume()
    rest: list[tuple[int, int]] = []
    while True:
        try:
            r = session.fetch_segment(10**9)
            rest.append((r.start_sample, r.end_sample))
        except Exception:
            break
    assert rest == [(stop, total)]


# ---------------------------------------------------------------------------
# HTTP 端到端
# ---------------------------------------------------------------------------


@pytest.fixture()
def client():
    return TestClient(app)


def _preview_for_job(client: TestClient, **kw):
    body = upload_mix(client, **kw)
    job_id = body["job_id"]
    resp = client.post(f"/api/jobs/{job_id}/previews")
    assert resp.status_code == 201, resp.text
    return job_id, resp.json()["session_id"]


def test_http_create_preview_and_fetch_marks(client):
    job_id, sid = _preview_for_job(client, total_ms=2000)
    snap = client.get(f"/api/previews/{sid}")
    assert snap.status_code == 200
    assert snap.json()["first_undelivered_sample"] == 0
    assert snap.json()["total_samples"] == ms(2000)

    resp = client.post(f"/api/previews/{sid}/segments", json={"samples": 4800})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert (body["start_sample"], body["end_sample"]) == (0, 4800)
    assert body["sample_count"] == 4800
    wav = parse_wav(base64.b64decode(body["wav_base64"]))
    assert wav.size == 4800

    # wav_url 回取与头部分段标记
    raw = client.get(body["wav_url"])
    assert raw.status_code == 200
    assert raw.headers["x-start-sample"] == "0"
    assert raw.headers["x-end-sample"] == "4800"
    assert parse_wav(raw.content).size == 4800

    snap2 = client.get(f"/api/previews/{sid}").json()
    assert snap2["first_undelivered_sample"] == 4800

    # query 形式也能取
    q = client.post(f"/api/previews/{sid}/segments?samples=1200")
    assert q.status_code == 200, q.text
    assert (q.json()["start_sample"], q.json()["end_sample"]) == (4800, 6000)


def test_http_raw_wav_format_and_headers(client):
    _, sid = _preview_for_job(client, total_ms=1000)
    resp = client.post(f"/api/previews/{sid}/segments?format=wav", json={"samples": 800})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    assert resp.headers["x-start-sample"] == "0"
    assert resp.headers["x-end-sample"] == "800"
    assert parse_wav(resp.content).size == 800


def test_http_book_stop_truncate_pause_resume(client):
    # 口述长版 800ms 被选中放在 [0,800)；对白 [1000,2000)。
    # 最早停点=800ms（其后到 1000 只有 200ms？不够 500！）
    # 800 -> 对白 1000 间隔 200ms <500，故让过对白到 2000ms。
    job_id, sid = _preview_for_job(
        client,
        total_ms=6000,
        dialogue=[{"start_ms": 1000, "end_ms": 2000}],
        long_ms=800,
        short_ms=400,
    )
    # 核对清单确实如此
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["manifest"]["items"][0]["start_ms"] == 0
    assert job["manifest"]["items"][0]["end_ms"] == 800

    resp = client.post(
        f"/api/previews/{sid}/stop", json={"deadline_sample": ms(5000)}
    )
    assert resp.status_code == 200, resp.text
    booking = resp.json()["booking"]
    assert booking["booked"] is True
    assert booking["stop_point"] == ms(2000)

    seg = client.post(f"/api/previews/{sid}/segments", json={"samples": ms(3000)})
    assert seg.status_code == 200, seg.text
    b = seg.json()
    assert b["end_sample"] == ms(2000)
    assert b["reached_stop"] is True and b["paused"] is True

    again = client.post(f"/api/previews/{sid}/segments", json={"samples": 10})
    assert again.status_code == 409
    assert again.json()["detail"]["error"] == "preview_paused"

    resume = client.post(f"/api/previews/{sid}/resume")
    assert resume.status_code == 200 and resume.json()["paused"] is False
    nxt = client.post(f"/api/previews/{sid}/segments", json={"samples": ms(500)})
    assert nxt.json()["start_sample"] == ms(2000)


def test_http_stop_not_found_keeps_preview_going(client):
    _, sid = _preview_for_job(
        client,
        total_ms=6000,
        dialogue=[{"start_ms": 1000, "end_ms": 2000}],
    )
    resp = client.post(f"/api/previews/{sid}/stop", json={"deadline_sample": 10})
    assert resp.status_code == 200
    body = resp.json()
    assert body["booking"]["booked"] is False
    assert body["booking"]["reason"] == "past_deadline"

    seg = client.post(f"/api/previews/{sid}/segments", json={"samples": 123})
    assert seg.status_code == 200
    assert seg.json()["start_sample"] == 0
    assert seg.json()["end_sample"] == 123


def test_http_only_one_stop_and_cancel(client):
    _, sid = _preview_for_job(client, total_ms=8000)
    r1 = client.post(f"/api/previews/{sid}/stop", json={"deadline_ms": 5000})
    assert r1.status_code == 200 and r1.json()["booking"]["booked"]
    r2 = client.post(f"/api/previews/{sid}/stop", json={"deadline_sample": 123})
    assert r2.status_code == 409
    assert r2.json()["detail"]["error"] == "stop_already_booked"

    d = client.delete(f"/api/previews/{sid}/stop")
    assert d.status_code == 200
    r3 = client.post(f"/api/previews/{sid}/stop", params={"deadline_sample": ms(4000)})
    assert r3.status_code == 200


def test_http_packaging_failure_does_not_consume(client):
    _, sid = _preview_for_job(client, total_ms=2000)
    bad = client.post(
        f"/api/previews/{sid}/segments",
        json={"samples": 2048, "fail_packaging": True},
    )
    assert bad.status_code == 500
    detail = bad.json()["detail"]
    assert detail["error"] == "wav_packaging_failed"
    assert detail["samples_consumed"] is False
    assert detail["session"]["first_undelivered_sample"] == 0

    ok = client.post(f"/api/previews/{sid}/segments", json={"samples": 2048})
    assert ok.status_code == 200
    assert ok.json()["start_sample"] == 0
    assert ok.json()["end_sample"] == 2048

    # 请求头注入方式同样生效
    bad2 = client.post(
        f"/api/previews/{sid}/segments?samples=100",
        headers={"X-Inject-Packaging-Failure": "1"},
    )
    assert bad2.status_code == 500
    ok2 = client.post(f"/api/previews/{sid}/segments?samples=100")
    assert (ok2.json()["start_sample"], ok2.json()["end_sample"]) == (2048, 2148)


def test_http_concurrent_segments_no_overlap_no_gap():
    """多线程 + 每线程独立 TestClient 打同一个 app/全局 store。"""
    local_client = TestClient(app)
    job_id, sid = _preview_for_job(local_client, total_ms=6000)  # 288000 采样
    total = ms(6000)

    def pull():
        c = TestClient(app)
        got = []
        while True:
            r = c.post(f"/api/previews/{sid}/segments", json={"samples": 4096})
            if r.status_code == 200:
                b = r.json()
                got.append((b["start_sample"], b["end_sample"]))
            else:
                assert r.json()["detail"]["error"] == "preview_ended"
                return got

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(lambda _: pull(), range(10)))

    ranges = [span for one in results for span in one]
    ranges.sort()
    assert ranges[0] == (0, 4096)
    for (_, pe), (ns, _) in zip(ranges, ranges[1:]):
        assert ns == pe
    assert ranges[-1][1] == total


def test_http_404_and_docs():
    c = TestClient(app)
    assert c.post("/api/jobs/nope/previews").status_code == 404
    assert c.get("/api/previews/nope").status_code == 404
    assert c.post("/api/previews/nope/segments", json={"samples": 1}).status_code == 404
    docs = c.get("/docs")
    assert docs.status_code == 200
    schema = c.get("/openapi.json").json()
    assert "/api/previews/{session_id}/segments" in schema["paths"]
    assert "/api/previews/{session_id}/stop" in schema["paths"]


def test_http_create_preview_requires_job_id_body():
    c = TestClient(app)
    r = c.post("/api/previews", json={"job_id": "missing"})
    assert r.status_code == 404
    r2 = c.post("/api/previews", json={})
    assert r2.status_code == 400


def test_http_query_create_and_path_aliases(client):
    job_id, sid = _preview_for_job(client, total_ms=1000)
    # query 参数传 job_id 开场
    q = client.post(f"/api/previews?job_id={job_id}")
    assert q.status_code == 201
    sid2 = q.json()["session_id"]
    # 两套路径别名都可用
    assert client.get(f"/api/preview/{sid2}").status_code == 200
    seg = client.post(f"/api/preview-sessions/{sid2}/segments", json={"samples": 50})
    assert seg.status_code == 200
    st = client.post(f"/api/preview/{sid2}/stop", params={"deadline_sample": 10**9})
    assert st.status_code == 200
    assert client.post(f"/api/preview/{sid2}/resume").status_code == 200
    # 原会话未受影响
    assert client.get(f"/api/preview-sessions/{sid}").status_code == 200
