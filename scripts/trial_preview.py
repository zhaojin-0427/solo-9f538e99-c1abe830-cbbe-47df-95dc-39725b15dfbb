#!/usr/bin/env python3
"""试播功能真机演练脚本（对运行中的服务发真实 HTTP 请求）。

用法：
    pip install httpx numpy
    uvicorn app.main:app --host 127.0.0.1 --port 8000
    python scripts/trial_preview.py [http://127.0.0.1:8000]

脚本会：生成素材 -> /api/mix 建任务 -> 开试播，并逐项验证
取段标记、封装失败不消耗采样、约停/截断/暂停/resume、
**封装期间约停**竞态、期限内找不到停点、一次一个停点、
以及 12 路并发取段不重不漏。退出码 0 表示全部符合预期。
"""

from __future__ import annotations

import base64
import sys
import tempfile
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np

SR = 48000
PASS: list[str] = []
FAIL: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        PASS.append(name)
        print(f"  PASS  {name} {detail}")
    else:
        FAIL.append(name)
        print(f"  FAIL  {name} {detail}")


def make_wav(samples: np.ndarray) -> bytes:
    import io

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(samples.astype(np.int16).tobytes())
    return buf.getvalue()


def parse_wav(data: bytes) -> np.ndarray:
    import io

    with wave.open(io.BytesIO(data), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").copy()


def build_job(client: httpx.Client) -> str:
    total_ms = 8000
    original = np.zeros(total_ms * SR // 1000, dtype=np.int16)
    narration = {"id": "ad1", "window_start_ms": 0, "window_end_ms": 6000}
    long_wav = make_wav(np.full(800 * SR // 1000, 1000, np.int16))   # 800ms
    short_wav = make_wav(np.full(400 * SR // 1000, 500, np.int16))
    plan = {
        "dialogue": [{"start_ms": 1000, "end_ms": 2000}],
        "narrations": [narration],
    }
    files = [
        ("original", ("original.wav", make_wav(original), "audio/wav")),
        ("long_files", ("l.wav", long_wav, "audio/wav")),
        ("short_files", ("s.wav", short_wav, "audio/wav")),
    ]
    r = client.post("/api/mix", data={"plan": __import__("json").dumps(plan)}, files=files)
    assert r.status_code == 201, r.text
    job_id = r.json()["job_id"]
    item = r.json()["manifest"]["items"][0]
    print(f"已建混音任务 {job_id}；口述排程 {item['start_ms']}..{item['end_ms']}ms")
    return job_id


def new_preview(client: httpx.Client, job_id: str) -> str:
    r = client.post(f"/api/jobs/{job_id}/previews")
    assert r.status_code == 201, r.text
    return r.json()["session_id"]


def main(base_url: str) -> int:
    with httpx.Client(base_url=base_url, timeout=30) as client:
        h = client.get("/health")
        assert h.status_code == 200, "服务未启动或 /health 不可用"
        print(f"服务健康：{h.json()}\n")

        job_id = build_job(client)
        stop_2000ms = 2000 * 48  # 口述 0..800，对白 1000..2000；800 后空档不足 500

        # ---- 1. 基本取段 + 起止标记 + 可播放 WAV ---------------------
        print("[1] 基本取段与标记")
        sid = new_preview(client, job_id)
        r = client.post(f"/api/previews/{sid}/segments", json={"samples": 4800})
        b = r.json()
        check("取段 200", r.status_code == 200, str(r.status_code))
        check("起点为 0", b["start_sample"] == 0)
        check("终点为 4800", b["end_sample"] == 4800)
        wav = parse_wav(base64.b64decode(b["wav_base64"]))
        check("base64 解出 4800 采样 WAV", wav.size == 4800)
        raw = client.get(b["wav_url"])
        check(
            "wav_url 头部分段标记一致",
            raw.headers.get("x-start-sample") == "0"
            and raw.headers.get("x-end-sample") == "4800",
        )

        # ---- 2. 封装失败不消耗采样 -----------------------------------
        print("\n[2] 封装失败不消耗采样")
        sid = new_preview(client, job_id)
        bad = client.post(
            f"/api/previews/{sid}/segments",
            json={"samples": 2048, "fail_packaging": True},
        )
        check("故障注入返回 500", bad.status_code == 500, str(bad.status_code))
        check(
            "响应声明 samples_consumed=false",
            bad.json()["detail"].get("samples_consumed") is False,
        )
        check(
            "失败后首个未交付采样仍为 0",
            bad.json()["detail"]["session"]["first_undelivered_sample"] == 0,
        )
        ok = client.post(f"/api/previews/{sid}/segments", json={"samples": 2048})
        check(
            "重试从 0 开始（未消耗）",
            ok.json()["start_sample"] == 0 and ok.json()["end_sample"] == 2048,
        )

        # ---- 3. 期限内找不到停点：提示且试播照常 ---------------------
        print("\n[3] 期限过紧 -> booked=false，试播照常")
        sid = new_preview(client, job_id)
        r = client.post(f"/api/previews/{sid}/stop", json={"deadline_sample": 10})
        j = r.json()["booking"]
        check("约停接口 200", r.status_code == 200)
        check("booked=false", j["booked"] is False and j["reason"] == "past_deadline")
        seg = client.post(f"/api/previews/{sid}/segments", json={"samples": 100})
        check("未约停成功时取段照常", seg.json()["start_sample"] == 0 and seg.json()["end_sample"] == 100)

        # ---- 4. 一次只约一个停点 + 取消 ------------------------------
        print("\n[4] 一次一个停点 / 取消后可再约")
        sid = new_preview(client, job_id)
        r1 = client.post(f"/api/previews/{sid}/stop", json={"deadline_ms": 6000})
        check("首次约停成功", r1.json()["booking"]["booked"] is True)
        r2 = client.post(f"/api/previews/{sid}/stop", json={"deadline_sample": 10**9})
        check("第二次约停 409", r2.status_code == 409 and r2.json()["detail"]["error"] == "stop_already_booked")
        d = client.delete(f"/api/previews/{sid}/stop")
        check("取消在途停点 200", d.status_code == 200)
        r3 = client.post(f"/api/previews/{sid}/stop", json={"deadline_sample": 10**9})
        check("取消后可重新约停", r3.json()["booking"]["booked"] is True)

        # ---- 5. 跨点取段：截断、暂停、resume 续取 --------------------
        print("\n[5] 跨停点取段 -> 截断/暂停/resume")
        sid = new_preview(client, job_id)
        r = client.post(f"/api/previews/{sid}/stop", json={"deadline_sample": 10**9})
        check("停点为对白结束 2000ms", r.json()["stop_point"] == stop_2000ms,
              f"stop={r.json().get('stop_point')}")
        seg = client.post(f"/api/previews/{sid}/segments", json={"samples": 192000})
        b = seg.json()
        check("只交付到停点", b["start_sample"] == 0 and b["end_sample"] == stop_2000ms)
        check("标记 reached_stop/paused", b["reached_stop"] and b["paused"])
        blocked = client.post(f"/api/previews/{sid}/segments", json={"samples": 10})
        check("暂停时取段 409 preview_paused", blocked.status_code == 409)
        rs = client.post(f"/api/previews/{sid}/resume")
        check("resume 成功", rs.status_code == 200 and rs.json()["paused"] is False)
        nxt = client.post(f"/api/previews/{sid}/segments", json={"samples": 24000})
        check("恢复后从停点续取", nxt.json()["start_sample"] == stop_2000ms
              and nxt.json()["end_sample"] == stop_2000ms + 24000)

        # ---- 6. 封装 WAV 期间约停（竞态） ----------------------------
        print("\n[6] 封装期间约停：先约成的停点约束在途段")
        sid = new_preview(client, job_id)
        box: dict = {}

        def slow_fetch() -> None:
            with httpx.Client(base_url=base_url, timeout=30) as c:
                rr = c.post(
                    f"/api/previews/{sid}/segments",
                    json={"samples": 192000, "package_delay_ms": 2000},
                )
                box["status"] = rr.status_code
                box["body"] = rr.json()

        t = threading.Thread(target=slow_fetch)
        t.start()
        time.sleep(0.7)  # 确保已认领并进入“封装中”
        book = client.post(f"/api/previews/{sid}/stop", json={"deadline_sample": 10**9})
        check("封装期间约停仍可立即成功", book.status_code == 200
              and book.json()["stop_point"] == stop_2000ms)
        t.join(timeout=10)
        b = box.get("body", {})
        check("在途段被截断到先约停点",
              box.get("status") == 200 and b.get("end_sample") == stop_2000ms,
              f"status={box.get('status')} end={b.get('end_sample')}")
        check("在途段到点暂停", bool(b.get("paused")) and bool(b.get("reached_stop")))
        client.post(f"/api/previews/{sid}/resume")
        nxt = client.post(f"/api/previews/{sid}/segments", json={"samples": 100})
        check("竞态后 resume 仍从停点续取", nxt.json()["start_sample"] == stop_2000ms)

        # ---- 7. 12 路并发取段：不重不漏 ------------------------------
        print("\n[7] 12 路并发取段不重不漏")
        sid = new_preview(client, job_id)
        total = 8000 * SR // 1000

        def pull(_: int):
            spans = []
            with httpx.Client(base_url=base_url, timeout=30) as c:
                while True:
                    rr = c.post(f"/api/previews/{sid}/segments", json={"samples": 4096})
                    if rr.status_code == 200:
                        j = rr.json()
                        spans.append((j["start_sample"], j["end_sample"]))
                    else:
                        assert rr.json()["detail"]["error"] == "preview_ended", rr.text
                        return spans

        with ThreadPoolExecutor(max_workers=12) as pool:
            results = list(pool.map(pull, range(12)))
        spans = sorted(s for one in results for s in one)
        no_overlap_gap = spans[0][0] == 0 and all(
            nxt_s == prev_e for (_, prev_e), (nxt_s, _) in zip(spans, spans[1:])
        )
        check("所有段首尾相接", no_overlap_gap, f"共 {len(spans)} 段")
        check("覆盖到片尾且总数一致",
              spans[-1][1] == total and sum(e - s for s, e in spans) == total)

    print(f"\n==== 结果：{len(PASS)} 通过，{len(FAIL)} 失败 ====")
    if FAIL:
        print("失败项：")
        for n in FAIL:
            print(" -", n)
        return 1
    print("全部符合预期 ✅")
    return 0


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    raise SystemExit(main(url.rstrip("/")))
