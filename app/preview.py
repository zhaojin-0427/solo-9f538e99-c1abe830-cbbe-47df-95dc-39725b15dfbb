"""试播会话与“安全停点”核心逻辑。

主持人临时插话时，试播不能截断对白或口述：约停时依据混音任务清单中的对白与
口述时段，从**首个未交付采样**起寻找最早的停点 ``p``，满足：

1. ``p <= deadline_sample``（停点在主持人给出的最迟暂停位置之前/恰好）；
2. ``[p, p + 500ms)`` 内没有任何对白/口述时段，即停点后至少有
   500 毫秒连续空档；
3. ``p + 500ms <= total_samples``（空档位于节目时间线内）。

停点 ``p`` 是半开区间边界：只交付 ``[start, p)`` 的采样，到 ``p`` 暂停，
恢复后从 ``p`` 续取。

并发与一致性设计（``PreviewSession``）：

- 采样空间用“空闲区间表 + 在途认领”分配。取段先在锁内原子认领一段连续区间，
  WAV 封装在锁外执行，因此并发取段得到互不相交、合起来不重不漏的区间；
- 封装失败/注入故障时把认领区间完整归还空闲表，**不消耗任何采样**；
- 约停、认领、提交/中止共用同一把锁并在线性化点读取停点：先约成的停点一定
  会截断此后提交的、尚未交付的段（包括已经在封装中的段）；
- 跨过停点的段只提交 ``[start, stop_point)`` 前缀，尾部归还空闲表，会话进入
  paused；resume 后从停点继续。
"""

from __future__ import annotations

import base64
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import SAMPLES_PER_MS, SAMPLE_RATE
from .audio import write_wav

#: 停点后要求的最短连续空档：500ms（48kHz 下 24000 采样）
REQUIRED_GAP_MS = 500
REQUIRED_GAP_SAMPLES = REQUIRED_GAP_MS * SAMPLES_PER_MS

#: 试播会话最多保留的已封装段数量（供 GET audio.wav 回取）
MAX_SEGMENT_RECORDS = 128
#: 每个试播会话保留段的总字节上限（超出后从最旧段开始淘汰）
MAX_SEGMENT_RECORD_BYTES = 64 * 1024 * 1024


class PreviewError(Exception):
    """试播领域错误基类。"""

    code = "preview_error"
    http_status = 409


class PreviewPaused(PreviewError):
    code = "preview_paused"
    http_status = 409

    def __init__(self, stop_point: int):
        self.stop_point = stop_point
        super().__init__(f"试播已在停点 {stop_point} 暂停，请先 resume")


class PreviewEnded(PreviewError):
    code = "preview_ended"
    http_status = 409


class StopAlreadyBooked(PreviewError):
    code = "stop_already_booked"
    http_status = 409

    def __init__(self, stop_point: int, paused: bool):
        self.stop_point = stop_point
        self.paused = paused
        super().__init__(
            f"已有{'到达并暂停的' if paused else '在途'}停点 {stop_point}，"
            "一次只能约一个停点"
        )


class StopAheadOfSegment(PreviewError):
    """并发场景：某在途认领整体位于新约停点之后，本段不交付任何采样。"""

    code = "stop_point_before_segment"
    http_status = 409

    def __init__(self, stop_point: int, segment_start: int):
        self.stop_point = stop_point
        self.segment_start = segment_start
        super().__init__(
            f"停点 {stop_point} 在本段起点 {segment_start} 之前，"
            "本段采样不予交付并已归还"
        )


class PackagingFailed(PreviewError):
    code = "wav_packaging_failed"
    http_status = 500


class PreviewNotFound(KeyError):
    """试播会话不存在或已过期。"""


# ---------------------------------------------------------------------------
# 区间运算与停点规划（纯函数，便于单测）
# ---------------------------------------------------------------------------


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """合并重叠/相接区间，返回按起点升序的半开区间列表。"""
    if not intervals:
        return []
    ordered = sorted((int(s), int(e)) for s, e in intervals if e > s)
    if not ordered:
        return []
    merged: list[list[int]] = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def occupied_intervals_from_manifest(manifest: dict) -> list[tuple[int, int]]:
    """从混音清单提取“有人声”的采样区间（对白 + 口述），合并并排序。"""
    intervals: list[tuple[int, int]] = []
    for d in manifest.get("dialogue_ms", []) or []:
        intervals.append(
            (int(d["start_ms"]) * SAMPLES_PER_MS, int(d["end_ms"]) * SAMPLES_PER_MS)
        )
    for item in manifest.get("items", []) or []:
        intervals.append((int(item["start_sample"]), int(item["end_sample"])))
    return merge_intervals(intervals)


def find_earliest_stop(
    occupied: list[tuple[int, int]],
    first_undelivered_sample: int,
    total_samples: int,
    gap_samples: int = REQUIRED_GAP_SAMPLES,
) -> int | None:
    """从首个未交付采样起找最早的安全停点。

    返回满足“之后 ``gap_samples`` 个采样连续无 occupied 区间”的最早位置；
    节目剩余长度不足一个完整空档时返回 None。

    思路：候选 p 初始为 first_undelivered；依次扫描 occupied 区间，若当前区间
    与 ``[p, p+gap)`` 相交，则 p 至少要移到该区间终点（等当前对白/口述说完），
    否则 ``[p, p+gap)`` 已是空档，p 即答案。
    """
    p = max(0, int(first_undelivered_sample))
    if p >= total_samples or gap_samples <= 0:
        return None
    for start, end in occupied:
        if end <= p:
            continue  # 完全在候选点之前
        if start >= p + gap_samples:
            break  # 下一段人声在空档窗口之后开始 => [p, p+gap) 空闲
        # 该区间与 [p, p+gap) 相交，停点必须让到它结束之后
        p = end
    if p + gap_samples > total_samples:
        return None  # 片尾前凑不齐 500ms 连续空档
    return p


def plan_stop(
    manifest: dict,
    first_undelivered_sample: int,
    deadline_sample: int,
    total_samples: int | None = None,
    gap_samples: int = REQUIRED_GAP_SAMPLES,
) -> dict:
    """约停规划：在期限内找最早停点，返回结构化结论（不改动任何状态）。"""
    total = (
        int(total_samples)
        if total_samples is not None
        else int(manifest.get("total_samples", 0))
    )
    occupied = occupied_intervals_from_manifest(manifest)
    earliest = find_earliest_stop(
        occupied, first_undelivered_sample, total, gap_samples
    )
    base = {
        "first_undelivered_sample": int(first_undelivered_sample),
        "deadline_sample": int(deadline_sample),
        "total_samples": total,
        "gap_samples": gap_samples,
        "gap_ms": gap_samples // SAMPLES_PER_MS,
        "earliest_possible_stop": earliest,
        "earliest_possible_stop_ms": (
            None if earliest is None else earliest * 1000 // SAMPLE_RATE
        ),
    }
    if earliest is None:
        return {
            **base,
            "booked": False,
            "reason": "no_safe_gap",
            "message": (
                f"从采样 {first_undelivered_sample} 到片尾找不到 "
                f"{gap_samples // SAMPLES_PER_MS}ms 连续空档，未约停；试播照常"
            ),
        }
    if earliest > deadline_sample:
        return {
            **base,
            "booked": False,
            "reason": "past_deadline",
            "message": (
                f"最早安全停点为采样 {earliest}"
                f"（{earliest * 1000 // SAMPLE_RATE}ms），"
                f"晚于最迟暂停位置 {deadline_sample}，期限内无停点；试播照常"
            ),
        }
    return {
        **base,
        "booked": True,
        "stop_point": earliest,
        "stop_point_ms": earliest * 1000 // SAMPLE_RATE,
        "message": (
            f"已约停点采样 {earliest}"
            f"（{earliest * 1000 // SAMPLE_RATE}ms），"
            f"其后有 {gap_samples // SAMPLES_PER_MS}ms 连续空档"
        ),
    }


# ---------------------------------------------------------------------------
# 试播会话状态
# ---------------------------------------------------------------------------


@dataclass
class SegmentRecord:
    segment_id: str
    start_sample: int
    end_sample: int  # 实际交付的右端（不含）；跨过停点时等于停点
    requested_samples: int
    wav: bytes = field(repr=False)
    created_at: float = field(default_factory=time.time)

    @property
    def sample_count(self) -> int:
        return self.end_sample - self.start_sample


@dataclass
class SegmentResult:
    segment_id: str
    start_sample: int
    end_sample: int
    requested_samples: int
    wav: bytes
    stop_point: int | None
    paused: bool
    status: str
    reached_stop: bool
    truncated_for_stop: bool
    notice: str | None = None

    @property
    def sample_count(self) -> int:
        return self.end_sample - self.start_sample


def _empty_wav() -> bytes:
    return write_wav(np.zeros(0, dtype=np.int16))


class PreviewSession:
    """一场试播的可变状态；所有公共方法线程安全。"""

    def __init__(
        self,
        session_id: str,
        job_id: str,
        samples: np.ndarray,
        manifest: dict,
        *,
        encoder: Callable[[np.ndarray], bytes] | None = None,
        clock: Callable[[], float] = time.time,
    ):
        if samples.dtype != np.int16:
            samples = samples.astype(np.int16)
        self.id = session_id
        self.job_id = job_id
        self.samples = np.ascontiguousarray(samples, dtype=np.int16)
        self.manifest = manifest
        self.total_samples = int(self.samples.size)
        self.occupied = occupied_intervals_from_manifest(manifest)
        # None 表示在每次封装时动态解析本模块 write_wav，便于测试 monkeypatch
        self._encoder = encoder
        self._clock = clock

        self._lock = threading.RLock()
        # 尚未被认领/交付的连续空闲区间（认领即从中切除）
        self._free: list[list[int]] = (
            [[0, self.total_samples]] if self.total_samples else []
        )
        # 在途认领 segment_id -> [start, end)
        self._claims: dict[str, tuple[int, int]] = {}
        # 已成功交付区间（可能因并发提交而暂时带洞），已合并
        self._delivered: list[tuple[int, int]] = []
        self._segments: OrderedDict[str, SegmentRecord] = OrderedDict()

        self.stop_point: int | None = None
        self.stop_status: str | None = None  # "booked" | "reached"
        self.paused: bool = False
        self.deadline_sample: int | None = None
        self.created_at = clock()
        self.last_access = self.created_at

    # ----------------------------- 只读快照 -----------------------------

    def touch(self) -> None:
        with self._lock:
            self.last_access = self._clock()

    def first_undelivered_sample(self) -> int:
        with self._lock:
            return self._first_undelivered_locked()

    def _first_undelivered_locked(self) -> int:
        p = 0
        for start, end in self._delivered:
            if start > p:
                break  # p 处有洞，就是首个未交付采样
            if end > p:
                p = end
        return min(p, self.total_samples)

    def delivered_sample_count(self) -> int:
        with self._lock:
            return sum(e - s for s, e in self._delivered)

    def status_locked(self) -> str:
        if self.paused:
            return "paused"
        if not self._free and not self._claims:
            return "ended"
        return "playing"

    def snapshot(self) -> dict:
        with self._lock:
            first = self._first_undelivered_locked()
            free_front = self._free[0][0] if self._free else self.total_samples
            status = self.status_locked()
            return {
                "session_id": self.id,
                "job_id": self.job_id,
                "status": status,
                "sample_rate_hz": SAMPLE_RATE,
                "sample_width_bits": 16,
                "channels": 1,
                "total_samples": self.total_samples,
                "total_ms": self.total_samples * 1000 // SAMPLE_RATE,
                "first_undelivered_sample": first,
                # 顺序取段时的下一个起点；并发在途时可能已被认领推进
                "next_sample": first,
                "next_claimable_sample": free_front,
                "delivered_sample_count": sum(
                    e - s for s, e in self._delivered
                ),
                "in_flight_count": len(self._claims),
                "paused": self.paused,
                "stop_point": self.stop_point,
                "stop_status": self.stop_status,
                "deadline_sample": self.deadline_sample,
                "required_gap_samples": REQUIRED_GAP_SAMPLES,
                "required_gap_ms": REQUIRED_GAP_MS,
                "created_at": self.created_at,
                "last_access": self.last_access,
                "resume_url": f"/api/previews/{self.id}/resume",
                "stop_url": f"/api/previews/{self.id}/stop",
                "segments_url": f"/api/previews/{self.id}/segments",
            }

    # ------------------------------- 约停 -------------------------------

    def book_stop(self, deadline_sample: int) -> dict:
        """按 deadline 约一个停点；期限内无停点时返回 booked=False。"""
        with self._lock:
            self.last_access = self._clock()
            if self.stop_point is not None:
                raise StopAlreadyBooked(self.stop_point, self.paused)
            first = self._first_undelivered_locked()
            plan = plan_stop(
                self.manifest,
                first,
                int(deadline_sample),
                self.total_samples,
            )
            if plan["booked"]:
                self.stop_point = plan["stop_point"]
                self.stop_status = "booked"
                self.deadline_sample = int(deadline_sample)
            return {**self.snapshot(), "booking": plan}

    def cancel_stop(self) -> dict:
        with self._lock:
            if self.stop_point is None:
                raise KeyError("no_stop_booked")
            if self.paused:
                # 已到点：取消无意义，应 resume；不动状态
                raise PreviewPaused(self.stop_point)
            cancelled = self.stop_point
            self.stop_point = None
            self.stop_status = None
            self.deadline_sample = None
            self.last_access = self._clock()
            return {"cancelled_stop_point": cancelled, **self.snapshot()}

    def resume(self) -> dict:
        """到点暂停后恢复，从停点续取。幂等：非 paused 调用也返回当前状态。"""
        with self._lock:
            self.paused = False
            if self.stop_status == "reached":
                self.stop_point = None
                self.stop_status = None
                self.deadline_sample = None
            self.last_access = self._clock()
            return self.snapshot()

    # ------------------------------ 取段 ------------------------------

    def fetch_segment(
        self,
        requested_samples: int,
        *,
        fail_packaging: bool = False,
        package_delay_seconds: float = 0.0,
    ) -> SegmentResult:
        """认领并封装一段 WAV；封装失败不消耗采样。

        故障钩子（仅作用于本次调用，方便验证）：
        - ``package_delay_seconds``：在锁外、封装前睡眠，制造“封装期间约停”
          的竞态窗口；
        - ``fail_packaging``：令本次封装失败，验证采样归还。
        """
        if not isinstance(requested_samples, (int, np.integer)):
            raise ValueError("requested_samples 必须是整数")
        requested = int(requested_samples)
        if requested <= 0:
            raise ValueError("requested_samples 必须为正整数")

        segment_id, start, claimed_end = self._claim(requested)
        encoder = self._encoder or write_wav

        # 锁外执行慢操作/可能失败的封装
        try:
            if package_delay_seconds > 0:
                time.sleep(package_delay_seconds)
            if fail_packaging:
                raise PackagingFailed("由 fail_packaging 测试钩子注入的封装失败")
            full_wav = encoder(self.samples[start:claimed_end])
        except PackagingFailed:
            self._abort(segment_id)
            raise
        except Exception as exc:  # 真实封装异常同样不能消耗采样
            self._abort(segment_id)
            raise PackagingFailed(f"WAV 封装失败：{exc}") from exc

        # 线性化决策点：读取“此刻先约成”的停点
        with self._lock:
            if segment_id not in self._claims:
                # 内部不变量被破坏，不应发生
                raise PackagingFailed("认领记录在封装期间丢失")
            stop = self.stop_point
            if stop is None:
                deliver_end = claimed_end
                stop_before_start = False
            else:
                deliver_end = min(claimed_end, max(start, stop))
                stop_before_start = stop < start

        if stop_before_start:
            # 整段都在停点之后：不交付，归还全部采样，让调用方先 resume
            self._abort(segment_id)
            raise StopAheadOfSegment(stop, start)

        if deliver_end < claimed_end:
            # 停点落在段内：只封装停点前前缀
            try:
                prefix_wav = (
                    encoder(self.samples[start:deliver_end])
                    if deliver_end > start
                    else _empty_wav()
                )
            except Exception as exc:
                self._abort(segment_id)
                raise PackagingFailed(f"停点前缀 WAV 封装失败：{exc}") from exc
        else:
            prefix_wav = full_wav

        return self._commit(
            segment_id,
            start,
            claimed_end,
            deliver_end,
            requested,
            prefix_wav,
            stop,
        )

    def _claim(self, requested: int) -> tuple[str, int, int]:
        with self._lock:
            self.last_access = self._clock()
            if self.paused:
                raise PreviewPaused(self.stop_point)  # type: ignore[arg-type]
            if not self._free:
                raise PreviewEnded("试播已到片尾，没有可继续领取的采样")
            start, free_end = self._free[0]
            claimed_end = min(free_end, start + requested)
            # 已约停但尚未到达：新认领不得越过停点
            if self.stop_point is not None and self.stop_status == "booked":
                if self.stop_point <= start:
                    self.paused = True
                    self.stop_status = "reached"
                    raise PreviewPaused(self.stop_point)
                claimed_end = min(claimed_end, self.stop_point)
            if claimed_end <= start:
                # 防御性：空区间直接丢弃
                self._free.pop(0)
                raise PreviewEnded("没有可领取的采样")

            segment_id = uuid.uuid4().hex
            self._claims[segment_id] = (start, claimed_end)
            if claimed_end == free_end:
                self._free.pop(0)
            else:
                self._free[0][0] = claimed_end
            return segment_id, start, claimed_end

    def _abort(self, segment_id: str) -> None:
        """封装失败/冲突：归还该认领的全部采样。"""
        with self._lock:
            span = self._claims.pop(segment_id, None)
            if span is not None:
                self._release_locked(span[0], span[1])

    def _commit(
        self,
        segment_id: str,
        start: int,
        claimed_end: int,
        deliver_end: int,
        requested: int,
        wav: bytes,
        stop: int | None,
    ) -> SegmentResult:
        with self._lock:
            self._claims.pop(segment_id, None)
            truncated = deliver_end < claimed_end
            if truncated:
                # 未交付的尾部归还，恢复后可从停点续取
                self._release_locked(deliver_end, claimed_end)
            if deliver_end > start:
                self._add_delivered_locked(start, deliver_end)

            reached_stop = (
                stop is not None
                and start <= stop <= claimed_end
                and deliver_end == stop
            )
            if reached_stop:
                self.paused = True
                self.stop_status = "reached"
                if self.stop_point is None:
                    self.stop_point = stop

            record = SegmentRecord(
                segment_id=segment_id,
                start_sample=start,
                end_sample=deliver_end,
                requested_samples=requested,
                wav=wav,
                created_at=self._clock(),
            )
            self._segments[segment_id] = record
            while len(self._segments) > MAX_SEGMENT_RECORDS:
                self._segments.popitem(last=False)
            retained_bytes = sum(len(rec.wav) for rec in self._segments.values())
            while (
                retained_bytes > MAX_SEGMENT_RECORD_BYTES
                and len(self._segments) > 1
            ):
                _, old = self._segments.popitem(last=False)
                retained_bytes -= len(old.wav)

            status = self.status_locked()
            notice = None
            if reached_stop:
                notice = f"已到停点 {stop} 并暂停；resume 后从 {stop} 续取"
            # 调用方视角：它申请的 [start, start+requested) 是否会越过停点
            crosses_stop = (
                stop is not None and start < stop < start + requested
            )
            if reached_stop:
                notice = notice
            elif crosses_stop:
                notice = "本段跨过停点，已只交付停点前采样"
            return SegmentResult(
                segment_id=segment_id,
                start_sample=start,
                end_sample=deliver_end,
                requested_samples=requested,
                wav=wav,
                stop_point=self.stop_point,
                paused=self.paused,
                status=status,
                reached_stop=reached_stop,
                truncated_for_stop=crosses_stop,
                notice=notice,
            )

    # --------------------------- 区间表内部工具 ---------------------------

    def _release_locked(self, start: int, end: int) -> None:
        """把 [start,end) 放回空闲表并合并相邻/重叠区间。"""
        if end <= start:
            return
        self._free.append([start, end])
        self._free.sort()
        merged: list[list[int]] = []
        for s, e in self._free:
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        self._free = merged

    def _add_delivered_locked(self, start: int, end: int) -> None:
        self._delivered = merge_intervals(
            [*self._delivered, (start, end)]
        )

    def get_segment_wav(self, segment_id: str) -> SegmentRecord | None:
        with self._lock:
            record = self._segments.get(segment_id)
            if record is not None:
                self._segments.move_to_end(segment_id)
            return record


class PreviewStore:
    """内存试播会话存储（容量 + TTL），与 JobStore 同风格。"""

    def __init__(self, max_sessions: int = 256, ttl_seconds: int = 3600):
        self._sessions: dict[str, PreviewSession] = {}
        self._lock = threading.Lock()
        self._max = max_sessions
        self._ttl = ttl_seconds

    def create(
        self,
        job_id: str,
        samples: np.ndarray,
        manifest: dict,
        *,
        encoder: Callable[[np.ndarray], bytes] | None = None,
    ) -> PreviewSession:
        session = PreviewSession(
            session_id=uuid.uuid4().hex,
            job_id=job_id,
            samples=samples,
            manifest=manifest,
            encoder=encoder,
        )
        with self._lock:
            self._evict_expired_locked()
            if len(self._sessions) >= self._max:
                oldest_id = min(
                    self._sessions, key=lambda sid: self._sessions[sid].created_at
                )
                del self._sessions[oldest_id]
            self._sessions[session.id] = session
        return session

    def get(self, session_id: str) -> PreviewSession | None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            if time.time() - session.created_at > self._ttl:
                del self._sessions[session_id]
                return None
            session.touch()
            return session

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def _evict_expired_locked(self) -> None:
        now = time.time()
        expired = [
            sid
            for sid, session in self._sessions.items()
            if now - session.created_at > self._ttl
        ]
        for sid in expired:
            del self._sessions[sid]


def encode_wav_base64(wav: bytes) -> str:
    return base64.b64encode(wav).decode("ascii")
