"""排程求解器。

问题：n 条口述按固定顺序依次播放（第 i 条必须在第 i-1 条之后），每条必须选
长版或短版之一，版本录音长度固定；每条有可播窗口 [w_start, w_end)，且不能与
对白区间重叠。目标：在全部 n 条都能放下的前提下，最大化长版数量。

所有运算以音频采样点为单位（输入毫秒，48 kHz 下 1 ms = 48 个采样，整数无损
换算）。区间均为半开区间 [start, end)，相邻片段端点相等视为不重叠。

算法：动态规划。
    dp[k] = 处理完前 i 条、且恰有 k 条长版时，第 i 条可能的最早结束采样。
对第 i 条的每个可行版本 v（长/短），尝试在不早于“上一条结束点”的前提下放入
窗口并避开对白；若存在合法起点 s，则新状态 k' 的结束点为 s+len_v，保留最小值。
最早结束点对未来片段最有利，因此只保留它不丢最优解。i 轮结束后若所有状态都
不可达，说明第 i 条在任何版本组合下都放不下，直接判定无解并报告该条序号。
复杂度 O(n^2)，n <= 32。
"""

from dataclasses import dataclass

from . import SAMPLES_PER_MS

INF = -1  # 不可达状态的标记


class NoFeasibleScheduleError(Exception):
    """全部口述无法排入（无解）。"""

    def __init__(self, narration_index: int, narration_id: str, reason: str):
        # narration_index 为 1 基序号
        self.narration_index = narration_index
        self.narration_id = narration_id
        self.reason = reason
        super().__init__(
            f"第 {narration_index} 条口述（id={narration_id!r}）排不下：{reason}"
        )


@dataclass(frozen=True)
class Clip:
    """一条口述的排程输入（采样点单位）。"""

    id: str
    window_start: int
    window_end: int
    long_samples: int
    short_samples: int


@dataclass(frozen=True)
class ScheduledClip:
    """一条口述的排程结果（采样点单位）。"""

    id: str
    index: int  # 1 基
    version: str  # "long" | "short"
    start_sample: int
    end_sample: int

    @property
    def duration_samples(self) -> int:
        return self.end_sample - self.start_sample


def ms_to_samples(ms: int) -> int:
    """毫秒转采样点（48 kHz 整除无损）。"""
    return ms * SAMPLES_PER_MS


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """合并重叠/相接的对白区间，返回按起点升序的半开区间列表。"""
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[list[int]] = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:  # 半开区间：端点相接也可合并
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def _earliest_start(
    not_before: int,
    length: int,
    window_start: int,
    window_end: int,
    blocked: list[tuple[int, int]],
) -> int | None:
    """求最早合法起点。

    要求 s >= not_before、s >= window_start、s + length <= window_end，
    且 [s, s+length) 与任一 blocked 区间不相交（端点相等允许）。
    找不到返回 None。
    """
    candidate = max(not_before, window_start)
    if candidate + length > window_end:
        return None
    # 对话区间已按起点排序；只有起点在候选点之后的区间可能碍事
    for b_start, b_end in blocked:
        if b_end <= candidate:
            continue  # 整个区间在候选点之前，不影响
        if b_start >= candidate + length:
            break  # 区间在候选片段之后，后面的更晚，无需再看
        # 与 [candidate, candidate+length) 相交，整体移到该区间之后
        candidate = b_end
        if candidate + length > window_end:
            return None
    return candidate


def solve(
    clips: list[Clip],
    dialogue_ms: list[tuple[int, int]],
) -> list[ScheduledClip]:
    """求使长版数量最多的排法；无解抛 NoFeasibleScheduleError。"""
    n = len(clips)
    blocked = _merge_intervals(
        [(ms_to_samples(s), ms_to_samples(e)) for s, e in dialogue_ms]
    )

    # dp[k]：处理到当前条数时，恰用 k 个长版的最早结束点；INF 表示不可达。
    dp: list[int] = [0]  # 0 条口述时结束点为 0
    # parents[i][k] = (上一状态的长版数 prev_k, 本轮选择的版本)
    parents: list[dict[int, tuple[int, str]]] = []

    for i, clip in enumerate(clips, start=1):
        new_dp = [INF] * (i + 1)
        layer: dict[int, tuple[int, str]] = {}
        for prev_k, prev_end in enumerate(dp):
            if prev_end == INF:
                continue
            for version, length in (
                ("long", clip.long_samples),
                ("short", clip.short_samples),
            ):
                start = _earliest_start(
                    prev_end,
                    length,
                    clip.window_start,
                    clip.window_end,
                    blocked,
                )
                if start is None:
                    continue
                k = prev_k + (1 if version == "long" else 0)
                end = start + length
                if new_dp[k] == INF or end < new_dp[k]:
                    new_dp[k] = end
                    layer[k] = (prev_k, version)
        if all(v == INF for v in new_dp):
            # 给出可操作的无解原因
            reason = _failure_reason(clip, blocked)
            raise NoFeasibleScheduleError(i, clip.id, reason)
        dp = new_dp
        parents.append(layer)

    # 取可达的最大长版数
    best_k = max(k for k, end in enumerate(dp) if end != INF)

    # 回溯版本选择，再正向重放得到每条的精确起止采样点
    versions: list[str] = []
    k = best_k
    for i in range(n, 0, -1):
        prev_k, version = parents[i - 1][k]
        versions.append(version)
        k = prev_k
    versions.reverse()

    scheduled: list[ScheduledClip] = []
    prev_end = 0
    for i, (clip, version) in enumerate(zip(clips, versions), start=1):
        length = clip.long_samples if version == "long" else clip.short_samples
        start = _earliest_start(
            prev_end, length, clip.window_start, clip.window_end, blocked
        )
        # 回溯路径来自可行 DP 状态，起点必然存在
        assert start is not None, "内部错误：回溯得到不可行排法"
        prev_end = start + length
        scheduled.append(
            ScheduledClip(
                id=clip.id,
                index=i,
                version=version,
                start_sample=start,
                end_sample=prev_end,
            )
        )
    return scheduled


def _failure_reason(clip: Clip, blocked: list[tuple[int, int]]) -> str:
    """无解时生成诊断信息。"""
    long_fit = _earliest_start(
        0, clip.long_samples, clip.window_start, clip.window_end, blocked
    )
    short_fit = _earliest_start(
        0, clip.short_samples, clip.window_start, clip.window_end, blocked
    )
    if long_fit is None and short_fit is None:
        window_len = clip.window_end - clip.window_start
        if clip.short_samples > window_len:
            return (
                f"窗口仅 {window_len} 采样，短版也有 {clip.short_samples} 采样，"
                "任何版本都无法完整放入窗口"
            )
        return "窗口内剩余空间被对白完全占满，短版也无法避开对白完整播放"
    return "受前面已排口述与对白共同限制，两个版本都无法在本窗口内放下"
