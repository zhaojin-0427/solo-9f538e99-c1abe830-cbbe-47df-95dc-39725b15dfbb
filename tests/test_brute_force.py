"""用暴力枚举验证 DP 求解器的最优性（小规模穷举所有长/短版本组合）。"""

import itertools
import random

import pytest

from app.solver import (
    Clip,
    NoFeasibleScheduleError,
    ms_to_samples,
    solve,
    _earliest_start,
    _merge_intervals,
)


def _brute_force_long_count(clips, dialogue_ms):
    """枚举 2^n 版本组合，返回可行方案中的最大长版数；全部不可行返回 None。"""
    blocked = _merge_intervals(
        [(ms_to_samples(s), ms_to_samples(e)) for s, e in dialogue_ms]
    )
    best = None
    for choices in itertools.product(("long", "short"), repeat=len(clips)):
        long_count = choices.count("long")
        if best is not None and long_count <= best:
            continue
        prev_end = 0
        feasible = True
        for clip, version in zip(clips, choices):
            length = clip.long_samples if version == "long" else clip.short_samples
            start = _earliest_start(
                prev_end, length, clip.window_start, clip.window_end, blocked
            )
            if start is None:
                feasible = False
                break
            prev_end = start + length
        if feasible:
            best = long_count
    return best


def _random_clips(rng, n):
    clips = []
    for i in range(n):
        ws = rng.randint(0, 3000)
        we = ws + rng.randint(200, 4000)
        long_ms = rng.randint(300, 1500)
        short_ms = rng.randint(100, long_ms - 1)
        clips.append(
            Clip(
                id=f"n{i}",
                window_start=ms_to_samples(ws),
                window_end=ms_to_samples(we),
                long_samples=ms_to_samples(long_ms),
                short_samples=ms_to_samples(short_ms),
            )
        )
    return clips


def _random_dialogue(rng):
    count = rng.randint(0, 4)
    out = []
    for _ in range(count):
        s = rng.randint(0, 5000)
        e = s + rng.randint(200, 1500)
        out.append((s, e))
    return out


@pytest.mark.parametrize("seed", range(60))
def test_dp_matches_brute_force(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 6)
    clips = _random_clips(rng, n)
    dialogue = _random_dialogue(rng)
    expected = _brute_force_long_count(clips, dialogue)

    if expected is None:
        with pytest.raises(NoFeasibleScheduleError):
            solve(clips, dialogue)
    else:
        scheduled = solve(clips, dialogue)
        assert sum(s.version == "long" for s in scheduled) == expected
        # 额外验证 DP 输出的每条都满足窗口/对白/顺序约束
        blocked = _merge_intervals(
            [(ms_to_samples(s), ms_to_samples(e)) for s, e in dialogue]
        )
        prev_end = 0
        for item, clip in zip(scheduled, clips):
            assert item.start_sample >= clip.window_start
            assert item.end_sample <= clip.window_end
            assert item.start_sample >= prev_end
            for bs, be in blocked:
                assert item.end_sample <= bs or item.start_sample >= be
            prev_end = item.end_sample


def test_max_32_narrations_performance():
    """32 条口述上限场景仍快速求解，且结果合法。"""
    # 可解构造：统一大窗口、短录音、少量对白间隙
    clips = [
        Clip(
            id=f"n{i}",
            window_start=0,
            window_end=ms_to_samples(60000),
            long_samples=ms_to_samples(500),
            short_samples=ms_to_samples(200),
        )
        for i in range(32)
    ]
    dialogue = [(5000, 6000), (20000, 21000)]
    scheduled = solve(clips, dialogue)
    assert len(scheduled) == 32
    assert all(s.version in ("long", "short") for s in scheduled)
    # 32*500ms = 16000ms 放得下，应全部长版
    assert all(s.version == "long" for s in scheduled)
    blocked = _merge_intervals(
        [(ms_to_samples(s), ms_to_samples(e)) for s, e in dialogue]
    )
    prev_end = 0
    for item, clip in zip(scheduled, clips):
        assert item.start_sample >= prev_end
        for bs, be in blocked:
            assert item.end_sample <= bs or item.start_sample >= be
        prev_end = item.end_sample
