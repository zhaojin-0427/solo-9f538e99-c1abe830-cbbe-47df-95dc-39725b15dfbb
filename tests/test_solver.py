"""求解器单元测试：长版让位、对白保护、无解与最优性。"""

import pytest

from app.solver import Clip, NoFeasibleScheduleError, ms_to_samples, solve


def C(cid, ws, we, long_ms, short_ms) -> Clip:
    return Clip(
        id=cid,
        window_start=ms_to_samples(ws),
        window_end=ms_to_samples(we),
        long_samples=ms_to_samples(long_ms),
        short_samples=ms_to_samples(short_ms),
    )


def _check_valid(scheduled, clips, dialogue_ms):
    """通用合法性校验：窗口内、不压对白、顺序不重叠。"""
    blocked = [(ms_to_samples(s), ms_to_samples(e)) for s, e in dialogue_ms]
    prev_end = 0
    for item, clip in zip(scheduled, clips):
        assert item.end_sample - item.start_sample in (
            clip.long_samples,
            clip.short_samples,
        )
        # 在自己的窗口内
        assert item.start_sample >= clip.window_start
        assert item.end_sample <= clip.window_end
        # 依次播放，不与前面的口述重叠（端点可相接）
        assert item.start_sample >= prev_end
        prev_end = item.end_sample
        # 不与任何对白区间重叠
        for bs, be in blocked:
            assert item.end_sample <= bs or item.start_sample >= be


def test_long_version_yields_when_space_tight():
    """长版让位：三条口述共用同一 3000ms 窗口，长 1200/短 700。

    全选长版需要 3600ms 放不下；2 长 1 短 = 3100ms 也放不下；
    1 长 2 短 = 2600ms 可以。最优长版数 = 1。
    """
    clips = [C(f"n{i}", 0, 3000, 1200, 700) for i in range(1, 4)]
    scheduled = solve(clips, [])
    long_count = sum(s.version == "long" for s in scheduled)
    assert long_count == 1
    _check_valid(scheduled, clips, [])
    # 顺序与 id 保持
    assert [s.id for s in scheduled] == ["n1", "n2", "n3"]


def test_all_long_when_room_allows():
    """空间充足时全部保留长版，并贴着窗口起点尽早排列。"""
    clips = [C(f"n{i}", 0, 10000, 1000, 500) for i in range(3)]
    scheduled = solve(clips, [])
    assert all(s.version == "long" for s in scheduled)
    assert scheduled[0].start_sample == 0
    assert scheduled[1].start_sample == ms_to_samples(1000)
    assert scheduled[2].start_sample == ms_to_samples(2000)
    _check_valid(scheduled, clips, [])


def test_dialogue_protection():
    """口述必须整体避开对白，被对白拆成两段时落到对白之后。"""
    # 窗口 0..10000ms，短版 800ms；对白 [1000, 2000)
    # 500ms 的长版放不进对白前的 1000ms？500 < 1000 可以放进 [0,500)
    clips = [C("a", 0, 10000, 500, 800)]
    dialogue = [(1000, 2000)]
    scheduled = solve(clips, dialogue)
    assert scheduled[0].version == "long"
    assert scheduled[0].start_sample == 0
    assert scheduled[0].end_sample == ms_to_samples(500)
    _check_valid(scheduled, clips, dialogue)

    # 长版 1500ms 放不进对白前空隙（只有 1000ms），应落到对白之后 2000ms
    clips2 = [C("b", 0, 10000, 1500, 500)]
    scheduled2 = solve(clips2, dialogue)
    assert scheduled2[0].version == "long"
    assert scheduled2[0].start_sample == ms_to_samples(2000)
    assert scheduled2[0].end_sample == ms_to_samples(3500)
    _check_valid(scheduled2, clips2, dialogue)


def test_dialogue_fragments_window_short_version_used():
    """窗口被对白切碎，只有短版能塞进剩余空隙。"""
    # 窗口 [0,4000)，对白 [500,3000)：前隙 500ms、后隙 1000ms
    # 长版 1100ms 两段都放不下，短版 400ms 可放前隙
    clips = [C("x", 0, 4000, 1100, 400)]
    scheduled = solve(clips, [(500, 3000)])
    assert scheduled[0].version == "short"
    assert scheduled[0].start_sample == 0
    assert scheduled[0].end_sample == ms_to_samples(400)
    _check_valid(scheduled, clips, [(500, 3000)])


def test_no_solution_when_short_cannot_fit():
    """连短版都排不下时抛无解，并指明是第几条。"""
    clips = [
        C("ok", 0, 5000, 1000, 500),
        C("bad", 0, 1000, 1000, 1500),  # 短版 1500ms > 窗口 1000ms
    ]
    with pytest.raises(NoFeasibleScheduleError) as exc:
        solve(clips, [])
    assert exc.value.narration_index == 2
    assert exc.value.narration_id == "bad"


def test_no_solution_dialogue_blocks_everything():
    """对白占满窗口，两个版本都无处可放。"""
    clips = [C("z", 0, 2000, 500, 300)]
    with pytest.raises(NoFeasibleScheduleError):
        solve(clips, [(0, 2000)])


def test_dp_beats_greedy():
    """贪心（能放长就放长）失败而 DP 找到更多长版的场景。

    n1: 长1000/短400，窗口 0..1200
    n2: 长1000/短100，窗口 0..1200
    n3: 长1000/短100，窗口 0..1200
    贪心：n1 长(占 0..1000) -> n2 长放不下窗口 -> 短(1000..1100)
          -> n3 只剩 1100..1200=100ms，长放不下 -> 短。只得 1 个长版。
    DP：n1 短(0..400) -> n2 长(400..1400) 超窗口不行；
        n1 短 400 + n2 长 1000 = 1400 > 1200 也不行。
    重新构造：窗口 0..2000
        贪心：n1 长(0..1000) -> n2 长(1000..2000) -> n3 无空间放长 -> 短放不下(0)
    """
    clips = [
        C("n1", 0, 2000, 1000, 400),
        C("n2", 0, 2000, 1000, 100),
        C("n3", 0, 2000, 1000, 100),
    ]
    # 2 长 = 2000ms 已占满，n3 短版 100ms 放不下 => 最多 1 长 + 2 短 = 1200ms
    scheduled = solve(clips, [])
    assert sum(s.version == "long" for s in scheduled) == 1
    _check_valid(scheduled, clips, [])

    # 扩大窗口到 2200：2 长 + 1 短(100) = 2100 可行 => 最优 2 长
    clips2 = [
        C("n1", 0, 2200, 1000, 400),
        C("n2", 0, 2200, 1000, 100),
        C("n3", 0, 2200, 1000, 100),
    ]
    scheduled2 = solve(clips2, [])
    assert sum(s.version == "long" for s in scheduled2) == 2
    _check_valid(scheduled2, clips2, [])


def test_respects_window_start_and_order():
    """窗口起点晚于 0 时不能提前播放；多条依次不重叠。"""
    clips = [
        C("a", 5000, 8000, 1000, 500),
        C("b", 0, 9000, 1000, 500),
    ]
    scheduled = solve(clips, [])
    assert all(s.version == "long" for s in scheduled)
    # 第一条必须等窗口起点 5000ms
    assert scheduled[0].start_sample == ms_to_samples(5000)
    assert scheduled[1].start_sample == ms_to_samples(6000)
    _check_valid(scheduled, clips, [])


def test_touching_intervals_are_allowed():
    """半开区间：口述与对白端点相接不算重叠。"""
    clips = [C("a", 0, 2000, 1000, 500)]
    scheduled = solve(clips, [(1000, 1500)])
    assert scheduled[0].version == "long"
    assert scheduled[0].end_sample == ms_to_samples(1000)
    _check_valid(scheduled, clips, [(1000, 1500)])


def test_merged_dialogue_intervals():
    """重叠/相接的对白区间按合并后处理。"""
    clips = [C("a", 0, 5000, 2000, 500)]
    dialogue = [(1000, 1500), (1500, 3000), (2900, 4000)]  # 合并为 [1000,4000)
    scheduled = solve(clips, dialogue)
    # 前面只有 1000ms，长版 2000 放不下 => 短版放 [0,500)
    assert scheduled[0].version == "short"
    assert scheduled[0].start_sample == 0
    _check_valid(scheduled, clips, dialogue)
