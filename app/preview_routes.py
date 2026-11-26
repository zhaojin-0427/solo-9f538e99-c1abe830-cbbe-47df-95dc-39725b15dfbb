"""试播相关 HTTP 路由（在 /docs 中分组为“试播 Preview”）。

主要接口：

- ``POST /api/jobs/{job_id}/previews`` 用混音任务号开一场试播
- ``POST /api/previews``                       用 JSON body 中的 job_id 开场
- ``GET  /api/previews/{sid}``                 查询试播状态
- ``POST /api/previews/{sid}/segments``        按采样数取 WAV 段（JSON+base64）
- ``POST /api/previews/{sid}/segments?format=wav``  直接返回 audio/wav
- ``GET  /api/previews/{sid}/segments/{seg_id}/audio.wav`` 回取已封装段
- ``POST /api/previews/{sid}/stop``            填最迟暂停采样位置并约停
- ``DELETE /api/previews/{sid}/stop``          取消尚未到达的停点
- ``POST /api/previews/{sid}/resume``          到点暂停后从停点续取
- ``DELETE /api/previews/{sid}``               关闭试播
"""

from fastapi import APIRouter, Body, Header, HTTPException, Query, Response

from .audio import AudioFormatError, read_wav
from .preview import (
    PackagingFailed,
    PreviewEnded,
    PreviewPaused,
    StopAheadOfSegment,
    StopAlreadyBooked,
    encode_wav_base64,
)
from .preview_schemas import SegmentRequestBody, StopRequestBody
from .state import job_store, preview_store

router = APIRouter(tags=["试播 Preview"])

_SESSION_PREFIXES = (
    "/api/previews/{session_id}",
    "/api/preview-sessions/{session_id}",
    "/api/preview/{session_id}",
)


def _get_session(session_id: str):
    session = preview_store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="试播会话不存在或已过期")
    return session


def _get_job(job_id: str):
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="混音任务不存在或已过期")
    return job


def _create_session_for_job(job_id: str) -> dict:
    job = _get_job(job_id)
    try:
        samples = read_wav(job.mix_wav, label="任务混音 WAV")
    except AudioFormatError as exc:  # 理论上不会发生（混音由本服务写出）
        raise HTTPException(status_code=500, detail=f"混音数据无法读取：{exc}") from exc
    session = preview_store.create(job_id=job.job_id, samples=samples, manifest=job.manifest)
    return session.snapshot()


# ---------------------------------------------------------------------------
# 开场
# ---------------------------------------------------------------------------


@router.post(
    "/api/jobs/{job_id}/previews",
    status_code=201,
    summary="用混音任务号开一场试播",
)
def create_preview_for_job(job_id: str) -> dict:
    return _create_session_for_job(job_id)


@router.post(
    "/api/jobs/{job_id}/preview",
    status_code=201,
    include_in_schema=False,
    summary="开试播（兼容单数路径）",
)
def create_preview_for_job_singular(job_id: str) -> dict:
    return _create_session_for_job(job_id)


@router.post("/api/previews", status_code=201, summary="用 body 中的 job_id 开试播")
def create_preview(
    body: dict | None = Body(default=None),
    job_id: str | None = Query(default=None, description="也可用 query 传混音任务号"),
) -> dict:
    jid = job_id
    if jid is None and body:
        jid = body.get("job_id") or body.get("mix_job_id") or body.get("id")
    if not isinstance(jid, str) or not jid.strip():
        raise HTTPException(
            status_code=400,
            detail="必须提供非空 job_id（JSON body 或 ?job_id= 查询参数）",
        )
    return _create_session_for_job(jid.strip())


# ---------------------------------------------------------------------------
# 状态 / 关闭
# ---------------------------------------------------------------------------


@router.get("/api/previews/{session_id}", summary="查询试播状态（首个未交付采样、停点等）")
def get_preview(session_id: str) -> dict:
    return _get_session(session_id).snapshot()


@router.get("/api/preview-sessions/{session_id}", include_in_schema=False)
def get_preview_alias1(session_id: str) -> dict:
    return _get_session(session_id).snapshot()


@router.get("/api/preview/{session_id}", include_in_schema=False)
def get_preview_alias2(session_id: str) -> dict:
    return _get_session(session_id).snapshot()


@router.delete("/api/previews/{session_id}", summary="关闭并删除试播会话")
def delete_preview(session_id: str) -> dict:
    if not preview_store.delete(session_id):
        raise HTTPException(status_code=404, detail="试播会话不存在或已过期")
    return {"session_id": session_id, "deleted": True}


# ---------------------------------------------------------------------------
# 取段
# ---------------------------------------------------------------------------


def _segment_headers(session_id: str, result) -> dict[str, str]:
    return {
        "X-Session-Id": session_id,
        "X-Segment-Id": result.segment_id,
        "X-Start-Sample": str(result.start_sample),
        "X-End-Sample": str(result.end_sample),
        "X-Sample-Count": str(result.sample_count),
        "X-Requested-Samples": str(result.requested_samples),
        "X-Stop-Point": "" if result.stop_point is None else str(result.stop_point),
        "X-Paused": "true" if result.paused else "false",
        "X-Status": result.status,
        "Cache-Control": "no-store",
    }


def _segment_json(session, result) -> dict:
    sid = session.id
    return {
        "session_id": sid,
        "job_id": session.job_id,
        "segment_id": result.segment_id,
        "start_sample": result.start_sample,
        "end_sample": result.end_sample,  # 半开区间右端；跨过停点时 == stop_point
        "start": result.start_sample,  # 简写别名
        "end": result.end_sample,
        "start_ms": result.start_sample * 1000 // 48000,
        "end_ms": result.end_sample * 1000 // 48000,
        "samples": result.sample_count,
        "sample_count": result.sample_count,
        "requested_samples": result.requested_samples,
        "sample_rate_hz": 48000,
        "channels": 1,
        "sample_width_bits": 16,
        "status": result.status,
        "paused": result.paused,
        "reached_stop": result.reached_stop,
        "truncated_for_stop": result.truncated_for_stop,
        "stop_point": result.stop_point,
        "notice": result.notice,
        "wav_base64": encode_wav_base64(result.wav),
        "wav_encoding": "base64",
        "wav_url": f"/api/previews/{sid}/segments/{result.segment_id}/audio.wav",
        "resume_url": f"/api/previews/{sid}/resume" if result.paused else None,
        "state_url": f"/api/previews/{sid}",
    }


def _do_fetch(session_id: str, body: SegmentRequestBody | None, query_samples: int | None,
              header_fail: bool, header_delay_ms: int | None):
    session = _get_session(session_id)
    if body is not None and body.samples is not None:
        requested = body.samples
        fail = body.fail_packaging or header_fail
        delay_ms = body.package_delay_ms
    elif query_samples is not None:
        requested = query_samples
        fail = header_fail
        delay_ms = 0
    else:
        raise HTTPException(
            status_code=400,
            detail="必须在 JSON body 中给出 samples（或用 ?samples= 指定所需采样数）",
        )
    if header_delay_ms:
        delay_ms = max(delay_ms, min(int(header_delay_ms), 10_000))

    try:
        result = session.fetch_segment(
            requested,
            fail_packaging=bool(fail),
            package_delay_seconds=max(0, delay_ms) / 1000.0,
        )
    except PreviewPaused as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "error": exc.code,
                "message": str(exc),
                "stop_point": exc.stop_point,
                "resume_url": f"/api/previews/{session_id}/resume",
                "session": session.snapshot(),
            },
        ) from exc
    except PreviewEnded as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "error": exc.code,
                "message": str(exc),
                "session": session.snapshot(),
            },
        ) from exc
    except StopAheadOfSegment as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "error": exc.code,
                "message": str(exc),
                "stop_point": exc.stop_point,
                "segment_start_sample": exc.segment_start,
                "resume_url": f"/api/previews/{session_id}/resume",
                "session": session.snapshot(),
            },
        ) from exc
    except PackagingFailed as exc:
        # 关键：封装失败不消耗采样，snapshot 中 first_undelivered_sample 不变
        raise HTTPException(
            status_code=500,
            detail={
                "error": exc.code,
                "message": str(exc),
                "samples_consumed": False,
                "session": session.snapshot(),
            },
        ) from exc
    return session, result


@router.post(
    "/api/previews/{session_id}/segments",
    summary="按所需采样数领取可播放混音 WAV 段（标明起止采样）",
)
def post_segment(
    session_id: str,
    format: str | None = Query(default=None, pattern="^(wav|json)$"),
    samples: int | None = Query(default=None, gt=0),
    body: SegmentRequestBody | None = Body(default=None),
    x_fail: bool | None = Header(default=None, alias="X-Inject-Packaging-Failure"),
    x_delay_ms: int | None = Header(default=None, alias="X-Inject-Packaging-Delay-Ms"),
):
    session, result = _do_fetch(
        session_id, body, samples, bool(x_fail), x_delay_ms
    )
    if format == "wav":
        return Response(
            content=result.wav,
            media_type="audio/wav",
            headers=_segment_headers(session_id, result),
        )
    return _segment_json(session, result)


@router.post("/api/preview-sessions/{session_id}/segments", include_in_schema=False)
def post_segment_alias1(
    session_id: str,
    format: str | None = Query(default=None, pattern="^(wav|json)$"),
    samples: int | None = Query(default=None, gt=0),
    body: SegmentRequestBody | None = Body(default=None),
    x_fail: bool | None = Header(default=None, alias="X-Inject-Packaging-Failure"),
    x_delay_ms: int | None = Header(default=None, alias="X-Inject-Packaging-Delay-Ms"),
):
    return post_segment(session_id, format, samples, body, x_fail, x_delay_ms)


@router.post("/api/preview/{session_id}/segments", include_in_schema=False)
def post_segment_alias2(
    session_id: str,
    format: str | None = Query(default=None, pattern="^(wav|json)$"),
    samples: int | None = Query(default=None, gt=0),
    body: SegmentRequestBody | None = Body(default=None),
    x_fail: bool | None = Header(default=None, alias="X-Inject-Packaging-Failure"),
    x_delay_ms: int | None = Header(default=None, alias="X-Inject-Packaging-Delay-Ms"),
):
    return post_segment(session_id, format, samples, body, x_fail, x_delay_ms)


@router.get(
    "/api/previews/{session_id}/segments/{segment_id}/audio.wav",
    summary="按段号回取封装好的 audio/wav",
)
def get_segment_audio(session_id: str, segment_id: str):
    session = _get_session(session_id)
    record = session.get_segment_wav(segment_id)
    if record is None:
        raise HTTPException(status_code=404, detail="该 WAV 段不存在或已随会话淘汰")
    return Response(
        content=record.wav,
        media_type="audio/wav",
        headers={
            "X-Session-Id": session_id,
            "X-Segment-Id": segment_id,
            "X-Start-Sample": str(record.start_sample),
            "X-End-Sample": str(record.end_sample),
            "X-Sample-Count": str(record.sample_count),
            "Cache-Control": "no-store",
        },
    )


# ---------------------------------------------------------------------------
# 约停 / 取消 / 恢复
# ---------------------------------------------------------------------------


def _deadline_from(body: StopRequestBody | None, q_sample: int | None, q_ms: int | None) -> int:
    if body is not None and body.deadline_sample is not None:
        return int(body.deadline_sample)
    if q_sample is not None:
        return q_sample
    if q_ms is not None:
        return q_ms * 48
    raise HTTPException(
        status_code=400,
        detail="必须提供主持人的最迟暂停位置 deadline_sample（采样数）或 deadline_ms",
    )


@router.post(
    "/api/previews/{session_id}/stop",
    summary="填入最迟暂停采样位置，约一个最早安全停点（一次一个）",
)
def post_stop(
    session_id: str,
    deadline_sample: int | None = Query(default=None, ge=0),
    deadline_ms: int | None = Query(default=None, ge=0),
    body: StopRequestBody | None = Body(default=None),
):
    session = _get_session(session_id)
    deadline = _deadline_from(body, deadline_sample, deadline_ms)
    try:
        result = session.book_stop(deadline)
    except StopAlreadyBooked as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "error": exc.code,
                "message": str(exc),
                "active_stop_point": exc.stop_point,
                "paused": exc.paused,
                "cancel_url": f"/api/previews/{session_id}/stop",
                "resume_url": f"/api/previews/{session_id}/resume",
            },
        ) from exc
    # booked=False 是正常业务结论（提示主持人，试播照常），用 200
    return result


@router.post("/api/preview-sessions/{session_id}/stop", include_in_schema=False)
def post_stop_alias1(
    session_id: str,
    deadline_sample: int | None = Query(default=None, ge=0),
    deadline_ms: int | None = Query(default=None, ge=0),
    body: StopRequestBody | None = Body(default=None),
):
    return post_stop(session_id, deadline_sample, deadline_ms, body)


@router.post("/api/preview/{session_id}/stop", include_in_schema=False)
def post_stop_alias2(
    session_id: str,
    deadline_sample: int | None = Query(default=None, ge=0),
    deadline_ms: int | None = Query(default=None, ge=0),
    body: StopRequestBody | None = Body(default=None),
):
    return post_stop(session_id, deadline_sample, deadline_ms, body)


@router.delete(
    "/api/previews/{session_id}/stop",
    summary="取消尚未到达的停点（已到点请 resume）",
)
def delete_stop(session_id: str):
    session = _get_session(session_id)
    try:
        return session.cancel_stop()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="当前没有已预约的停点") from exc
    except PreviewPaused as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "error": exc.code,
                "message": "停点已经到达并暂停，不能取消；请调用 resume 从停点续取",
                "stop_point": exc.stop_point,
                "resume_url": f"/api/previews/{session_id}/resume",
            },
        ) from exc


@router.post(
    "/api/previews/{session_id}/resume",
    summary="从停点恢复续取（幂等）",
)
def post_resume(session_id: str, body: dict | None = Body(default=None)) -> dict:
    session = _get_session(session_id)
    snapshot = session.resume()
    return {"resumed": True, **snapshot}


# 同一组取消/恢复操作的路径前缀兼容（/api/preview-sessions、/api/preview）
for _alias_path, _endpoint, _methods in (
    ("/api/preview-sessions/{session_id}/stop", delete_stop, ["DELETE"]),
    ("/api/preview/{session_id}/stop", delete_stop, ["DELETE"]),
    ("/api/preview-sessions/{session_id}/resume", post_resume, ["POST"]),
    ("/api/preview/{session_id}/resume", post_resume, ["POST"]),
):
    router.add_api_route(
        _alias_path,
        _endpoint,
        methods=_methods,
        include_in_schema=False,
    )
