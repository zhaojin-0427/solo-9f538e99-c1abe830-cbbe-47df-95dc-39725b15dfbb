"""内存任务存储（带容量上限与简单 TTL 清理）。"""

import threading
import time
from dataclasses import dataclass

MAX_JOBS = 64
JOB_TTL_SECONDS = 3600


@dataclass
class Job:
    job_id: str
    created_at: float
    mix_wav: bytes
    manifest: dict


class JobStore:
    def __init__(self, max_jobs: int = MAX_JOBS, ttl_seconds: int = JOB_TTL_SECONDS):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._max_jobs = max_jobs
        self._ttl = ttl_seconds

    def put(self, job: Job) -> None:
        with self._lock:
            self._evict_expired_locked()
            if job.job_id not in self._jobs and len(self._jobs) >= self._max_jobs:
                oldest = min(self._jobs, key=lambda jid: self._jobs[jid].created_at)
                del self._jobs[oldest]
            self._jobs[job.job_id] = job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None and time.time() - job.created_at > self._ttl:
                del self._jobs[job_id]
                return None
            return job

    def delete(self, job_id: str) -> bool:
        with self._lock:
            return self._jobs.pop(job_id, None) is not None

    def _evict_expired_locked(self) -> None:
        now = time.time()
        expired = [
            jid for jid, job in self._jobs.items() if now - job.created_at > self._ttl
        ]
        for jid in expired:
            del self._jobs[jid]
