"""试播接口的请求模型。

字段名做了常见命名的兼容（AliasChoices），方便不同调用方/脚本接入；
权威字段名与 README 保持一致：samples / deadline_sample。
"""

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from . import SAMPLES_PER_MS


class CreatePreviewBody(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    job_id: str = Field(
        ...,
        min_length=1,
        validation_alias=AliasChoices("job_id", "mix_job_id", "id"),
        description="POST /api/mix 返回的混音任务号",
    )


class SegmentRequestBody(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    samples: int = Field(
        ...,
        gt=0,
        validation_alias=AliasChoices(
            "samples",
            "sample_count",
            "num_samples",
            "n",
            "count",
            "length_samples",
            "required_samples",
        ),
        description="希望领取的采样数（实际段可能因片尾或停点更短）",
    )
    fail_packaging: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "fail_packaging", "fail_wav", "inject_failure", "_fail"
        ),
        description="测试钩子：为 true 时本次 WAV 封装失败且不消耗采样",
    )
    package_delay_ms: int = Field(
        default=0,
        ge=0,
        le=10_000,
        validation_alias=AliasChoices(
            "package_delay_ms", "delay_ms", "package_delay"
        ),
        description="测试钩子：封装前延迟毫秒数（上限 10000），用于复现封装期间约停",
    )


class StopRequestBody(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    deadline_sample: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices(
            "deadline_sample",
            "deadline_samples",
            "deadline",
            "latest_pause_sample",
            "latest_pause_samples",
            "latest_stop_sample",
            "max_stop_sample",
            "pause_deadline_sample",
        ),
        description="主持人可接受的最迟暂停采样位置（含）",
    )
    deadline_ms: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices(
            "deadline_ms", "latest_pause_ms", "deadline_time_ms"
        ),
        description="最迟暂停位置的毫秒形式；未给 deadline_sample 时使用",
    )

    @model_validator(mode="after")
    def _resolve_sample_deadline(self) -> "StopRequestBody":
        if self.deadline_sample is None:
            if self.deadline_ms is None:
                raise ValueError("必须提供 deadline_sample（或 deadline_ms）")
            self.deadline_sample = int(self.deadline_ms) * SAMPLES_PER_MS
        return self


class ResumeBody(BaseModel):
    model_config = ConfigDict(extra="ignore")
    # 允许空 JSON 对象甚至无 body；目前无参数
