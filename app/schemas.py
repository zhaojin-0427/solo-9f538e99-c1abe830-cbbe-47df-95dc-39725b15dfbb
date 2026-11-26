"""请求清单的 Pydantic 模型。时段单位均为毫秒，半开区间 [start, end)。"""

from pydantic import BaseModel, Field, field_validator, model_validator

from . import MAX_NARRATIONS


class Interval(BaseModel):
    """对白时段，毫秒，含起点不含终点。"""

    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_order(self) -> "Interval":
        if self.end_ms <= self.start_ms:
            raise ValueError("end_ms 必须大于 start_ms（半开区间 [start, end)）")
        return self


class NarrationSpec(BaseModel):
    """一条口述的可播时段窗口，毫秒，含起点不含终点。"""

    id: str = Field(min_length=1, max_length=128)
    window_start_ms: int = Field(ge=0)
    window_end_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_order(self) -> "NarrationSpec":
        if self.window_end_ms <= self.window_start_ms:
            raise ValueError("window_end_ms 必须大于 window_start_ms（半开区间 [start, end)）")
        return self


class Plan(BaseModel):
    """上传表单中 plan 字段的 JSON 结构。"""

    dialogue: list[Interval] = Field(default_factory=list)
    narrations: list[NarrationSpec]

    @field_validator("narrations")
    @classmethod
    def _check_count(cls, v: list[NarrationSpec]) -> list[NarrationSpec]:
        if not v:
            raise ValueError("至少需要 1 条口述")
        if len(v) > MAX_NARRATIONS:
            raise ValueError(f"口述最多 {MAX_NARRATIONS} 条，收到 {len(v)} 条")
        return v

    @model_validator(mode="after")
    def _check_unique_ids(self) -> "Plan":
        ids = [n.id for n in self.narrations]
        if len(set(ids)) != len(ids):
            raise ValueError("口述 id 不能重复")
        return self
