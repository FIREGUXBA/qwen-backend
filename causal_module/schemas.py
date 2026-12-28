from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

NonBlank = Annotated[str, Field(min_length=1, pattern=r"\S")]


class Event(BaseModel):
    model_config = ConfigDict(extra="allow")
    事件编号: NonBlank = Field(examples=["e1"])
    原句: NonBlank = Field(examples=["连续降雨导致河流水位上涨。"])


class CausalRequest(BaseModel):
    doc_id: NonBlank = Field(examples=["D001"])
    doc_name: NonBlank = Field(examples=["降雨与河流水位"])
    doc_text: NonBlank = Field(examples=["连续降雨导致河流水位上涨。"])
    events: list[Event] = Field(min_length=1, description="同一文档内事件编号唯一，默认最多 100 个")
    split: StrictBool = Field(False, description="成功时拆分链式、分叉和对撞结构")

    @field_validator("events")
    @classmethod
    def unique_ids(cls, events: list[Event]) -> list[Event]:
        if len({e.事件编号.strip() for e in events}) != len(events):
            raise ValueError("事件编号重复")
        return events


class Progress(BaseModel):
    done: int
    total: int


class Edge(BaseModel):
    cause: str
    effect: str
    reason: str | None = None
    predicted: bool


class Graph(BaseModel):
    doc_id: str
    doc_name: str
    doc_text: str
    events: list[dict]
    causal_edges: list[Edge]
    prediction: dict[str, int | str]


class PatternLibrary(BaseModel):
    instances: list[dict]
    stats: dict


class JobResult(BaseModel):
    graph: Graph
    pattern_library: PatternLibrary | None = None


class Job(BaseModel):
    job_id: str
    status: Literal["queued", "running", "cancelling", "succeeded", "failed", "cancelled"]
    progress: Progress
    warnings: list[str]
    error: str | None
    created_at: str
    updated_at: str
    result: JobResult | None
