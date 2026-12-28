from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Id = Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9_-]{1,80}$')]
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
Mode = Literal['chat', 'events', 'graph', 'events_graph', 'events_forecast']


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class NewSession(Strict):
    title: Title
    mode: Mode


class Create(NewSession):
    id: Id = Field(default_factory=lambda: uuid4().hex)


class Change(Strict):
    revision: int = Field(ge=0)
    title: Title | None = None
    selectedId: Id | None = None

    @model_validator(mode='after')
    def one_change(self):
        if bool(self.title) == bool(self.selectedId):
            raise ValueError('请提供标题或要切换的消息 ID')
        return self


class Turn(Strict):
    revision: int = Field(ge=0)
    create: NewSession | None = None
    parentId: Id | None = None
    userId: Id | None = None
    content: str | None = Field(None, max_length=500000)
    replyId: Id

    @model_validator(mode='after')
    def validate_turn(self):
        if self.userId is None:
            if not self.parentId or self.content is not None:
                raise ValueError('重新生成时需要原问题 ID')
        elif not self.content or not self.content.strip():
            raise ValueError('消息不可为空')
        return self


class Event(Strict):
    label: str
    evidence: str
    note: str


class ForecastOptions(Strict):
    keyNodes: bool
    focus: str


class Story(Strict):
    id: Id
    title: str
    short: str
    source: str
    date: str
    paragraphs: list[str]
    originalText: str | None = None
    events: list[Event] = Field(max_length=2000)
    rows: list[list[int]]
    edges: list[tuple[int, int, str]]
    partialGraph: bool | None = None
    forecast: str
    watch: list[str]
    predictionOptions: ForecastOptions | None = None

    @model_validator(mode='after')
    def valid_graph(self):
        size = len(self.events)
        if sorted(i for row in self.rows for i in row) != list(range(size)):
            raise ValueError('事件排布与节点不一致')
        if any(not (0 <= i < size and 0 <= j < size) for i, j, _ in self.edges):
            raise ValueError('图中存在无效连线')
        return self


class Events(Strict):
    task: Literal['events']
    articles: list[Story] = Field(min_length=1, max_length=100)


class Graph(Strict):
    task: Literal['graph']
    sourceId: Id
    indices: list[int] = Field(min_length=2)
    graph: Story


class Forecast(Strict):
    task: Literal['forecast']
    sourceId: Id
    keyNodes: bool
    focus: str
    graph: Story


class Step(Turn):
    analysis: Events | Graph | Forecast = Field(discriminator='task')


class Stop(Strict):
    completed: int = Field(0, ge=0)


class Timing(Strict):
    firstTextMs: float | None = Field(None, ge=0)
    elapsedMs: float = Field(ge=0)
    tokensPerSecond: float | None = Field(None, ge=0)
