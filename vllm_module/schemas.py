from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str = Field(min_length=1, examples=["user"])
    content: str | list[dict] | None = Field(None, examples=["你好"])


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str | None = Field(None, description="仅允许配置的文本模型", examples=["qwen3-8b"])
    messages: list[Message] = Field(min_length=1)
    stream: StrictBool = False
    chat_template_kwargs: dict[str, Any] | None = Field(None, description="默认关闭 enable_thinking")


class ModelInfo(BaseModel):
    id: str
    object: Literal["model"] = "model"
    owned_by: str = "vllm"


class Models(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelInfo]


class ChatCompletion(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    model: str
    choices: list[dict]
    usage: dict | None = None
