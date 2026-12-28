from .gateway import VLLMClient
from .schemas import ChatRequest


class ModelService:
    def __init__(self, client: VLLMClient, text_model: str, causal_model: str):
        self.client = client
        self.text_model = text_model
        self.causal_model = causal_model

    async def check_models(self) -> list[str]:
        available = await self.client.models()
        missing = [m for m in (self.text_model, self.causal_model) if m not in available]
        if missing:
            raise RuntimeError(f"vLLM 缺少模型 {missing}")
        return available

    async def complete(self, body: ChatRequest):
        if body.model and body.model != self.text_model:
            raise ValueError(f"文本 API 只支持 {self.text_model}")
        payload = body.model_dump(exclude_unset=True)
        payload["model"] = self.text_model
        payload["chat_template_kwargs"] = {"enable_thinking": False, **(body.chat_template_kwargs or {})}
        return await self.client.completions(payload)
