from .data import TokenCounter
from .prompt import SYSTEM_PROMPT, build_user_prompt
from .schemas import CausalRequest


def validate_causal_payload(
    payload: CausalRequest,
    counter: TokenCounter,
    *,
    max_events: int,
    max_context_tokens: int,
    max_new_tokens: int,
    model: str = "",
) -> dict:
    if len(payload.events) > max_events:
        raise ValueError(f"events 最多 {max_events} 个，当前 {len(payload.events)} 个")
    texts = sorted((e.原句 for e in payload.events), key=counter.count, reverse=True)[:2]
    probe = build_user_prompt(payload.doc_name, payload.doc_text, texts[0], texts[-1], model=model)
    estimated = counter.count_chat(SYSTEM_PROMPT, probe)
    if estimated + max_new_tokens > max_context_tokens:
        raise ValueError({
            "message": "提示词超出模型上下文",
            "estimated_input_tokens": estimated,
            "max_new_tokens": max_new_tokens,
            "max_context_tokens": max_context_tokens,
        })
    return {**payload.model_dump(), "estimated_input_tokens": estimated}
