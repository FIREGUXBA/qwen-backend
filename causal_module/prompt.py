"""与训练时完全一致的提示词。源：scripts/prepare_data.py。"""

SYSTEM_PROMPT = "你是严谨的事件因果关系判别助手。"
USER_TEMPLATE = (
    "下面是一篇文档的标题与全文。\n"
    "文档标题: {doc_name}\n"
    "文档全文: {doc_text}\n\n"
    "请基于文档内容判断下面两个事件之间是否存在因果关系；若存在，请指出原因事件和结果事件。\n"
    "事件1: {event1}\n"
    "事件2: {event2}\n"
    "只输出一个 JSON 对象，不要输出 JSON 以外的任何文字。\n"
    '存在因果时输出：{{"is_causal": true, "cause": "事件1", "effect": "事件2"}}\n'
    '不存在因果时输出：{{"is_causal": false, "cause": null, "effect": null}}'
)


ORDERED_TEMPLATE = '''文档标题：{doc_name}
文档全文：
{doc_text}

以下事件已按先后顺序排列。
事件1：{event1}
事件2：{event2}

请根据文档判断事件1是否导致、促使或触发了事件2。仅有时间先后、主题相关、主体相同或语义相似不足以认定因果关系。证据不足时判为无因果关系。
只输出一个 JSON 对象。存在因果关系时输出 {{"is_causal": true}}，否则输出 {{"is_causal": false}}。'''


def build_user_prompt(doc_name: str, doc_text: str, event1: str, event2: str, *, model: str = "") -> str:
    template = ORDERED_TEMPLATE if model == "ordered-best" else USER_TEMPLATE
    return template.format(
        doc_name=doc_name, doc_text=doc_text, event1=event1, event2=event2
    )
