"""Stream model replies and persist their progress in session history."""
import asyncio
import json
import logging
import time
from contextlib import aclosing

import anyio
import httpx
from fastapi import Request
from fastapi.responses import StreamingResponse

from vllm_module.router import _usage_stream
from vllm_module.schemas import ChatRequest

from .schemas import Turn


log = logging.getLogger(__name__)
DONE = '[DONE]'
GENERATION_ERROR = '模型生成失败，请重新生成。'


def _messages(path):
    messages = []
    for user, reply in zip(path, path[1:]):
        if user['role'] != 'user' or user.get('analysis'):
            continue
        if reply['role'] != 'assistant' or reply.get('error'):
            continue
        messages.append({'role': 'user', 'content': user['content']})
        if reply['content'].strip():
            messages.append({'role': 'assistant', 'content': reply['content']})
    messages.append({'role': 'user', 'content': path[-1]['content']})
    return messages


async def _events(lines):
    data = []
    async for line in lines:
        line = line.rstrip('\r\n')
        if line.startswith('data:'):
            data.append(line[5:].lstrip())
        elif not line and data:
            yield '\n'.join(data)
            data.clear()
    if data:
        yield '\n'.join(data)


def _sse(data):
    return ''.join(f'data: {line}\n' for line in data.split('\n')) + '\n'


class _ModelError(Exception):
    pass


class _Reply:
    def __init__(self, history, key, active):
        self.history = history
        self.key = key
        self.active = active
        self.started = time.monotonic()
        self.parts = []
        self.stats = {}
        self.truncated = False
        self.status = 'running'
        self.timer = None
        self.queue = asyncio.Queue(maxsize=1)
        self.task = None
        self.aborted = False

    def checkpoint(self, status='running', error=None):
        self.stats['elapsedMs'] = (time.monotonic() - self.started) * 1000
        self.history.checkpoint(*self.key, ''.join(self.parts), self.stats.copy(),
                                status=status, error=error)

    def save_progress(self):
        self.timer = None
        try:
            self.checkpoint()
        except Exception:
            log.exception('Could not save chat progress')

    def finish(self, status, error=None):
        if self.status != 'running':
            return
        self.checkpoint(status, error)
        self.status = status
        if self.timer is not None:
            self.timer.cancel()
        self.active.pop(self.key, None)

    def abort(self):
        try:
            self.finish('stopped')
        finally:
            if not self.aborted and self.task is not None and not self.task.done():
                self.aborted = True
                self.task.cancel()
                if not self.queue.empty():
                    self.queue.get_nowait()
                self.queue.put_nowait(None)

    def accept(self, chunk):
        if chunk.get('error'):
            raise _ModelError(GENERATION_ERROR)
        choice = (chunk.get('choices') or [{}])[0]
        text = (choice.get('delta') or {}).get('content')
        if isinstance(text, str) and text:
            self.parts.append(text)
        usage = chunk.get('usage') or {}
        details = usage.get('prompt_tokens_details') or {}
        values = {'promptTokens': usage.get('prompt_tokens'),
                  'outputTokens': usage.get('completion_tokens'),
                  'cachedTokens': details.get('cached_tokens')}
        updates = {key: value for key, value in values.items()
                   if value is not None and self.stats.get(key) != value}
        self.stats.update(updates)
        if (text or updates) and self.timer is None:
            self.timer = asyncio.get_running_loop().call_later(0.5, self.save_progress)
        if choice.get('finish_reason') == 'length':
            self.truncated = True
        elif choice.get('finish_reason') == 'error':
            raise _ModelError(GENERATION_ERROR)

    async def read(self, service, path, details):
        body = ChatRequest(messages=_messages(path), stream=True, stream_options={
            'include_usage': True, 'continuous_usage_stats': True,
        })
        async with aclosing(await service.complete(body)) as upstream:
            if not upstream.is_success:
                detail = (await upstream.aread()).decode(errors='replace').lower()
                if 'context length' in detail or 'too many tokens' in detail:
                    raise _ModelError('对话超出模型上下文长度，请缩短消息或开启新对话。')
                raise _ModelError(f'对话请求失败（HTTP {upstream.status_code}），请检查服务后重新生成。')
            lines = _usage_stream(upstream) if details else upstream.aiter_lines()
            try:
                async for data in _events(lines):
                    if not data.strip():
                        continue
                    if data.strip() == DONE:
                        return True
                    self.accept(json.loads(data))
                    await self.queue.put(_sse(data))
            except (httpx.ReadError, httpx.RemoteProtocolError):
                return False
        return False

    async def produce(self, service, path, details):
        terminal = None
        try:
            if not await self.read(service, path, details):
                self.finish('stopped')
            else:
                if self.truncated:
                    self.finish('failed', '达到模型长度上限，回复已截断。')
                elif not any(part.strip() for part in self.parts):
                    self.finish('failed', '模型返回了空回复，请重新生成。')
                else:
                    self.finish('done')
                terminal = _sse(DONE)
        except Exception as exc:
            if isinstance(exc, _ModelError):
                error = str(exc)
            else:
                log.exception('Chat stream failed')
                error = GENERATION_ERROR
            terminal = _sse(json.dumps({'error': {'message': error}}, ensure_ascii=False))
            self.finish('failed', error)
        finally:
            if not self.aborted:
                if terminal is not None:
                    await self.queue.put(terminal)
                await self.queue.put(None)

    async def body(self, service, path, details):
        try:
            yield ': connected\n\n'
            if self.status != 'running':
                return
            self.task = asyncio.create_task(self.produce(service, path, details))
            while (event := await self.queue.get()) is not None:
                yield event
        finally:
            self.abort()

    async def join(self):
        if self.task is not None:
            await asyncio.shield(asyncio.gather(self.task, return_exceptions=True))


class _ChatResponse(StreamingResponse):
    def __init__(self, reply, service, path, details):
        self.reply = reply
        super().__init__(reply.body(service, path, details), media_type='text/event-stream',
                         headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})

    async def __call__(self, scope, receive, send):
        # Watch receive even when upstream has sent no data and ASGI send is idle.
        try:
            async with anyio.create_task_group() as group:
                async def send_stream():
                    try:
                        await self.stream_response(send)
                    except OSError:
                        pass
                    finally:
                        group.cancel_scope.cancel()

                group.start_soon(send_stream)
                await self.listen_for_disconnect(receive)
                group.cancel_scope.cancel()
        finally:
            try:
                self.reply.abort()
            finally:
                with anyio.CancelScope(shield=True):
                    await self.reply.join()


def chat_response(request: Request, sid: str, body: Turn) -> StreamingResponse:
    state = request.app.state
    history = state.history
    service = state.models
    details = state.cfg.get('enable_prompt_tokens_details', False)
    active = getattr(state, '_chat_streams', None)
    if active is None:
        active = state._chat_streams = {}
    _, path = history.append(sid, body)
    key = (sid, body.replyId)
    reply = active[key] = _Reply(history, key, active)
    return _ChatResponse(reply, service, path, details)


async def stop_chat(request: Request, sid: str, reply_id: str) -> None:
    active = getattr(request.app.state, '_chat_streams', {})
    reply = active.get((sid, reply_id))
    if reply is not None:
        reply.abort()
        await reply.join()
