import os
import secrets
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .schemas import Change, Create, Id, Step, Stop, Timing, Turn
from .store import History
from .stream import chat_response, stop_chat


def configure(app, directory):
    root = Path(directory)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    token_file = root / 'access.token'
    if not token_file.exists():
        with os.fdopen(os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as f:
            f.write(secrets.token_urlsafe(32) + '\n')
    token = token_file.read_text().strip()
    if len(token) < 32 or not token.isascii():
        raise RuntimeError('无效的会话访问凭证')
    app.state.history_token = token
    app.state.history = History(root)


async def authenticate(request: Request, response: Response,
                       auth: Annotated[HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))]):
    if not auth or not secrets.compare_digest(auth.credentials.encode(), request.app.state.history_token.encode()):
        raise HTTPException(401, '请提供有效的个人历史访问凭证', headers={'WWW-Authenticate': 'Bearer'})
    response.headers['Cache-Control'] = 'no-store'


router = APIRouter(prefix='/v1/sessions', tags=['历史会话'], dependencies=[Depends(authenticate)])


@router.get('', summary='按最近活动时间分页读取个人历史')
def sessions(request: Request, cursor: str | None = None, limit: int = Query(30, ge=1, le=100)):
    return request.app.state.history.page(cursor, limit)


@router.post('', status_code=201, summary='新建固定模式会话')
def create(request: Request, body: Create):
    history = request.app.state.history
    with history.db(True) as db:
        history.insert(db, body.id, body)
        return history.summary(db, body.id)


@router.get('/{sid}', summary='读取会话、版本分支与分析快照')
def detail(request: Request, sid: Id):
    return request.app.state.history.detail(sid)


@router.patch('/{sid}', summary='修改标题或切换消息版本')
def change(request: Request, sid: Id, body: Change):
    return request.app.state.history.change(sid, body)


@router.delete('/{sid}', status_code=204, summary='删除会话及所属分析材料')
def delete(request: Request, sid: Id, revision: int):
    request.app.state.history.delete(sid, revision)
    return Response(status_code=204)


@router.post('/{sid}/messages', summary='保存问题并流式生成回复',
             responses={200: {'content': {'text/event-stream': {'schema': {'type': 'string'}}}}})
async def message(request: Request, sid: Id, body: Turn):
    return chat_response(request, sid, body)


@router.post('/{sid}/messages/{reply}/stop', status_code=204, summary='停止生成并保留已生成正文')
async def stop(request: Request, sid: Id, reply: Id):
    await stop_chat(request, sid, reply)
    return Response(status_code=204)


@router.patch('/{sid}/messages/{reply}/timing', status_code=204, summary='记录浏览器测得的耗时和速度')
def timing(request: Request, sid: Id, reply: Id, body: Timing):
    request.app.state.history.timing(sid, reply, body)
    return Response(status_code=204)


@router.post('/{sid}/steps', summary='保存确认后的分析步骤及其结果')
def step(request: Request, sid: Id, body: Step):
    return request.app.state.history.append(sid, body)[0]


@router.post('/{sid}/steps/{reply}/stop', summary='停止本轮分析并记录已完成篇数')
def stop_step(request: Request, sid: Id, reply: Id, body: Stop):
    return request.app.state.history.stop_step(sid, reply, body.completed)


@router.get('/{sid}/artifacts/{aid}', summary='获取分析结果及其上游引用')
def artifact(request: Request, sid: Id, aid: Id):
    return request.app.state.history.artifact(sid, aid)
