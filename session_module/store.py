"""SQLite history. Each edit appends a branch. Completed artifacts outlive job cleanup."""
import json
import sqlite3
import time
from contextlib import contextmanager
from uuid import uuid4

from fastapi import HTTPException

from .schemas import Change, NewSession, Step, Turn


SCHEMA = '''
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, mode TEXT NOT NULL, stage TEXT NOT NULL,
    rootMessageId TEXT, revision INTEGER NOT NULL DEFAULT 0, updatedAt INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS recent ON sessions(updatedAt DESC, id DESC);
CREATE TABLE IF NOT EXISTS messages (
    sid TEXT NOT NULL REFERENCES sessions ON DELETE CASCADE, id TEXT NOT NULL,
    parentId TEXT, selectedChildId TEXT, role TEXT NOT NULL, content TEXT NOT NULL,
    status TEXT NOT NULL, stats TEXT, error TEXT, completed INTEGER, PRIMARY KEY(sid,id)
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, sid TEXT NOT NULL REFERENCES sessions ON DELETE CASCADE,
    article TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS analysis_steps (
    sid TEXT NOT NULL, reply TEXT NOT NULL, task TEXT NOT NULL, params TEXT NOT NULL,
    PRIMARY KEY(sid,reply), FOREIGN KEY(sid,reply) REFERENCES messages(sid,id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY, sid TEXT NOT NULL, reply TEXT NOT NULL,
    document TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    source TEXT, result TEXT NOT NULL,
    FOREIGN KEY(sid,reply) REFERENCES analysis_steps(sid,reply) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS artifact_step ON artifacts(sid,reply);
'''


def now():
    return time.time_ns() // 1_000_000


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def require(condition, message='无效的消息分支或分析来源', code=422):
    if not condition:
        raise HTTPException(code, message)


def selected(messages, root):
    path = []
    while root:
        item = messages[root]
        path.append(item)
        root = item.get('selectedChildId')
    return path


def stage(mode, last):
    if last.get('stopped'):
        return '已停止'
    if last.get('error'):
        return '生成失败'
    task = last.get('analysis', {}).get('task')
    if task == 'events' and mode != 'events':
        return '等待选择事件'
    if task == 'graph' and mode == 'events_forecast':
        return '等待确认预测'
    return '已完成'


class History:
    def __init__(self, root):
        self.path = root / 'history.db'
        with self.db() as db:
            db.executescript(SCHEMA)
            # The deployment has one API worker. Keep the last checkpoint after a restart.
            db.execute("UPDATE messages SET status='stopped' WHERE status='running'")
            db.execute("UPDATE sessions SET stage='已停止' WHERE stage='生成中'")

    @contextmanager
    def db(self, write=False):
        db = sqlite3.connect(self.path, timeout=5)
        try:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys=ON')
            with db:
                db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
                yield db
        except sqlite3.IntegrityError as exc:
            raise HTTPException(409, 'ID 重复，请重新打开会话') from exc
        finally:
            db.close()

    @staticmethod
    def summary(db, sid, revision=None):
        row = db.execute('SELECT * FROM sessions WHERE id=?', (sid,)).fetchone()
        require(row, '会话不存在', 404)
        if revision is not None:
            require(row['revision'] == revision, '其他设备已修改会话，请重新打开', 409)
            require(row['stage'] != '生成中', '该会话正在生成，请稍后重试', 409)
        return dict(row)

    def page(self, cursor, limit):
        sql, args = 'SELECT * FROM sessions', []
        if cursor:
            ts, _, key = cursor.partition(':')
            require(ts.isascii() and ts.isdigit() and len(ts) <= 16 and key, '无效游标')
            sql += ' WHERE (updatedAt,id) < (?,?)'
            args = [int(ts), key]
        with self.db() as db:
            rows = [dict(r) for r in db.execute(sql + ' ORDER BY updatedAt DESC,id DESC LIMIT ?', (*args, limit+1))]
        more = len(rows) > limit
        return {'items': rows[:limit], 'next': f"{rows[limit-1]['updatedAt']}:{rows[limit-1]['id']}" if more else None}

    @staticmethod
    def insert(db, sid, new: NewSession):
        db.execute('INSERT INTO sessions(id,title,mode,stage,updatedAt) VALUES (?,?,?,?,?)',
                   (sid, new.title, new.mode, '等待输入', now()))

    def delete(self, sid, revision):
        with self.db(True) as db:
            self.summary(db, sid, revision)
            db.execute('DELETE FROM sessions WHERE id=?', (sid,))

    def artifact(self, sid, aid):
        with self.db() as db:
            row = db.execute('''SELECT a.*,d.article,s.task FROM artifacts a JOIN documents d ON d.id=a.document
                                JOIN analysis_steps s ON s.sid=a.sid AND s.reply=a.reply WHERE a.sid=? AND a.id=?''',
                             (sid, aid)).fetchone()
            require(row, '分析结果不存在', 404)
            message = self.messages(db, sid)[row['reply']]
            require(aid in message.get('artifactIds', []), '该分析结果未完成', 404)
            return {'id': aid, 'task': row['task'], 'replyId': row['reply'], 'sourceArtifactId': row['source'],
                    'story': {**json.loads(row['article']), **json.loads(row['result'])}}

    @staticmethod
    def messages(db, sid):
        items = {}
        for row in db.execute('SELECT * FROM messages WHERE sid=? ORDER BY rowid', (sid,)):
            item = {k: row[k] for k in ('id','role','parentId','selectedChildId','content','completed','error')
                    if row[k] is not None}
            if row['stats']:
                item['stats'] = json.loads(row['stats'])
            if row['status'] == 'stopped':
                item['stopped'] = True
            item['parentId'] = row['parentId']
            items[row['id']] = item
        for row in db.execute('''SELECT s.*,a.id,a.result,d.article FROM analysis_steps s
                    JOIN artifacts a ON a.sid=s.sid AND a.reply=s.reply JOIN documents d ON d.id=a.document
                    WHERE s.sid=? ORDER BY a.rowid''', (sid,)):
            reply = items[row['reply']]
            article = json.loads(row['article'])
            data = reply.setdefault('analysis', {'task': row['task'], **json.loads(row['params'])})
            artifacts = reply.setdefault('artifactIds', [])
            if not reply.get('stopped') or len(artifacts) < reply.get('completed', 0):
                artifacts.append(row['id'])
            if row['task'] == 'events':
                data.setdefault('articles', []).append(article)
            else:
                if row['task'] == 'graph':
                    data['article'] = article
                data['graph'] = {**article, **json.loads(row['result'])}
            items[reply['parentId']]['analysis'] = data
        return items

    def detail(self, sid):
        with self.db() as db:
            result = self.summary(db, sid)
            result['messages'] = list(self.messages(db, sid).values())
            return result

    @staticmethod
    def link(db, sid, parent, child):
        if parent:
            db.execute('UPDATE messages SET selectedChildId=? WHERE sid=? AND id=?', (child, sid, parent))
        else:
            db.execute('UPDATE sessions SET rootMessageId=? WHERE id=?', (child, sid))

    def change(self, sid, body: Change):
        with self.db(True) as db:
            session = self.summary(db, sid, body.revision)
            if body.title:
                db.execute('UPDATE sessions SET title=?, revision=revision+1 WHERE id=?', (body.title, sid))
            else:
                items = self.messages(db, sid)
                target = items.get(body.selectedId)
                path = selected(items, session['rootMessageId'])
                require(target and any(m.get('parentId') == target.get('parentId') for m in path))
                self.link(db, sid, target.get('parentId'), body.selectedId)
                state = stage(session['mode'], selected(items, body.selectedId)[-1])
                db.execute('UPDATE sessions SET stage=?, revision=revision+1 WHERE id=?', (state, sid))
            return self.summary(db, sid)

    def append(self, sid, turn: Turn):
        analysis = isinstance(turn, Step)
        with self.db(True) as db:
            if turn.create:
                self.insert(db, sid, turn.create)
            session = self.summary(db, sid, turn.revision)
            mode = session['mode']
            require((mode != 'chat') == analysis, '会话模式不允许该操作')
            path = selected(self.messages(db, sid), session['rootMessageId'])
            if turn.parentId:
                pos = next((i for i, m in enumerate(path) if m['id'] == turn.parentId), None)
                require(pos is not None)
                path = path[:pos + 1]
            else:
                path = []
            if turn.userId:
                require(not path or path[-1]['role'] == 'assistant')
                self.link(db, sid, turn.parentId, turn.userId)
                db.execute('INSERT INTO messages(sid,id,parentId,role,content,status) VALUES (?,?,?,?,?,?)',
                           (sid, turn.userId, turn.parentId, 'user', turn.content, 'done'))
                path.append({'id': turn.userId, 'role': 'user', 'content': turn.content})
            else:
                require(path and path[-1]['role'] == 'user')
                if analysis:
                    previous = path[-1]['analysis'].copy()
                    previous.pop('article', None)
                    require(previous == turn.analysis.model_dump(mode='json', exclude_none=True), '重新生成不能修改原请求')
            user = path[-1]['id']
            self.link(db, sid, user, turn.replyId)
            db.execute('INSERT INTO messages(sid,id,parentId,role,content,status) VALUES (?,?,?,?,?,?)',
                       (sid, turn.replyId, user, 'assistant', '', 'done' if analysis else 'running'))
            state = '生成中'
            if analysis:
                self.save_step(db, sid, mode, turn, path)
                state = stage(mode, {'analysis': {'task': turn.analysis.task}})
            db.execute('UPDATE sessions SET stage=?, updatedAt=?, revision=revision+1 WHERE id=?', (state, now(), sid))
            return self.summary(db, sid), path

    @staticmethod
    def save_step(db, sid, mode, turn, path):
        params = turn.analysis.model_dump(mode='json', exclude_none=True)
        task = params.pop('task')
        require(task == 'events' or mode == 'events_forecast' or
                (task == 'graph' and mode in ('graph', 'events_graph')), '当前模式不支持此步骤')
        articles = params.pop('articles', [])
        graph = params.pop('graph', None)
        db.execute('INSERT INTO analysis_steps VALUES (?,?,?,?)', (sid, turn.replyId, task, dump(params)))
        if task == 'events':
            require(len({a['id'] for a in articles}) == len(articles), '文档 ID 重复')
            for article in articles:
                doc = uuid4().hex
                db.execute('INSERT INTO documents VALUES (?,?,?)', (doc, sid, dump(article)))
                db.execute('INSERT INTO artifacts VALUES (?,?,?,?,?,?)',
                           (uuid4().hex, sid, turn.replyId, doc, None, '{}'))
            return
        source = next((m for m in path if m['id'] == params['sourceId'] and m['role'] == 'assistant'), None)
        expected = 'events' if task == 'graph' else 'graph'
        require(source and source['analysis']['task'] == expected)
        if task == 'graph':
            candidates = source['analysis']['articles'][:source.get('completed')]
            index = next((i for i, a in enumerate(candidates) if a['id'] == graph['id']), None)
            require(index is not None)
            article = candidates[index]
            indices = params['indices']
            require(indices == sorted(set(indices)) and 0 <= indices[0] and indices[-1] < len(article['events']))
            require(graph['events'] == [article['events'][i] for i in indices], '图节点与选择不符')
            require(all(i != j for i, j, _ in graph['edges']), '事件不能指向自身')
        else:
            index = 0
            require(not source.get('stopped'))
            article = source['analysis']['graph']
            require(all(article[k] == graph[k] for k in ('events', 'edges', 'rows')))
            require(graph.get('predictionOptions') == {k: params[k] for k in ('keyNodes', 'focus')}, '预测选项不一致')
        require(all(article.get(k) == graph.get(k) for k in ('id','title','source','date','paragraphs','originalText')))
        source_id = source['artifactIds'][index]
        doc = db.execute('SELECT document FROM artifacts WHERE sid=? AND id=?', (sid, source_id)).fetchone()[0]
        result = {k: v for k, v in graph.items() if k not in ('id','title','source','date','paragraphs','originalText')}
        db.execute('INSERT INTO artifacts VALUES (?,?,?,?,?,?)', (uuid4().hex, sid, turn.replyId, doc, source_id, dump(result)))

    def checkpoint(self, sid, reply, content, stats, status='running', error=None):
        with self.db(True) as db:
            changed = db.execute('''UPDATE messages SET content=?,stats=?,status=?,error=?
                                    WHERE sid=? AND id=? AND status='running' ''',
                                 (content, dump(stats), status, error, sid, reply)).rowcount
            if changed and status != 'running':
                state = stage('chat', {'error': error, 'stopped': status == 'stopped'})
                db.execute('UPDATE sessions SET stage=?,updatedAt=? WHERE id=?', (state, now(), sid))

    def stop_step(self, sid, reply, completed):
        with self.db(True) as db:
            session = self.summary(db, sid)
            last = selected(self.messages(db, sid), session['rootMessageId'])
            require(last and last[-1]['id'] == reply and 'analysis' in last[-1], '分析步骤已变化', 409)
            require(completed <= len(last[-1]['analysis'].get('articles', [])))
            db.execute("UPDATE messages SET status='stopped',completed=? WHERE sid=? AND id=?", (completed, sid, reply))
            db.execute("UPDATE sessions SET stage='已停止',revision=revision+1 WHERE id=?", (sid,))
            return self.summary(db, sid)

    def timing(self, sid, reply, body):
        with self.db(True) as db:
            row = db.execute("SELECT stats FROM messages WHERE sid=? AND id=? AND role='assistant'", (sid, reply)).fetchone()
            require(row and row[0], '回复不存在', 404)
            stats = json.loads(row[0])
            stats.update(body.model_dump(exclude_none=True))
            db.execute('UPDATE messages SET stats=? WHERE sid=? AND id=?', (dump(stats), sid, reply))
