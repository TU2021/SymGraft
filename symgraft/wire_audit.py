"""Durable request/return records; uncertain requests never disappear on errors."""
import json
import os
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace


def append(path, value):
    with path.open('a') as out:
        out.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        out.flush(); os.fsync(out.fileno())


class AuditedClient:
    def __init__(self, client, run, engine):
        self.client = client; self.run = run; self.engine = engine
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        assert kwargs.get('model')==os.environ['GR_EVAL_SERVED_MODEL'],'All LLM roles must use fixed checkpoint40'
        db = sqlite3.connect(self.run/'request-ledger.sqlite3', isolation_level=None)
        try:
            row = db.execute('INSERT INTO calls(engine,phase,started) VALUES(?,?,?)',
                             (self.engine, 'RESERVED', time.time()))
            call_id = row.lastrowid
            # One process/event loop appends these records without an await boundary.
            append(self.run/'wire-requests.jsonl', dict(call_id=call_id, engine=self.engine,
                epoch=time.time(), request=kwargs))
            try:
                response = await self.client.chat.completions.create(**kwargs)
                raw = response.model_dump()
                append(self.run/'wire-responses.jsonl', dict(call_id=call_id, engine=self.engine,
                    epoch=time.time(), response=raw))
                db.execute('UPDATE calls SET phase=?,response_id=?,usage=?,ended=? WHERE id=?',
                    ('RETURNED', raw.get('id'), json.dumps(raw.get('usage')), time.time(), call_id))
                return response
            except BaseException as exc:
                db.execute('UPDATE calls SET phase=?,error=?,ended=? WHERE id=?',
                    ('UNCERTAIN', repr(exc), time.time(), call_id))
                append(self.run/'wire-errors.jsonl', dict(call_id=call_id, epoch=time.time(), error=repr(exc)))
                raise
        finally:
            db.close()

    async def close(self):
        await self.client.close()


def wrap_clients(clients):
    run = Path(os.environ['GR_RUN'])
    with sqlite3.connect(run/'request-ledger.sqlite3') as db:
        db.execute('CREATE TABLE IF NOT EXISTS calls(id INTEGER PRIMARY KEY AUTOINCREMENT, engine INTEGER, '
                   'phase TEXT, started REAL, ended REAL, response_id TEXT, usage TEXT, error TEXT)')
    return [AuditedClient(client, run, i) for i, client in enumerate(clients)]
