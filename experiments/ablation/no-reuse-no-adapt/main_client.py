"""Share each backend's verified number of episode leases with existing workloads."""
import asyncio
from contextlib import asynccontextmanager
import fcntl
import json
import os
from pathlib import Path

import httpx
from openai import AsyncOpenAI
from wire_audit import AuditedClient
from tokenize_compat import install

if os.environ["EVAL_BACKBONE"] == "qwen9b":
    install()


class ClientPool:
    def __init__(self):
        fleet = json.loads(Path(os.environ['EVAL_FLEET']).read_text())
        self.lease_dir = Path(os.environ['SR_G7_SHARED_ENGINE_LEASES'])
        self.available = asyncio.Queue()
        self.clients = {}
        self.slots = {row['port']: row['maxseq'] for row in fleet}
        for port in self.slots:
            client = AsyncOpenAI(
                base_url=f'http://127.0.0.1:{port}/v1',
                api_key='EMPTY', timeout=1800, max_retries=0,
                http_client=httpx.AsyncClient(
                    limits=httpx.Limits(max_keepalive_connections=0),
                    headers={'Connection': 'close'},
                ),
            )
            self.clients[port] = AuditedClient(client, Path(os.environ['GR_RUN']), port)
        ports = list(self.slots)
        if os.environ['EVAL_SUITE'] == 'fourcase':
            ports = ports[-1:] + ports[:-1]
        for slot in range(max(self.slots.values())):
            for port in ports:
                if slot < self.slots[port]:
                    self.available.put_nowait((port, slot))

    @asynccontextmanager
    async def lease(self):
        port, start = await self.available.get()
        held = None
        try:
            while held is None:
                for shift in range(self.slots[port]):
                    slot = (start + shift) % self.slots[port]
                    handle = (self.lease_dir / f'{port}-{slot}.lock').open('a')
                    try:
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        handle.close()
                        continue
                    held = handle
                    break
                if held is None:
                    await asyncio.sleep(.2)
            yield self.clients[port]
        finally:
            if held is not None:
                held.close()
            self.available.put_nowait((port, start))

    async def close(self):
        await asyncio.gather(*(client.close() for client in self.clients.values()))
