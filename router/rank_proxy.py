"""Expose fixed vLLM DP ranks as transparent workers for SGLang Model Gateway."""
import asyncio
import hashlib
import json
import time
import sys
from dataclasses import dataclass
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

from backend_config import load_config


@dataclass
class Worker:
    name: str
    endpoint: str
    rank: int
    port: int


HOP_HEADERS = {'connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization',
               'te', 'trailer', 'transfer-encoding', 'upgrade', 'host', 'content-length'}


def with_reasoning_alias(payload: bytes) -> bytes:
    """Keep the old chat API's reasoning_content alias for messages and SSE deltas."""
    try:
        event = json.loads(payload)
    except ValueError:
        return payload
    if not isinstance(event, dict):
        return payload
    changed = False
    for choice in event.get("choices") or []:
        message = choice.get("message") or choice.get("delta") or {}
        if message.get("reasoning") is not None and message.get("reasoning_content") is None:
            message["reasoning_content"] = message["reasoning"]
            changed = True
    return json.dumps(event, ensure_ascii=False).encode() if changed else payload


async def chat_stream(content):
    # Split on SSE lines, not TCP chunks. Tool arguments may span many events.
    pending = b""
    async for chunk in content.iter_any():
        lines = (pending + chunk).split(b"\n")
        pending = lines.pop()
        for line in lines:
            if line.startswith(b"data:"):
                payload = line[5:].strip()
                if payload and payload != b"[DONE]":
                    line = b"data: " + with_reasoning_alias(payload)
            yield line + b"\n"
    if pending:
        yield pending


def create_app(worker: Worker, client: ClientSession, config: dict) -> web.Application:
    model_id = config.get('model', 'deepseek-ai/DeepSeek-V4.1-Flash')
    tokenizer = str(Path(config['tokenizer']).resolve())
    audit_path = Path(config['audit']).resolve()
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    async def forward(request: web.Request) -> web.StreamResponse:
        if request.path in {'/server_info', '/get_server_info', '/model_info', '/get_model_info'}:
            async with client.get(worker.endpoint + '/v1/models') as upstream:
                data = await upstream.json()
                if upstream.status != 200:
                    return web.json_response(data, status=upstream.status)
            model = next(x for x in data['data'] if x['id'] == model_id)
            return web.json_response({'model_id': model_id, 'model_path': tokenizer, 'served_model_name': model_id,
                                      'tokenizer_path': tokenizer,
                                      'dp_size': 1, 'tp_size': config['tp_size'], 'max_model_len': model.get('max_model_len'),
                                      'is_generation': True, 'architectures': ['DeepseekV41ForCausalLM']})
        body = await request.read()
        wire_cache_salt = None
        if request.path in {'/v1/chat/completions','/v1/completions'} and request.headers.get('X-SMG-Routing-Key'):
            data = json.loads(body)
            wire_cache_salt = data.get('cache_salt')
            salt = request.headers['X-SMG-Routing-Key']
            if len(salt)>1024 or (wire_cache_salt is not None and wire_cache_salt!=salt):
                raise web.HTTPBadRequest(text='Invalid or conflicting cache salt')
            data['cache_salt'] = salt
            body = json.dumps(data).encode()
        if request.path == '/v1/completions':
            data = json.loads(body)
            if isinstance(data.get('prompt'),str) and data['prompt'].startswith('<｜begin▁of▁sentence｜>'):
                data['add_special_tokens'] = False
                body = json.dumps(data).encode()
        alias = config.get('reasoning_content_alias', False) and request.path == '/v1/chat/completions'
        headers = {k:v for k,v in request.headers.items()
                   if k.lower() not in HOP_HEADERS | {'x-smg-routing-key', 'x-data-parallel-rank'}
                   and not (alias and k.lower() == 'accept-encoding')}
        if alias:
            headers['Accept-Encoding'] = 'identity'
        headers['X-data-parallel-rank'] = str(worker.rank)
        started = time.time()
        audit = None
        if request.path in {'/v1/chat/completions','/v1/completions'}:
            data = json.loads(body)
            audit = {'worker':worker.name, 'rank':worker.rank, 'started':started,
                     'body_sha256':hashlib.sha256(body).hexdigest(), 'keys':sorted(data), 'path':request.path, 'add_special_tokens':data.get('add_special_tokens'),
                     'prompt_sha256':hashlib.sha256(json.dumps(data.get('prompt')).encode()).hexdigest(),
                     'chat_template_kwargs':data.get('chat_template_kwargs'),
                     'max_tokens':data.get('max_tokens',data.get('max_completion_tokens')), 'stream':data.get('stream'),
                     'stream_options':data.get('stream_options'),
                     'top_k':data.get('top_k'), 'top_p':data.get('top_p'), 'seed':data.get('seed'),
                     'cache_salt':data.get('cache_salt'), 'wire_cache_salt':wire_cache_salt, 'temperature':data.get('temperature'),
                     'messages_sha256':hashlib.sha256(json.dumps(data.get('messages'),sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
                     'request_id':headers.get('X-Request-Id',headers.get('x-request-id'))}
        status = None
        finished = False
        try:
            async with client.request(request.method, worker.endpoint + str(request.rel_url),
                                      data=body or None, headers=headers) as upstream:
                status = upstream.status
                outgoing = {k:v for k,v in upstream.headers.items() if k.lower() not in HOP_HEADERS}
                outgoing['X-DSV4-Worker'] = worker.name
                response = web.StreamResponse(status=status, headers=outgoing)
                await response.prepare(request)
                adapt = alias and status == 200 and 'Content-Encoding' not in upstream.headers
                if adapt and upstream.content_type == 'application/json':
                    await response.write(with_reasoning_alias(await upstream.read()))
                else:
                    chunks = (chat_stream(upstream.content) if adapt and upstream.content_type == 'text/event-stream'
                              else upstream.content.iter_any())
                    async for chunk in chunks:
                        await response.write(chunk)
                await response.write_eof()
                finished = True
                return response
        finally:
            if audit is not None:
                audit.update(status=status, finished=finished, seconds=time.time()-started)
                with audit_path.open('a') as log:
                    log.write(json.dumps(audit)+'\n')

    app = web.Application(client_max_size=64*1024*1024)
    app.router.add_route('*', '/{path:.*}', forward)
    return app


async def start(worker: Worker, client: ClientSession, config: dict) -> web.AppRunner:
    app = create_app(worker, client, config)
    runner = web.AppRunner(app, handler_cancellation=True, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, '127.0.0.1', worker.port).start()
    return runner


async def main() -> None:
    config = load_config(Path(sys.argv[1]))
    workers = [Worker(**v) for v in config['workers']]
    async with ClientSession(timeout=ClientTimeout(total=14400, connect=15, sock_read=3600),
                             connector=TCPConnector(limit=1024, keepalive_timeout=2),
                             trust_env=False, auto_decompress=False) as client:
        runners = [await start(worker, client, config) for worker in workers]
        print('rank proxies ready', flush=True)
        try:
            await asyncio.Event().wait()
        finally:
            for runner in runners:
                await runner.cleanup()


if __name__ == '__main__':
    asyncio.run(main())
