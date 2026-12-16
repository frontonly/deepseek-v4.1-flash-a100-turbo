import asyncio
import json
from pathlib import Path
import subprocess
import sys

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestClient, TestServer

from adaptive_router import parse_metrics
from backend_config import load_config
from benchmarks import run_sweep
from benchmarks.smoke import assistant_history, parallel_message
from rank_proxy import Worker, create_app


ROUTER = Path(__file__).resolve().parents[1] / "router"


def test_tp8_gateway_command_and_rank_limits(tmp_path):
    config = load_config(ROUTER / "config.tp8.example.json")
    assert config["tp_size"] == 8
    assert [(w["endpoint"], w["rank"]) for w in config["workers"]] == [("http://127.0.0.1:18005", 0)]
    (tmp_path / "tokenizer.json").write_text("{}")
    config["tokenizer"] = str(tmp_path)
    path = tmp_path / "router.json"
    path.write_text(json.dumps(config))
    command = [sys.executable, ROUTER / "launch.py", path, "--dry-run"]
    proxy, gateway = json.loads(subprocess.check_output(command))
    assert proxy[1:] == [str(ROUTER / "rank_proxy.py"), str(path)]
    assert gateway[gateway.index("--worker-urls") + 1:gateway.index("--policy")] == ["http://127.0.0.1:28180"]
    assert gateway[gateway.index("--tokenizer-path") + 1] == str(tmp_path)
    config["workers"][0]["rank"] = 1
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Invalid rank"):
        load_config(path)
    assert subprocess.run(command, capture_output=True).returncode != 0


@pytest.mark.parametrize("tp", [4, 8])
def test_proxy_json_sse_history_and_fixed_rank(tmp_path, tp):
    example = "config.tp8.example.json" if tp == 8 else "config.example.json"
    config = load_config(ROUTER / example)
    config["audit"] = str(tmp_path / "audit.jsonl")
    rank = 0 if tp == 8 else 1
    calls = [{"index": i, "id": f"call-{i}", "type": "function",
              "function": {"name": "lookup", "arguments": '{"key":'}} for i in range(2)]

    async def models(request):
        return web.json_response({"data": [{"id": config["model"], "max_model_len": 1048576}]})

    async def chat(request):
        assert request.headers.getall("X-data-parallel-rank") == [str(rank)]
        payload = await request.json()
        assert payload["cache_salt"] == "test"
        if not payload["stream"]:
            return web.json_response({"choices": [{"message": {"role": "assistant", "reasoning": "思考",
                                                               "tool_calls": calls}}]})
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        parts = [{"reasoning": "思"}, {"reasoning": "考", "reasoning_content": "考"},
                 {"tool_calls": calls},
                 {"tool_calls": [{"index": 1, "function": {"arguments": '"beta"}'}}]},
                 {"tool_calls": [{"index": 0, "function": {"arguments": '"alpha"}'}}]}]
        for delta in parts:
            event = json.dumps({"choices": [{"delta": delta}]}, ensure_ascii=False).encode()
            await response.write(b"data: " + event[:4])
            await response.write(event[4:] + b"\n\n")
        await response.write(b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
                             b'data: {"choices":[],"usage":{"completion_tokens":6}}\n\ndata: [DONE]\n\n')
        return response

    async def exercise():
        backend = web.Application()
        backend.router.add_get("/v1/models", models)
        backend.router.add_post("/v1/chat/completions", chat)
        async with TestServer(backend) as server, ClientSession(auto_decompress=False) as session:
            worker = Worker(**config["workers"][rank])
            worker.endpoint = str(server.make_url("")).rstrip("/")
            async with TestClient(TestServer(create_app(worker, session, config))) as proxy:
                info = await (await proxy.get("/model_info")).json()
                assert (info["tp_size"], info["dp_size"], info["model_id"]) == (tp, 1, config["model"])
                headers = {"X-DATA-PARALLEL-RANK": str(1 - rank), "X-SMG-Routing-Key": "test"}
                res = await proxy.post("/v1/chat/completions", json={"stream": False}, headers=headers)
                message = (await res.json())["choices"][0]["message"]
                assert message["reasoning"] == "思考" and message["tool_calls"] == calls
                assert ("reasoning_content" in message) == (tp == 8)
                assert assistant_history(message) == {"role": "assistant", "reasoning_content": "思考",
                                                      "tool_calls": calls}
                stream = await proxy.post("/v1/chat/completions", json={"stream": True}, headers=headers)
                lines = (await stream.text()).splitlines()
                first = json.loads(lines[0][6:])["choices"][0]["delta"]
                assert ("reasoning_content" in first) == (tp == 8)
                events = [json.loads(line[6:]) for line in lines if line.startswith("data: {")]
                assert events[-1]["usage"]["completion_tokens"] == 6
                merged = parallel_message(lines)
                assert merged["reasoning_content"] == "思考"
                assert [c["id"] for c in merged["tool_calls"]] == ["call-0", "call-1"]
                assert [json.loads(c["function"]["arguments"])["key"] for c in merged["tool_calls"]] == ["alpha", "beta"]

    asyncio.run(exercise())


def test_history_accepts_legacy_reasoning_without_duplication():
    legacy = {"role": "assistant", "content": "answer", "reasoning_content": "one"}
    assert assistant_history(legacy) == legacy
    assert assistant_history(legacy | {"reasoning": "one"}) == legacy


def test_tp8_metrics_and_sweep(tmp_path, monkeypatch):
    metrics = "\n".join(f'vllm:{key}{{model_name="v41",engine="{rank}"}} {rank + 1}'
                        for rank in [0, 1] for key in ["num_requests_running", "num_requests_waiting",
                                                      "kv_cache_usage_perc", "generation_tokens_total", "num_preemptions_total"])
    assert parse_metrics(metrics, 0) == dict(running=1, waiting=1, kv=1, tokens=1, preemptions=1)
    commands = []

    def record(command, check):
        commands.append(command)
        out = Path(command[2])
        out.mkdir()
        (out / "completion.json").write_text('{"measurement_complete":true,"drained":true}')

    monkeypatch.setattr(run_sweep.subprocess, "run", record)
    run_sweep.main(tmp_path / "sweep", "http://127.0.0.1:18005", dp_ranks=1)
    assert len(commands) == 9
    assert all(cmd[cmd.index("--dp-ranks") + 1] == "1" for cmd in commands)
