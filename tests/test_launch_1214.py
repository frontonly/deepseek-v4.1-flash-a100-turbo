import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
IMAGE = "lazymio/vllm-backport@sha256:2d190ca12fdf75509184f700a76e433b826d9e67fcc356f9b2c39d29b967d6b1"
ALIAS = "deepseek-ai/DeepSeek-V4.1-Flash"


def option(argv, name):
    return argv[argv.index(name) + 1]


def test_preview_and_legacy_argv(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_DSV41_SM80_TRITON", "1")
    monkeypatch.setenv("HF_TOKEN", "never-print-this")
    raw = subprocess.check_output([sys.executable, ROOT / "launch_1214.py", "--dry-run"], text=True)
    assert "never-print-this" not in raw
    argv = json.loads(raw)
    assert option(argv, "-p") == "127.0.0.1:18005:8083"
    assert "--entrypoint" not in argv
    args = argv[argv.index(IMAGE) + 1:]
    assert args[0] == "/models/DeepSeek-V4.1-Flash-1214"
    assert "serve" not in args and "vllm" not in args
    assert option(args, "--served-model-name") == ALIAS
    assert option(args, "--tensor-parallel-size") == "8"
    assert option(args, "--max-num-batched-tokens") == "16384"
    assert option(args, "--gpu-memory-utilization") == "0.90"
    assert json.loads(option(args, "--engram-config")) == {"cpu_offload": True}
    assert json.loads(option(args, "--compilation-config")) == {
        "cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": [6, 12, 24, 48, 96, 192, 384],
        "max_cudagraph_capture_size": 384}
    assert json.loads(option(args, "--speculative-config")) == {
        "method": "dspark", "num_speculative_tokens": 5, "use_local_argmax_reduction": True}
    for flag in ["--tokenizer-mode", "--tool-call-parser", "--reasoning-parser"]:
        assert option(args, flag) == "deepseek_v41"
    assert {"--enable-auto-tool-choice", "--enable-prefix-caching", "--enable-prompt-tokens-details"} <= set(args)
    for excluded in ["--kv-cache-dtype", "--attention-", "--data-parallel", "--enable-expert-parallel",
                     "--all2all", "eplb", "--hf-overrides", "VLLM_DSV41_", "VLLM_SM80_", "VLLM_FUSED_",
                     "VLLM_AMPERE_", "VLLM_INDEXER_", "VLLM_ENABLE_CUDA_COMPATIBILITY"]:
        assert excluded not in raw

    (tmp_path / "config.json").write_text("{}")
    old = json.loads(subprocess.check_output([sys.executable, ROOT / "launch.py", tmp_path, "--dry-run"]))
    old_args = json.loads((ROOT / "config/serve.json").read_text())[1:]
    old_args[old_args.index("--gpu-memory-utilization") + 1] = "0.9"
    assert old[old.index("deepseek-v41-sm80:local") + 1:] == old_args
    assert option(old, "-p") == "8083:8083"
    assert option(old, "--tensor-parallel-size") == "4" and option(old, "--data-parallel-size") == "2"
    assert option(old, "--kv-cache-dtype") == "fp8_ds_mla" and "--enable-expert-parallel" in old
    assert option(old, "--name") != option(argv, "--name")

    def volumes(cmd):
        return {s.split(",")[1] for s in cmd if s.startswith("type=volume,")}

    assert len(volumes(argv)) == 2 and not volumes(argv) & volumes(old)


def test_published_snapshot_identity():
    data = json.loads((ROOT / "config/1214-manifest.json").read_bytes())
    assert data["modelscope_revision"] == "75a579cd8e242398f328cdafa8b696b67d64d56e"
    assert data["huggingface_revision"] == "1589ebaad349c28fa53ee02584ff0b48c1728522"
    files = data["files"]
    shards = {f"model-{i:05d}-of-00048.safetensors" for i in range(1, 49)}
    assert set(files) == shards | {"config.json", "model.safetensors.index.json", "tokenizer.json",
                                   "tokenizer_config.json", "chat_template.jinja"}
    assert sum(files[s]["size"] for s in shards) == 510296712944
    assert files["model.safetensors.index.json"]["sha256"] == "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e"


@pytest.fixture
def snapshot(tmp_path):
    """Use tiny known files and a recording Docker stand-in, never a real engine."""
    model = tmp_path / "weights 1214"
    model.mkdir()
    config = tmp_path / "config"
    config.mkdir()
    script = shutil.copy(ROOT / "launch_1214.py", tmp_path)
    shutil.copy(ROOT / "config/serve-1214.json", config)
    files = {}
    for name in ["config.json", "model.safetensors.index.json", "model-1.safetensors", "model-2.safetensors"]:
        payload = name.encode()
        (model / name).write_bytes(payload)
        files[name] = {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    (config / "1214-manifest.json").write_text(json.dumps({"files": files}))
    docker = tmp_path / "docker"
    docker.write_text(f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
    docker.chmod(0o700)

    def run(*args, fail=False):
        result = subprocess.run([sys.executable, script, model, *args], text=True, capture_output=True,
                                env={**os.environ, "PATH": str(tmp_path), "XDG_CACHE_HOME": str(tmp_path / "cache")})
        assert result.returncode == (2 if fail else 0), result
        if fail:
            assert not result.stdout
        return result

    return model, run


def test_verified_snapshot_matches_docker_argv_and_expires_on_change(snapshot):
    model, run = snapshot
    assert "--verify" in run(fail=True).stderr
    assert "Verified 4" in run("--verify").stdout
    options = ["--bind", "10.0.0.2", "--port", "19121", "--cuda-compat"]
    argv = json.loads(run("--dry-run", *options).stdout)
    assert json.loads(run(*options).stdout) == argv[1:]
    assert option(argv, "-p") == "10.0.0.2:19121:8083"
    assert "VLLM_ENABLE_CUDA_COMPATIBILITY=1" in argv
    assert f"type=bind,src={model},dst=/models/DeepSeek-V4.1-Flash-1214,readonly" in argv
    run("--port", "0", fail=True)
    run("--bind", "invalid", fail=True)
    shard = model / "model-1.safetensors"
    shard.write_bytes(b"x" * shard.stat().st_size)
    assert "--verify" in run(fail=True).stderr
    assert "SHA-256" in run("--verify", fail=True).stderr


@pytest.mark.parametrize("problem", ["empty", "missing", "extra", "small", "link", "extra_link", "wrong_index"])
def test_reject_bad_snapshot(snapshot, problem):
    model, run = snapshot
    shard = model / "model-1.safetensors"
    if problem == "empty":
        for file in model.iterdir():
            file.unlink()
    elif problem == "missing":
        (model / "config.json").unlink()
    elif problem == "extra":
        (model / "stale.safetensors").touch()
    elif problem == "small":
        shard.write_bytes(b"")
    elif problem == "link":
        external = shard.rename(model.parent / shard.name)
        shard.symlink_to(external)
    elif problem == "extra_link":
        (model / "generation_config.json").symlink_to(model.parent / "outside.json")
    else:
        index = model / "model.safetensors.index.json"
        index.write_bytes(b"x" * index.stat().st_size)
    run("--verify", fail=True)
    run("--dry-run", fail=True)
