"""Run the unmodified v0.14.4 SM80 image on eight GPUs with the 1214 snapshot."""
import argparse
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


CONFIG = Path(__file__).resolve().parent / "config"
NAME = "dsv41-1214-tp8-0144"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_snapshot(model: Path, verify: bool) -> None:
    manifest = (CONFIG / "1214-manifest.json").read_bytes()
    files = json.loads(manifest)["files"]
    if not model.is_dir():
        raise ValueError(f"Expected a local 1214 snapshot directory: {model}")
    shards = {name for name in files if name.endswith(".safetensors")}
    if {path.name for path in model.glob("*.safetensors")} != shards:
        raise ValueError(f"Expected exactly the {len(shards)} published 1214 shards in {model}")

    # The Docker bind mount must work without the host's model cache.
    for path in model.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Expected a self-contained snapshot, found a link: {path}")

    def fingerprints() -> dict:
        result = {}
        for name, expected in files.items():
            path = model / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a regular file, not a link: {path}")
            stat = path.stat()
            if stat.st_size != expected["size"]:
                raise ValueError(f"Wrong 1214 file size: {path}")
            result[name] = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
        return result

    before = fingerprints()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    key = hashlib.sha256(os.fsencode(model) + manifest).hexdigest()
    receipt = cache / "dsv41-1214" / f"{key}.json"
    record = json.dumps(before, sort_keys=True)
    if not verify and (not receipt.is_file() or receipt.read_text() != record):
        raise ValueError("New or changed snapshot. Run launch_1214.py MODEL --verify first.")
    for name, expected in files.items():
        if verify or name not in shards:
            if verify:
                print(f"Checking {name}", file=sys.stderr, flush=True)
            if sha256(model / name) != expected["sha256"]:
                raise ValueError(f"Wrong 1214 SHA-256: {name}")
    if verify:
        if fingerprints() != before:
            raise ValueError("Snapshot changed during verification. Verify again.")
        receipt.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=receipt.parent, delete=False) as stream:
            stream.write(record)
        Path(stream.name).replace(receipt)
        print(f"Verified {len(files)} files for DeepSeek-V4.1-Flash-1214")


def docker_command(model: Path, bind: ipaddress.IPv4Address, port: int, cuda_compat: bool) -> list[str]:
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    if any(c in str(model) for c in ',"\r\n'):
        raise ValueError("Docker mount paths cannot contain commas, quotes or line breaks")
    profile = json.loads((CONFIG / "serve-1214.json").read_text())
    args = profile["args"]
    container_port = args[args.index("--port") + 1]
    command = [
        "docker", "run", "-d", "--init", "--name", NAME, "--gpus", "all",
        "--ipc=private", "--shm-size=512g", "--ulimit", "memlock=-1", "--stop-timeout=660",
        "-p", f"{bind}:{port}:{container_port}",
        "--mount", f"type=bind,src={model},dst={args[0]},readonly",
        "--mount", f"type=volume,src={NAME}-runtime,dst=/workspace",
        "--mount", f"type=volume,src={NAME}-cache,dst=/root/.cache",
    ]
    for key, value in profile["environment"].items():
        command.extend(["--env", f"{key}={value}"])
    if cuda_compat:
        command.extend(["--env", "VLLM_ENABLE_CUDA_COMPATIBILITY=1"])
    # The published image already runs "vllm serve".
    return [*command, profile["image"], *args]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", type=Path, help="Self-contained 1214 snapshot directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Hash every file once and exit without Docker")
    mode.add_argument("--dry-run", action="store_true", help="Print argv only. Omit MODEL to preview the example path")
    parser.add_argument("--bind", type=ipaddress.IPv4Address, default="127.0.0.1", help="Host IPv4 address")
    parser.add_argument("--port", type=int, default=18005)
    parser.add_argument("--cuda-compat", action="store_true", help="Enable CUDA forward compatibility in the image")
    args = parser.parse_args()
    try:
        if args.model is None:
            if not args.dry_run:
                parser.error("MODEL is required unless previewing the example command")
            model = Path("/data/models/DeepSeek-V4.1-Flash-1214")
            print("Example only. No snapshot checked.", file=sys.stderr)
        else:
            model = args.model.resolve(strict=True)
            check_snapshot(model, args.verify)
            if args.verify:
                return
        command = docker_command(model, args.bind, args.port, args.cuda_compat)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(command, indent=2))
    else:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
