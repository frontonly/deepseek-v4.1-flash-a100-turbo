"""Each node has eight GPUs, served as TP4 x DP2 or TP8 x DP1."""
import json
from pathlib import Path


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text())
    tp = config.setdefault("tp_size", 4)
    workers = config["workers"]
    if type(tp) is not int or tp not in (4, 8):
        raise ValueError("Expected tp_size 4 or 8")
    if not workers or len({w["port"] for w in workers}) != len(workers):
        raise ValueError("Provide workers with distinct proxy ports")
    for worker in workers:
        if type(worker["rank"]) is not int or worker["rank"] not in range(8 // tp):
            raise ValueError(f"Invalid rank for TP{tp}: {worker['rank']}")
    return config
