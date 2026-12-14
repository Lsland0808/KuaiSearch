"""CPU-only configuration, versioning and holdout checks."""

import hashlib
import json
from pathlib import Path

import yaml
from schema import INTENT_SYSTEM_PROMPT, TURN_DECISION_SYSTEM_PROMPT


def config(n):
    return yaml.safe_load(Path(f"p3/configs/phase{n}.yaml").read_text())


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:20]


def save(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=lambda x: x.item(),
            allow_nan=False,
        )
    )
    tmp.replace(p)


def read(p):
    return json.loads(p.read_text())


def baseline():
    c = config(2)
    return dict(
        **c["agent"],
        w_bm25=c["retrieval"]["w_bm25"],
        rrf_k=c["retrieval"]["rrf_k"],
        intent="",
        planning="",
    )


def prompts(h):
    return (
        INTENT_SYSTEM_PROMPT + h["intent"],
        TURN_DECISION_SYSTEM_PROMPT + h["planning"],
    )


def locked_versions(root, cfg):
    lock = root / "locked.json"
    if not lock.is_file():
        raise PermissionError("Holdout is locked")
    versions = read(lock)
    if set(versions) != {"static", *cfg["groups"]} or versions["static"] != baseline():
        raise PermissionError("Incomplete version lock")
    for group in cfg["groups"]:
        best = root / group / "harness_best.json"
        if not best.is_file() or read(best) != versions[group]:
            raise PermissionError(f"Incorrect frozen version for {group}")
    return versions


def check_access(root, cfg, h, name):
    if name in ("test", "stress"):
        if h not in locked_versions(root, cfg).values():
            raise PermissionError("Unregistered holdout configuration")
    elif name not in ("evolve", "guard", "synthetic"):
        raise ValueError(f"Unknown split: {name}")
