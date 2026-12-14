"""Phase 5 queue, launched from the KuaiSearch root by run_phase5_rsi.sh."""

import argparse
import os
import random
import re
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from engine import DATA, Runtime
from evolve import build_plan, diagnose, evolve, sensitivity
from finalize import report
from gates import paired
from rsi_common import baseline, config, digest, locked_versions, read, save
from splits import split, verify_splits


def fingerprint(cfg):
    paths = [
        DATA / f"{name}.parquet"
        for name in (
            "recall_clean",
            "rank_clean",
            "agent_subset_train",
            "agent_subset_test_sessions",
            "items_enriched",
        )
    ]
    paths += [
        DATA / "agent_outputs/agent_item_evidence_train.parquet",
        Path("checkpoints/phase3/ple_tier4_full_best.pt"),
        Path("data/indices/faiss_bge_ft_ivf4096_flat.index"),
    ]
    for name in config(2)["models"].values():
        paths.extend(sorted(Path(name).glob("*.safetensors")))
    return dict(
        settings=cfg,
        phase2=config(2),
        phase3=config(3),
        phase4=config(4),
        files={str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in paths},
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
    )


def main(root, args):
    cfg = config("5_rsi")
    assert torch.cuda.device_count() == 1 and "V100" in torch.cuda.get_device_name(0)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    print(
        "Phase 5",
        root,
        torch.cuda.get_device_name(0),
        os.environ["CUDA_VISIBLE_DEVICES"],
    )
    manifest = fingerprint(cfg)
    if (root / "manifest.json").exists() and read(root / "manifest.json") != manifest:
        raise RuntimeError("Resume inputs changed. Use a new tag.")
    save(root / "manifest.json", manifest)
    s = root / "splits"
    if not (s / "audit.json").exists():
        if (root / "harness_v0.json").exists():
            raise RuntimeError("Missing split audit on resume")
        save(root / "status.json", dict(stage="splitting"))
        split(s, cfg, args.smoke)
    verify_splits(s, cfg, args.smoke)
    print("audit", read(s / "audit.json"))
    h = baseline()
    save(root / "harness_v0.json", h)
    save(root / "status.json", dict(stage="loading"))
    rt = Runtime(root, cfg)
    if (root / "locked.json").exists():
        return report(rt, locked_versions(root, cfg))
    queries = [
        q.strip()
        for name in ["evolve", "synthetic"]
        for q in pd.read_parquet(s / f"{name}.parquet")["query"]
    ]
    for name in ["guard", "evolve", "synthetic"]:
        save(root / "status.json", dict(stage="baseline", split=name))
        df = rt.score(h, name)
        print("H0", name, df.mean().to_dict())
        if name != "synthetic":
            assert df.S.count() and df.R50.count() and df.W.sum()
    if args.smoke:
        old = rt.score(h, "guard")
        new = rt.score(dict(h, w_bm25=0.40), "guard")
        print("paired", paired(new, old, old, 0, 0, 500))
        print(
            "proposals",
            build_plan(rt, "rrsi", 1, h, diagnose(rt.score(h, "evolve")), [], queries),
        )
        save(root / "status.json", dict(stage="smoke-passed"))
        return
    versions = {"static": h}
    for group in cfg["groups"]:
        versions[group] = evolve(rt, group, queries)
        save(root / group / "harness_best.json", versions[group])
        print("FROZEN", group, digest(versions[group]))
    save(root / "sensitivity.json", sensitivity(read(root / "rrsi/history.json")))
    save(root / "locked.json", versions)
    report(rt, versions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--tag", default="v2")
    args = parser.parse_args()
    if args.tag == "v1" or not re.fullmatch("[a-zA-Z0-9_-]+", args.tag):
        parser.error("invalid tag")
    root = Path("runs/phase5") / (("smoke-" if args.smoke else "full-") + args.tag)
    root.mkdir(exist_ok=True, parents=True)
    if (root / "status.json").exists() and read(root / "status.json")[
        "stage"
    ] == "complete":
        print("Already complete")
        sys.exit(0)
    try:
        main(root, args)
    except Exception:
        (root / "error.log").write_text(traceback.format_exc())
        status = root / "status.json"
        save(
            status,
            dict(stage="failed", previous=read(status) if status.exists() else {}),
        )
        print("FAILED at", root)
        raise
