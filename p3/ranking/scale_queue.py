"""Phase 3-4. One locked queue per checkout."""

import argparse, hashlib, subprocess, shutil, traceback, time
from pathlib import Path
import torch
from scale_data import PREV, MULTI, build, encode, LIMITS
from scale_loss import choose, guard, OBJECTIVES
from scale_train import Trainer
from scale_report import report
from robust_queue import hash_files, read, SEEDS
from unified_rerank import CFG, D, save, input_digest, check


def space(gb=50):
    check(shutil.disk_usage(".").free > gb * 2**30, "storage reserve")


def manifest():
    prev = read(PREV / "manifest.json")
    check(
        (PREV / "COMPLETE").exists() and prev["revision"].startswith("2ce1fc5"),
        "previous run",
    )
    inputs = input_digest()
    check(prev["inputs"] == inputs, "inputs changed")
    assets = [Path(CFG["models"]["bge_ft_model"]), D.parent / "indices"]
    meta = [
        (str(p), p.stat().st_size, p.stat().st_mtime_ns)
        for a in assets
        for p in sorted(a.rglob("*"))
        if p.is_file() and ".cache" not in p.parts
    ]
    return dict(
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        inputs=inputs,
        extra=hash_files(
            [
                MULTI,
                PREV / "agent_item_evidence_original.parquet",
                D / "rank_clean.parquet",
                D / "users_clean.parquet",
            ]
        ),
        assets=hashlib.sha256(repr(meta).encode()).hexdigest(),
        cfg=CFG,
        seeds=SEEDS,
        limits=LIMITS,
        weight=0.2,
        objectives=OBJECTIVES,
    )


def run(out, smoke, resume, record):
    out.mkdir(exist_ok=True, parents=True)
    file = out / "manifest.json"
    guard(read(file) if file.exists() else None, record, resume)
    if (out / "COMPLETE").exists():
        return
    save(file, record)
    seeds = SEEDS[:1] if smoke else SEEDS
    tasks = {}
    scores = {}
    jobs = {}
    total = 20 * len(seeds)

    def status(stage, **kwargs):
        info = dict(
            stage=stage,
            revision=record["revision"],
            completed=list(jobs),
            total_models=total,
            **kwargs,
        )
        save(out / "status.json", info)
        print(stage, len(jobs), kwargs, flush=True)
        if stage != "failed":
            space()

    try:
        status("preflight")
        space(50 if smoke else 90)
        data, counts, test, r = build(out, smoke, status)

        def train(label, i, obj, v):
            for seed in seeds:
                path = out / f"{label}-{seed}"
                path.mkdir(exist_ok=True)
                status(
                    "training",
                    task=path.name,
                    rows=counts[i],
                    objective=OBJECTIVES[obj],
                )
                k = (label, seed)
                if (path / "validation.json").exists():
                    scores[k] = read(path / "validation.json")
                else:
                    scores[k] = Trainer(encoded, v, seed).fit(
                        path, seed, obj, smoke, status
                    )
                check((path / f"best{scores[k]['epoch']}.pt").exists(), "checkpoint")
                tasks[k] = path
                jobs[path.name] = (i, obj, v, seed)
                # Estimate remaining work using observed per-row time at the current scale.
                remaining = (sum(counts) * 2 + 12 * counts[-1]) * len(seeds) - sum(
                    counts[x[0]] for x in jobs.values()
                )
                status(
                    "trained",
                    task=path.name,
                    eta_seconds=remaining * scores[k]["seconds"] / counts[i],
                )

        def alias(dst, src):
            for seed in seeds:
                tasks[dst, seed] = tasks[src, seed]
                scores[dst, seed] = scores[src, seed]

        for i in range(4):
            status("encode", scale=i)
            encoded = encode(data, counts, test, i)
            for v in range(2):
                train(f"D{2*i+v}", i, 0, v)
        alias("E0", "D6")
        alias("E1", "D7")
        for j in range(2, 8):
            train(f"E{j}", 3, j // 2, j % 2)
        winner = choose(scores, seeds)
        frozen = out / "selected_objective.json"
        if frozen.exists():
            check(read(frozen) == winner, "selection drift")
        save(frozen, winner)
        obj = winner["index"]
        status("frozen", winner=winner["winner"])
        alias("F0", f"E{2*obj}")
        alias("F1", f"E{2*obj+1}")
        for j in range(2, 8):
            train(f"F{j}", 3, obj, j)
        check(len(jobs) == total, "incomplete queue")
        for name, (scale, _, v, seed) in jobs.items():
            path = out / name
            if (path / "timing.json").exists() and (path / "pred.npy").exists():
                continue
            if scale != i:
                encoded = encode(data, counts, test, scale)
                i = scale
            status("test", task=name)
            Trainer(encoded, v, seed).replay(path)
        status("analysis")
        report(out, r, tasks, seeds, obj, smoke)
        status("complete")
        (out / "COMPLETE").touch()
    except Exception:
        status("failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    check(torch.cuda.is_available(), "CUDA required")
    root = Path("runs/phase3_4")
    meta = manifest()
    run(root / "smoke-v1", True, args.resume, meta)
    print("SMOKE PASSED", time.ctime())
    if args.all:
        run(root / "full-v1", False, args.resume, meta)
