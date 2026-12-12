"""Run the original phase entrypoints serially. Only publish named reports."""

import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time
import traceback

import yaml

STATE = Path(".state/v100")
REPORT = Path("p3/reports")
BRANCH = "codex/project3-v100-phase0-4"
P = "data/processed/"
I = "data/indices/"
A = P + "agent_outputs/"
FT = "models/bge-base-zh-kuaisearch-ft/"
PY = sys.executable

# Script, report names, local artifacts, optional CLI flags.
AGENT = [
    ("agent/run_b6_baselines", "b6a_workflow.json b6b_naive_react.json", []),
    (
        "agent/run_agentic_search",
        "ours_agentic_search.json",
        [A + "agent_test_candidates_4k.parquet"],
    ),
    (
        "agent/build_stress_set",
        "phase2_stress_test.json",
        [A + "stress_set_500.parquet"],
    ),
    (
        "agent/extract_intent_features",
        "",
        [A + f"agent_item_evidence_{x}.parquet" for x in ("train", "test")],
    ),
    (
        "agent/eval_tier2_llm_rank",
        "b7_tier2_llm_rank.json",
        [A + "tier2_llm_preds_test.npy"],
    ),
]
PHASES = [
    [
        (
            "scripts/01_check_gates",
            "phase0_gate_report.json phase0_gate_report.md",
            [
                P + x + ".parquet"
                for x in (
                    "items_enriched",
                    "rank_clean",
                    "recall_clean",
                    "agent_subset_train",
                    "agent_subset_test_rank",
                    "agent_subset_test_sessions",
                )
            ],
        ),
        (
            "scripts/02_build_index",
            "",
            [I + "bm25s_items", I + "item_id_map.npy"],
            "--skip-bge",
        ),
        (
            "scripts/02_build_index",
            "",
            [I + "faiss_bge_ivf4096_flat.index", I + "bge_base_fp16.npy"],
            "--skip-bm25",
        ),
        (
            "scripts/03_verify_g3_g4",
            "phase0_gate_report.json phase0_gate_report.md",
            [],
        ),
    ],
    [
        (
            "retrieval/eval_bm25",
            "b1_bm25.json",
            [I + "cache_bm25_test_top100.npy", I + "cache_bm25_test_scores.npy"],
        ),
        ("retrieval/train_bge", "", [FT + "config.json", FT + "model.safetensors"]),
        (
            "retrieval/eval_bge_and_rebuild",
            "b2_bge_ft.json",
            [
                I + "faiss_bge_ft_ivf4096_flat.index",
                I + "cache_bge_ft_test_top100.npy",
                I + "cache_bge_ft_test_scores.npy",
            ],
        ),
        ("retrieval/eval_hybrid", "b4_hybrid.json", []),
        ("retrieval/run_lcrec", "b3_lcrec.json", []),
        ("retrieval/eval_rewrite", "b5_rewrite.json", []),
        ("ranking/prepare_rank_features", "", [P + "rank_features/meta.json"]),
        ("ranking/train_fuxictr", "b8_din.json b9_dcnv2.json", []),
        ("ranking/train_multitask", "b10_esmm.json b10_ple.json", []),
        ("scripts/04_summarize_phase1", "phase1_summary.json phase1_summary.md", []),
    ],
    [
        *AGENT,
        ("scripts/05_summarize_phase2", "phase2_summary.md phase2_summary.json", []),
    ],
    [
        ("ranking/prepare_collab_features", "", [P + "collab_features/meta.json"]),
        (
            "ranking/train_collab_ranking",
            "phase3_fuxictr_collab.json",
            ["data/processed/collab_preds/dcnv2_tier3_ctr.npy"],
            "--family",
            "fuxictr",
        ),
        (
            "ranking/train_collab_ranking",
            "phase3_ple_collab.json",
            [P + "collab_preds/ple_tier4_full_ctr.npy"],
            "--family",
            "ple",
        ),
        ("eval/bootstrap_and_slices", "phase3_bootstrap_slices.json", []),
        ("scripts/06_summarize_phase3", "phase3_summary.json phase3_summary.md", []),
    ],
    [
        ("eval/complexity_router", "phase4_router_pareto.json pareto_curve.csv", []),
        ("eval/export_case_studies", "phase4_case_studies.md", []),
        ("scripts/07_summarize_final", "final_project_report.md", []),
    ],
]


def git(*args):
    return sp.check_output(["git", *args], text=True, timeout=90).strip()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def status(state, step):
    record = dict(
        time=time.strftime("%F %T %z"),
        state=state,
        step=step,
        push_pending=(STATE / "push_pending").exists(),
    )
    print(record, flush=True)
    atomic(Path(".state/status.json"), record)


def gpu():
    # Allow driver accounting to settle after the previous child exits.
    for attempt in range(3):
        try:
            check_idle()
            return
        except RuntimeError:
            if attempt == 2:
                raise
            time.sleep(2)


def check_idle():
    line = sp.check_output(
        [
            "nvidia-smi",
            "-i",
            "1",
            "--query-gpu=uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    uuid, mem, util = map(str.strip, line.split(","))
    require(
        uuid == os.environ["CUDA_VISIBLE_DEVICES"] and int(mem) < 64 and int(util) == 0,
        "GPU 1 busy or UUID changed: " + line,
    )


def finite(value):
    raise ValueError("Non-finite JSON number: " + value)


def validate(paths, step):
    for file in paths:
        p = Path(file)
        require(
            p.exists() and (any(p.iterdir()) if p.is_dir() else p.stat().st_size > 0),
            f"Missing/empty {p}",
        )
        if p.suffix == ".json":
            obj = json.loads(p.read_text(), parse_constant=finite)
            if p.name == "phase0_gate_report.json":
                require(obj["gate_g1"]["pass"], "G1 coverage")
                t = obj["tables"]
                require(
                    t["rank_lite_raw_rows"] - t["rank_clean_rows"]
                    == obj["gate_g2"]["purchase_without_click_anomalies"],
                    "G2 cleanup mismatch",
                )
                if "03_verify" in step:
                    require(
                        obj["gate_g3"]["pass"] and obj["gate_g4"]["pass"],
                        "G3/G4 failed",
                    )
        if p.suffix == ".parquet":
            import pyarrow.parquet as pq

            require(pq.read_metadata(p).num_rows > 0, "Empty table " + str(p))
        if p.suffix == ".npy":
            import numpy as np

            require(np.load(p, mmap_mode="r").size > 0, "Empty array " + str(p))


def run(name, cmd, outputs):
    marker = STATE / (name + ".done")
    if marker.exists() and name != "device_check":
        validate(outputs, name)
        print("validated", name)
        return
    if name.startswith(("phase", "smoke")):
        gpu()
    status("running", name)
    start = time.monotonic()
    log = Path("logs") / (name + ".log")
    with log.open("a") as stream:
        print(time.ctime(), cmd, file=stream, flush=True)
        sp.run(cmd, stdout=stream, stderr=sp.STDOUT, check=True)
    validate(outputs, name)
    atomic(
        marker,
        dict(
            seconds=round(time.monotonic() - start, 2), commit=git("rev-parse", "HEAD")
        ),
    )
    print("done", name, marker.read_text())


def push():
    pending = STATE / "push_pending"
    try:
        git("push", "origin", "HEAD:refs/heads/" + BRANCH)
    except (sp.CalledProcessError, sp.TimeoutExpired):
        pending.write_text(git("rev-parse", "HEAD"))
        print("Push pending. Kept local commit.")
    else:
        pending.unlink(missing_ok=True)


def publish(phase, files):
    require(
        git("branch", "--show-current") == BRANCH
        and not git("diff", "--cached", "--name-only"),
        "Branch changed or unrelated staged changes",
    )
    require(
        not git("diff", "--name-only", "--", ".", ":(exclude)p3/reports"),
        "Source changed",
    )
    names = sorted(set(map(str, files)))
    git("add", "--", *names)
    if git("diff", "--cached", "--name-only"):
        git(
            "commit",
            "-m",
            f"results: V100 Phase {phase} verified reports",
            "--",
            *names,
        )
        push()
    print("Phase", phase, "HEAD", git("rev-parse", "HEAD"))


def main():
    require(sys.argv[1:] in ([], ["--check"]), "Only --check is supported")
    require(git("branch", "--show-current") == BRANCH, "Unexpected branch")
    require(
        Path("external/FuxiCTR/model_zoo/DIN/src/DIN.py").is_file(), "Missing FuxiCTR"
    )
    require(not git("diff", "--cached", "--name-only"), "Staged changes")
    require(
        not git("diff", "--name-only", "--", ".", ":(exclude)p3/reports"),
        "Dirty source",
    )
    require(shutil.disk_usage(".").free > 150 * 1024**3, "Insufficient free space")
    for i, phase in enumerate(PHASES):
        require(Path(f"p3/configs/phase{i}.yaml").is_file(), "Missing config")
        for script, *_ in phase:
            require(Path("p3/" + script + ".py").is_file(), script)
    gpu()
    run(
        "device_check",
        [
            PY,
            "-c",
            "import torch,faiss,duckdb,bm25s,jieba,pyarrow,torch_rechub,transformers; assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(7,0); print(torch.cuda.get_device_name())",
        ],
        [],
    )
    if sys.argv[1:] == ["--check"]:
        return
    if (STATE / "push_pending").exists():
        push()
    rev = git("rev-parse", "HEAD")
    remote = git("ls-remote", "origin", "refs/heads/" + BRANCH).split()[0]
    require(
        remote == rev
        or (
            (STATE / "push_pending").exists()
            and sp.call(["git", "merge-base", "--is-ancestor", remote, rev]) == 0
        ),
        "Git divergence",
    )
    base = STATE / "base"
    if not base.exists():
        base.write_text(rev)
    require(
        not git(
            "diff",
            "--name-only",
            base.read_text(),
            "HEAD",
            "--",
            "p3",
            ":(exclude)p3/reports",
        ),
        "Source changed since initial launch. Review prior state.",
    )
    status("preparing", "download and verify assets")
    # An initial detached prefetch may already be writing .part files.
    while sp.call(["tmux", "has-session", "-t", "=p3-assets"], stderr=sp.DEVNULL) == 0:
        time.sleep(60)
    run(
        "assets",
        [PY, "p3/scripts/prepare_assets.py"],
        [f"data/raw/{n}_lite/train.jsonl" for n in ("users", "rank", "items", "recall")]
        + [
            "models/bge-base-zh-v1.5/pytorch_model.bin",
            "models/mt5-base/pytorch_model.bin",
            "models/Qwen2.5-7B-Instruct/model.safetensors.index.json",
        ]
        + [
            f"models/Qwen2.5-7B-Instruct/model-{i:05d}-of-00004.safetensors"
            for i in range(1, 5)
        ],
    )
    gpu()
    for i, phase in enumerate(PHASES):
        cfg = f"p3/configs/phase{i}.yaml"
        if i == 2:
            smoke = STATE / "smoke.yaml"
            settings = yaml.safe_load(Path(cfg).read_text())
            settings["paths"].update(
                agent_out_dir=str(STATE / "smoke_agent"),
                reports_dir=str(STATE / "smoke_reports"),
            )
            smoke.write_text(yaml.safe_dump(settings))
            for script, *_ in AGENT:
                run(
                    "smoke_" + Path(script).name,
                    [
                        PY,
                        "p3/" + script + ".py",
                        "--config",
                        str(smoke),
                        "--smoke",
                        "20",
                    ],
                    [],
                )
        reports = []
        for j, (script, files, local, *args) in enumerate(phase):
            name = f"phase{i}_{j:02d}_" + Path(script).name
            paths = [REPORT / f for f in files.split()]
            run(
                name,
                [PY, "p3/" + script + ".py", "--config", cfg, *args],
                paths + local,
            )
            reports.extend(paths)
        timing = REPORT / f"phase{i}_v100_run.json"
        if not timing.exists():
            entries = sorted(STATE.glob(f"phase{i}_*.done"))
            if i == 2:
                entries += sorted(STATE.glob("smoke_*.done"))
            atomic(
                timing,
                dict(
                    source=base.read_text(),
                    device="Tesla V100 32GB",
                    training="FP32",
                    inference="FP16",
                    steps={x.stem: json.loads(x.read_text()) for x in entries},
                ),
            )
        publish(i, reports + [timing])
    if (STATE / "push_pending").exists():
        push()
    durations = {
        f.stem: json.loads(f.read_text())["seconds"] for f in STATE.glob("*.done")
    }
    atomic(
        STATE / "summary.json",
        dict(
            head=git("rev-parse", "HEAD"),
            steps=durations,
            step_seconds=sum(durations.values()),
        ),
    )


if __name__ == "__main__":
    try:
        status("running", "preflight")
        main()
        status("checked" if "--check" in sys.argv else "completed", "end")
    except BaseException:
        traceback.print_exc()
        status("failed", json.loads(Path(".state/status.json").read_text())["step"])
        raise
