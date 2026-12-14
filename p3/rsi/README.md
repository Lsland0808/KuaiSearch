# Phase 5 v2 offline RRSI-lite

Run from KuaiSearch on zgc-v100-2 using the Phase 0–4 environment and assets. The shell launcher locks the queue, restricts CUDA to the reserved V100 UUID and refuses a busy device.

    bash p3/scripts/run_phase5_rsi.sh --smoke --tag verify-v2
    tmux new-session -d -s project3-phase5-v2 'bash p3/scripts/run_phase5_rsi.sh --tag v2 >> logs/phase5-v2.log 2>&1'

Full runs require the original server files in `runs/phase5/full-v1/splits/` (audit and three query Parquets). Evolve 600 and Synthetic 200 are retained. Guard 3,000 excludes their users and sessions, the original Guard 500, training exposures and test IDs. Smoke uses fresh 50/80/20 subsets without v1 dependencies. Reusing tag v1 is forbidden.

Each group has 12 rounds, 5 candidates per round, and stops after 6 consecutive rounds without acceptance. The first six rounds allow pairs. Three Qwen slots are complemented by two seeded coverage slots. Invalid or duplicate outputs are replaced when possible. Only complete child versions are deduplicated within each group. The no-history groups use counts for mechanical coverage only. A depleted pool without a winner ends the search. Inspect `proposal_*.json` for raw model output and rejected slots, `history.json` for scored versions, and `coverage.json` for source counts, duplicate and refill rates, acceptance and distinct edited values per field divided by the menu size.

For CPU tests install numpy, pandas, pyyaml, duckdb and pyarrow, then use PYTHONPATH=p3/retrieval:p3/ranking:p3/agent:p3/eval .venv/bin/python p3/rsi/test_phase5.py.

Full output lives in runs/phase5/full-v2, ignored by Git. Read status.json and logs/phase5-v2.log. On interruption rerun the same command with identical revision, config and assets. A new tag creates a fresh queue. Keep data and raw trajectories on the server.

- splits/audit.json reports eligibility, class counts and ID digests. Only blocked IDs are read from the test subset before lock. Pretrained retrieval assets and item statistics are shared, so Guard is isolated from PLE fitting rows, not from all prior training signals.
- Qwen selects bounded structured edits from a menu, including prompt replacements. Diagnostics F2–F5 use proxy signals, not causal attribution. Per-group history.json includes rejections. Scores and executions are reused for identical versions. The six ablations run alongside naive and rrsi. A group may stop at H0.
- locked.json freezes all groups before final test execution. Cached requests, evidence, matrices, predictions and model artifacts are keyed by harness. Train evidence is reused for unchanged intent prompts. Identical full harnesses share retraining. The legacy Phase 4 router provides proxy grid estimates only. Ignore any post-hoc recommended threshold in its raw report.
- phase5_rsi_summary.md, results.json, evolution_curve.json, sensitivity.json and tier5_bootstrap.json are written locally. Timing is batch throughput, not online latency. No automatic Git push of experiment data.
