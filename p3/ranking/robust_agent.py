"""Session sampling and Phase 2 agent replay for Phase 3-3C."""

import gc, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch, yaml
from robust_features import pick
from unified_rerank import S, D, E, K, check, save

PHASE2 = yaml.safe_load(Path("p3/configs/phase2.yaml").read_text())
FIELDS = ["user_id", S, "query", "query_complexity"]


def whole_sessions(cut, out, smoke):
    import duckdb

    path = out / "complete.parquet"
    if not path.exists():
        con = duckdb.connect()
        con.execute("SET threads=6")
        con.execute(
            "CREATE VIEW train AS SELECT * FROM read_parquet('data/processed/rank_clean.parquet') WHERE split='train'"
        )
        req = con.execute(
            """SELECT session_id, min(time_index) AS t, max(time_index) AS tmax,
  min(query_complexity) AS query_complexity,min(user_activity) AS user_activity,count(*) AS n
  FROM train GROUP BY session_id ORDER BY session_id"""
        ).df()
        check((req.t == req.tmax).all(), "session crosses time")
        keep = pd.concat(
            [
                pick(req[req.t <= cut], 45 if smoke else 36000),
                pick(req[req.t > cut], 45 if smoke else 4000),
            ]
        )
        con.register("selected", keep[[S]])
        con.execute(
            f"COPY (SELECT t.* FROM train t JOIN selected USING(session_id) ORDER BY t.time_index,t.session_id,t.target_item_id) TO '{path}.tmp' (FORMAT PARQUET)"
        )
        con.close()
        df = pd.read_parquet(str(path) + ".tmp", columns=K)
        check(
            df.groupby(S)
            .size()
            .sort_index()
            .equals(keep.set_index(S).n.sort_index().astype("int64"))
            or np.array_equal(
                df.groupby(S).size().sort_index(), keep.set_index(S).n.sort_index()
            ),
            "incomplete session",
        )
        check(not df.duplicated(K).any(), "duplicate full requests")
        Path(str(path) + ".tmp").replace(path)
    return pd.read_parquet(path)


class Generator:
    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = PHASE2["models"]["llm_model"]
        self.tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = (
            AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16)
            .to("cuda:0")
            .eval()
        )
        self.batch = 48

    def __call__(
        self, model_path, messages, batch_size, max_input_len, max_new_tokens, tag
    ):
        from llm_batch import generate_loaded

        for size in [48, 32, 16, 8, 4, 1]:
            if size > self.batch:
                continue
            self.batch = size
            try:
                return generate_loaded(
                    self.model,
                    self.tok,
                    "cuda:0",
                    messages,
                    size,
                    max_input_len,
                    max_new_tokens,
                    tag,
                )
            except RuntimeError as e:
                if "out of memory" not in str(e).lower() or size == 1:
                    raise
                print("Qwen OOM", size)
            gc.collect()
            torch.cuda.empty_cache()


def generate_sessions(req, out, backend, status):
    from run_agentic_search import run_ours_engine

    parts = []
    worker = None
    for k in range(0, len(req), 500):
        f = req.iloc[k : k + 500].reset_index(drop=True)
        path = out / f"part-{k:06}.parquet"
        if not path.exists():
            if worker is None:
                worker = Generator()
            start = time.monotonic()
            ans = run_ours_engine(
                f["query"].fillna("").tolist(),
                f.query_complexity.tolist(),
                PHASE2,
                backend,
                tag_prefix=f"agent-{k}",
                generate=worker,
            )
            tmp = f.assign(
                intent_json=[json.dumps(i, ensure_ascii=False) for i in ans["intents"]],
                parse_ok=ans["parse_oks"],
                tool_turns=ans["turns_used"],
                relax_level=ans["relax_levels"],
                in_tokens=ans["tot_in"],
                out_tokens=ans["tot_out"],
                seconds=(time.monotonic() - start) / len(f),
                batch=worker.batch,
            )
            tmp.to_parquet(path.with_suffix(".tmp"), index=False)
            path.with_suffix(".tmp").replace(path)
        part = pd.read_parquet(path)
        check(part[S].tolist() == f[S].tolist(), "invalid cached session IDs")
        parts.append(part)
        left = len(req) - k - len(f)
        status(
            "agent",
            requests=len(req) - left,
            total=len(req),
            eta_seconds=round(left * part.seconds.mean()),
        )
    return pd.concat(parts, ignore_index=True)


def prepare(out, old, cut, smoke, status):
    from tools import CatalogBackend
    from extract_intent_features import extract_split

    full = whole_sessions(cut, out, smoke)
    if smoke:
        # Exercise real planning on both sides of the timestamp boundary.
        old = pd.concat(
            [
                g.sort_values("query_complexity").head(2)
                for _, g in old.groupby(old.time_index <= cut)
            ]
        )
    req = pd.concat([old[FIELDS], full[FIELDS]], ignore_index=True).drop_duplicates()
    check(req[S].is_unique and req.user_id.notna().all(), "conflicting requests")
    if not smoke:
        check(old[S].nunique() == 35003, "old request count")
    status("catalog", total=len(req))
    backend = CatalogBackend(PHASE2)
    both = generate_sessions(req, out, backend, status)
    gc.collect()
    torch.cuda.empty_cache()
    check(
        both.tool_turns.between(1, 3).all() and both.in_tokens.gt(0).all(),
        "invalid Qwen output",
    )
    if smoke:
        check(both.tool_turns.max() > 1, "no multi-turn example")
    # Phase 2 does not change the initial schema in subsequent turns.
    # Holding it fixed isolates the effect of the two behavior fields.
    multi = out / "multi.parquet"
    both.to_parquet(multi, index=False)
    status("item_evidence")
    for label, frame in [("original", old), ("complete", full)]:
        path = out / f"{label}.parquet"
        if label == "original":
            frame.to_parquet(path, index=False)
        if not (out / f"{label}.ready").exists():
            extract_split(
                label, path, PHASE2, backend, out, reuse_test_candidates=multi
            )
            (out / f"{label}.ready").touch()

    def diag(x):
        return dict(
            sessions=len(x),
            turns=x.tool_turns.mean(),
            relax_rate=(x.relax_level > 0).mean(),
            parse_rate=x.parse_ok.mean(),
            tokens=int((x.in_tokens + x.out_tokens).sum()),
            distribution=x.tool_turns.value_counts().to_dict(),
        )

    report = dict(
        generated=diag(both),
        seconds=both.seconds.sum(),
        test=diag(pd.read_parquet(E / "agent_test_candidates_4k.parquet")),
    )
    for name, frame in [("original", old), ("complete", full)]:
        for val, g in frame.groupby(frame.time_index > cut):
            report[name + ("_val" if val else "_train")] = dict(
                rows=len(g),
                mixed=int((g.groupby(S).is_clicked.nunique() == 2).sum()),
                **diag(both[both[S].isin(g[S])]),
            )
    save(out / "agent_alignment.json", report)
    return old, full
