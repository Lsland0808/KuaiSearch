"""Single-GPU adapters for Phase 2 execution and Phase 3 frozen scoring."""

import json, time, hashlib, sys, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM
import run_agentic_search as engine
import extract_intent_features as features
import train_collab_ranking as rank
from tools import CatalogBackend
from bootstrap_and_slices import precompute_session_stats
from schema import INTENT_SYSTEM_PROMPT, TURN_DECISION_SYSTEM_PROMPT
from splits import DATA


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


def link(src, dst):
    if not dst.exists():
        dst.symlink_to(src.resolve(strict=True))
    assert dst.samefile(src)


def execute(script, cfg, d):
    path = d / (Path(script).stem + ".yaml")
    path.write_text(yaml.safe_dump(cfg))
    subprocess.run(
        [sys.executable, "p3/" + script + ".py", "--config", str(path)], check=True
    )


def prepare(d, rows, train_ev):
    d.mkdir(exist_ok=True, parents=True)
    for name in ["items_enriched", "users_clean", "agent_subset_train"]:
        link(DATA / (name + ".parquet"), d / (name + ".parquet"))
    link(rows, d / "agent_subset_test_rank.parquet")
    if train_ev.parent != d:
        link(train_ev, d / "agent_item_evidence_train.parquet")
    cfg = config(3)
    for key in [
        "processed_dir",
        "agent_out_dir",
        "reports_dir",
        "collab_pred_dir",
        "checkpoints_dir",
    ]:
        cfg["paths"][key] = str(d)
    cfg["paths"]["collab_feat_dir"] = str(d / "mat")
    if not (d / "mat/meta.json").exists():
        execute("ranking/prepare_collab_features", cfg, d)
    return cfg


def frozen(d):
    f = d / "mat"
    meta = read(f / "meta.json")
    for key in ["sparse", "dense", "session_id"]:
        a = np.load(f / f"train/{key}.npy")
        b = np.load(DATA / f"collab_features/train/{key}.npy")
        assert np.allclose(a, b, atol=1e-5), key
    te = rank.load_split(f, "test")
    sp, si, dn, di = rank.select_columns(meta, "tier4_full")
    feats = [
        rank.SparseFeature(c, vocab_size=meta["vocab_sizes"][c], embed_dim=16)
        for c in sp
    ]
    feats.extend(rank.DenseFeature(c) for c in dn)
    model = rank.PLE(
        features=feats,
        task_types=["classification"] * 2,
        n_level=2,
        n_expert_specific=2,
        n_expert_shared=2,
        expert_params={"dims": [128, 64], "dropout": 0.1},
        tower_params_list=[{"dims": [64, 32], "dropout": 0.1}] * 2,
    )
    model.load_state_dict(
        torch.load(
            "checkpoints/phase3/ple_tier4_full_best.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    model.eval()
    predictions = []
    with torch.inference_mode():
        for i in range(0, len(te["session_id"]), 2048):
            x = {
                c: torch.from_numpy(te["sparse"][i : i + 2048, j]).long()
                for c, j in zip(sp, si)
            }
            x.update(
                {
                    c: torch.from_numpy(te["dense"][i : i + 2048, j]).float()
                    for c, j in zip(dn, di)
                }
            )
            predictions.extend(model(x)[:, 0].numpy().tolist())
    pred = np.asarray(predictions)
    np.save(d / "frozen.npy", pred)
    return stats(te, pred)


def stats(te, pred):
    sid = te["session_id"]
    g, w, nd, v, _ = precompute_session_stats(te["y_click"], pred, sid)
    return pd.DataFrame(dict(G=g, W=w, N=nd, V=v), index=np.unique(sid))


class Runtime:
    def __init__(self, root, cfg):
        self.root = root
        self.conf = cfg
        self.c = config(2)
        self.c["llm"]["batch_size"] = cfg["batch_size"]
        self.backend = CatalogBackend(self.c)
        m = self.c["models"]["llm_model"]
        self.tok = AutoTokenizer.from_pretrained(m, padding_side="left")
        self.model = (
            AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.float16)
            .cuda()
            .eval()
        )
        self.model.generation_config.temperature = 1.0
        self.model.generation_config.top_p = 1.0
        self.model.generation_config.top_k = 50
        engine.batch_generate_dual_gpu = features.batch_generate_dual_gpu = (
            self.generate
        )
        self.generate(m, [[dict(role="user", content="测试")]], 1, 768, 4, "warmup")
        self.backend.batch_hybrid_search(["测试"], top_k=100)

    @torch.inference_mode()
    def generate(self, model, messages, batch_size, max_input_len, max_new_tokens, tag):
        t = time.monotonic()
        outputs, ins, outs = [], [], []
        for i in range(0, len(messages), batch_size):
            prompts = [
                self.tok.apply_chat_template(
                    m, tokenize=False, add_generation_prompt=True
                )
                for m in messages[i : i + batch_size]
            ]
            enc = self.tok(
                prompts,
                padding=True,
                truncation=True,
                max_length=max_input_len,
                return_tensors="pt",
            ).to("cuda")
            ids = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
            )[:, enc.input_ids.shape[1] :]
            outputs.extend(
                s.strip() for s in self.tok.batch_decode(ids, skip_special_tokens=True)
            )
            ins.extend(enc.attention_mask.sum(1).tolist())
            outs.extend((ids != self.tok.pad_token_id).sum(1).tolist())
            if i % (batch_size * 5) == 0 or len(outputs) == len(messages):
                print(
                    tag,
                    len(outputs),
                    "/",
                    len(messages),
                    round(time.monotonic() - t, 1),
                    "s",
                )
        return outputs, ins, outs, time.monotonic() - t

    def apply(self, h):
        engine.INTENT_SYSTEM_PROMPT, engine.TURN_DECISION_SYSTEM_PROMPT = prompts(h)
        features.INTENT_SYSTEM_PROMPT = engine.INTENT_SYSTEM_PROMPT
        self.c["agent"].update({k: h[k] for k in self.c["agent"]})
        self.c["retrieval"].update(
            w_bm25=h["w_bm25"], w_bge=1 - h["w_bm25"], rrf_k=h["rrf_k"]
        )

    def search(self, h, name, df):
        d = self.root / "cache" / digest(h) / name
        d.mkdir(parents=True, exist_ok=True)
        p = d / "requests.parquet"
        if p.exists():
            cached = pd.read_parquet(p)
            assert cached.session_id.tolist() == df.session_id.tolist()
            return cached
        self.apply(h)
        print("search", name, h)
        t = time.monotonic()
        run = engine.run_ours_engine(
            df["query"].fillna("").tolist(),
            df.query_complexity.tolist(),
            self.c,
            self.backend,
            tag_prefix=name,
        )
        ms = (time.monotonic() - t) * 1000 / len(df)
        res = pd.DataFrame(
            dict(
                session_id=df.session_id.to_numpy(),
                intent_json=list(map(json.dumps, run["intents"])),
                tool_turns=run["turns_used"],
                relax_level=run["relax_levels"],
                parse_ok=run["parse_oks"],
                candidate_item_ids=run["final_preds"],
                in_tokens=run["tot_in"],
                out_tokens=run["tot_out"],
                ms=ms,
            )
        )
        res.to_parquet(d / "pending.parquet", index=False)
        (d / "pending.parquet").replace(p)
        return res

    def score(self, h, name):
        d = self.root / "cache" / digest(h) / name
        if (d / "metrics.parquet").exists():
            return pd.read_parquet(d / "metrics.parquet")
        if name in ("test", "stress"):
            assert (self.root / "locked.json").exists()
        if name == "stress":
            df = pd.read_parquet(DATA / "agent_outputs/stress_set_500.parquet").rename(
                columns={"stress_query": "query"}
            )
            df["query_complexity"] = "complex_multi_constraint"
            refs = [
                dict(
                    budget_min=r.gt_budget_min,
                    budget_max=r.gt_budget_max,
                    must_brands=[r.gt_brand] if r.gt_brand else [],
                    target_category=r.gt_category or "",
                    must_attrs=[],
                    soft_prefs=[],
                )
                for r in df.itertuples()
            ]
            pos = list(map(set, df.pos_item_ids))
        else:
            df = pd.read_parquet(
                DATA / "agent_subset_test_sessions.parquet"
                if name == "test"
                else self.root / "splits" / f"{name}.parquet"
            )
            refs = list(map(json.loads, self.search(baseline(), name, df).intent_json))
            pos = [
                set([] if x is None else x) | set([] if y is None else y)
                for x, y in zip(df.clicked_item_ids, df.purchased_item_ids)
            ]
        run = self.search(h, name, df)
        records = []
        for r, ref, y in zip(run.itertuples(), refs, pos):
            cand = list(dict.fromkeys(r.candidate_item_ids))
            k = min(10, len(cand))
            csr = self.backend.compute_three_state_csr([cand], [ref])
            row = dict(
                session_id=r.session_id,
                ok=r.parse_ok,
                empty=int(not cand),
                turns=r.tool_turns,
                tokens=r.in_tokens + r.out_tokens,
                ms=r.ms,
                relax=r.relax_level,
            )
            for limit in [10, 50]:
                hits = len(y.intersection(cand[:limit]))
                row["R" + str(limit)] = hits / len(y) if y else np.nan
                row["HR" + str(limit)] = float(hits > 0) if y else np.nan
            for key, val in [
                ("S", "CSR_non_violation@10"),
                ("strict", "CSR_strict@10"),
            ]:
                row[key] = csr[val] * k / 10 if csr["constrained_sessions"] else np.nan
            row["unknown"] = row["S"] - row["strict"]
            row["parse_diff"] = int(
                any(
                    json.loads(r.intent_json).get(a) != ref.get(a)
                    for a in [
                        "budget_min",
                        "budget_max",
                        "must_brands",
                        "target_category",
                    ]
                )
            )
            records.append(row)
        result = pd.DataFrame(records).set_index("session_id")
        if name not in ("synthetic", "stress"):
            rows = (
                DATA / "agent_subset_test_rank.parquet"
                if name == "test"
                else self.root / "splits" / f"{name}_rank.parquet"
            )
            self.apply(h)
            features.extract_split(
                "test",
                rows,
                self.c,
                self.backend,
                d,
                reuse_test_candidates=d / "requests.parquet",
            )
            prepare(d, rows, DATA / "agent_outputs/agent_item_evidence_train.parquet")
            gs = frozen(d)
            assert set(gs.index) == set(result.index)
            result = result.join(gs)
        result.to_parquet(d / "metrics.tmp")
        (d / "metrics.tmp").replace(d / "metrics.parquet")
        return result
