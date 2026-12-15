"""Phase 3-3: train from fixed splits, freeze the validation winner, then evaluate."""

import argparse, gc, hashlib, json, subprocess, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score
from unified_rerank import (
    D,
    E,
    F,
    S,
    K,
    CFG,
    META,
    BASE,
    FULL,
    save,
    check,
    load_split,
    audit,
    pools,
    input_digest,
    run_ple_variant,
    run_fuxictr_variant,
)
from robust_features import BEHAVIOR, BOUNDED, SEEDS, Features, select, saturation
from robust_agent import prepare, PHASE2

PRIOR = Path("../KuaiSearch-phase3-2/runs/phase3_2/full-v1")
SPLITS = ["train", "val", "test"]


def read(path):
    return json.loads(path.read_text())


def hash_files(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(str(p).encode())
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(2**20), b""):
                h.update(chunk)
    return h.hexdigest()


def manifest(out, smoke, resume):
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    prev = read(PRIOR / "status.json")
    digest = input_digest()
    check(
        prev["stage"] == "complete"
        and prev["revision"].startswith("ac7789b")
        and prev["inputs"] == digest,
        "historical inputs changed",
    )
    paths = [
        D / "rank_clean.parquet",
        D / "users_clean.parquet",
        *PRIOR.glob("*/*_best.pt"),
        *PRIOR.glob("*/*_ctr.npy"),
    ]
    assets = [Path(m) for m in PHASE2["models"].values()] + [D.parent / "indices"]
    asset_stats = [
        (str(p), p.stat().st_size, p.stat().st_mtime_ns)
        for a in assets
        for p in sorted(a.rglob("*"))
        if p.is_file() and ".cache" not in p.parts
    ]
    record = dict(
        revision=rev,
        inputs=digest,
        extra=hash_files(paths),
        asset_stats=hashlib.sha256(repr(asset_stats).encode()).hexdigest(),
        cfg=CFG,
        phase2=PHASE2,
        seeds=SEEDS,
        smoke=smoke,
    )
    file = out / "manifest.json"
    if file.exists():
        check(
            resume and read(file) == record,
            "resume requires identical manifest or a new tag",
        )
    else:
        save(file, record)


def raw_data(rows, ev):
    return dict(
        item=rows.target_item_id.to_numpy(),
        log_price=np.log1p(
            np.maximum(
                rows.target_item_price_yuan.fillna(0).to_numpy(dtype=np.float32), 0
            )
        ),
        **{
            key: ev[key].to_numpy(dtype=np.float32)
            for key in ["budget_delta"] + BOUNDED
        },
    )


class Dataset:
    def __init__(self, folder, rows, ev, test, tev, cut):
        self.x = {s: load_split(folder, s) for s in SPLITS}
        self.meta = read(folder / "meta.json")
        raw = {}
        for s in SPLITS:
            if s == "test":
                a, b = test, tev
            else:
                ids = (rows.time_index.to_numpy() <= cut) == (s == "train")
                a, b = rows.loc[ids], ev.loc[ids]
            z = self.x[s]
            for col, k in [
                (S, S),
                ("is_clicked", "y_click"),
                ("is_purchased", "y_buy"),
            ]:
                check(np.array_equal(z[k], a[col]), "matrix keys or labels changed")
            check(np.array_equal(a[K[1:]].values, b[K[1:]].values), "invalid evidence")
            raw[s] = raw_data(a, b)
        stats = {}
        for key, arr in raw["train"].items():
            if key != "item":
                stats[key] = (arr.mean(), arr.std() if arr.std() >= 1e-6 else 1.0)
        train_state = ev.loc[
            rows.time_index.to_numpy() <= cut, "hard_price_state"
        ].unique()
        stats["unknown"] = sorted(train_state).index(0) + 1 if 0 in train_state else 0
        self.features = Features(self.meta, raw, stats)

    def view(self, s, v, **kw):
        return self.features.apply(self.x[s], s, v, **kw)


def encoded(out, label, frame, ev, test, tev, cut, smoke):
    from prepare_collab_features import load_joined_df, encode_frames

    folder = out / label
    folder.mkdir(exist_ok=True)
    rank = folder / "rows.parquet"
    evidence = folder / "ev.parquet"
    if not (folder / "meta.json").exists():
        frame.to_parquet(rank, index=False)
        ev.to_parquet(evidence, index=False)
        tr = load_joined_df(D, rank, evidence)
        te = load_joined_df(
            D,
            D / "agent_subset_test_rank.parquet",
            E / "agent_item_evidence_test.parquet",
        )
        if smoke:
            te = te.iloc[: len(test)]
        encode_frames(tr, te, cut, CFG, folder, time.time())
    return Dataset(folder, frame, ev, test, tev, cut)


def numerical_audit(out, data):
    result = {}
    for s, z in data.x.items():
        idx = data.meta["all_dense_cols"].index("price_missing_mask")
        result[s] = dict(
            rows=len(z[S]),
            missing=data.features.raw[s]["price_missing_mask"].sum(),
            peak=float(abs(z["dense"][:, idx]).max()),
        )
    check(
        [result[s]["missing"] for s in SPLITS] == [1, 1, 32077], "price evidence drift"
    )
    mask = data.features.raw["test"]["price_missing_mask"] == 1
    result["legacy_saturation"] = {
        tag: saturation(np.load(PRIOR / "42" / (tag + "_ctr.npy"))[mask])
        for tag in ("ple_tier3", "ple_tier4_full", "din_tier4_full", "dcnv2_tier4_full")
    }
    check(
        result["legacy_saturation"]["ple_tier4_full"] == 1,
        "historical anomaly not reproduced",
    )
    save(out / "feature_shift_audit.json", result)


class Queue:
    def __init__(self, out, smoke):
        self.out = out
        self.smoke = smoke
        self.seeds = SEEDS[:1] if smoke else SEEDS
        self.tasks = {}
        self.completed = []

    def status(self, stage, **kw):
        print(stage, kw, flush=True)
        save(self.out / "status.json", dict(stage=stage, done=self.completed, **kw))

    def job(self, label, seed, family, v, data, validation=False):
        for size in [1024, 512, 256, 128, 64, 32]:
            try:
                return self.fit(label, seed, family, v, data, validation, size)
            except RuntimeError as error:
                if "out of memory" not in str(error).lower() or size == 32:
                    raise
                print("ranking OOM", label, seed, size)
            gc.collect()
            torch.cuda.empty_cache()

    def fit(self, label, seed, family, v, data, validation, size):
        folder = self.out / "models" / label / str(seed)
        folder.mkdir(exist_ok=True, parents=True)
        variant = BASE if v == 0 else FULL
        tag = family.lower() + "_" + variant
        key = label + "/" + str(seed)
        marker = folder / ("validation.json" if validation else "metrics.json")
        ckpt = folder / (tag + "_best.pt")
        self.status(
            "validation_train" if validation else "fit_or_replay",
            task=key,
            architecture=family,
            variant=v,
        )
        if not marker.exists():
            hist = PRIOR / str(seed)
            replay = None
            if (
                label in ("R0", "R1", "B0", "B1", "B3", "B4")
                and (hist / (tag + "_best.pt")).exists()
            ):
                replay = hist / (tag + "_best.pt")
            elif not validation and (folder / "validation.json").exists():
                replay = ckpt
            meta = dict(
                data.meta,
                exclude=(
                    BEHAVIOR if v == 5 else ["price_missing_mask"] if v == 2 else []
                ),
            )
            cfg = dict(
                CFG,
                seed=seed,
                ranking=dict(CFG["ranking"], batch_size=size),
                paths=dict(
                    CFG["paths"],
                    checkpoints_dir=str(folder),
                    collab_pred_dir=str(folder),
                ),
            )
            train = data.view("train", v)
            val = data.view("val", v)
            if self.smoke and replay is None:
                train = {k: a[:2048] for k, a in train.items()}

            def epoch(ep):
                z = data.view("train", v, rate=0.20, seed=seed, epoch=ep)
                return {k: a[: len(train[S])] for k, a in z.items()}

            def capture(predict):
                def scores(z):
                    pred = predict(z, size * 2)
                    ctr, buy = pred if isinstance(pred, tuple) else (pred, None)
                    if not np.isfinite(ctr).all() or (
                        buy is not None and not np.isfinite(buy).all()
                    ):
                        raise FloatingPointError("non-finite predictions")
                    return ctr, buy

                if validation:
                    vals = []
                    for rate in [0, 0.1, 0.2, 0.3, 0.5]:
                        p, _ = scores(data.view("val", v, rate=rate))
                        y = val["y_click"]
                        vals.append(
                            dict(
                                seed=seed,
                                variant=v,
                                rate=rate,
                                sat=saturation(p),
                                loss=log_loss(y, p.astype(float), labels=[0, 1]),
                                auc=roc_auc_score(y, p),
                            )
                        )
                    return vals
                te = data.view("test", v)
                p, b = scores(te)
                if replay and replay.parent == hist:
                    np.testing.assert_allclose(
                        p, np.load(hist / (tag + "_ctr.npy")), atol=2e-6, rtol=1e-5
                    )
                batch = {k: a[:50] for k, a in te.items()}
                times = []
                for _ in range(35):
                    t = time.perf_counter()
                    scores(batch)
                    times.append((time.perf_counter() - t) * 1000)
                np.save(folder / "ctr.npy", p)
                if b is not None:
                    np.save(folder / "buy.npy", b)
                return dict(
                    p50=np.median(times[5:]),
                    p95=np.percentile(times[5:], 95),
                    qps=1000 / np.mean(times[5:]),
                    source=str(replay or ckpt),
                    batch_size=size,
                )

            fn, args = (
                (run_ple_variant, [])
                if family == "PLE"
                else (run_fuxictr_variant, [family])
            )
            result = fn(
                *args,
                variant,
                cfg,
                meta,
                train,
                val,
                None,
                torch.device("cuda:0"),
                epochs_override=int(self.smoke),
                replay_path=replay,
                capture=capture,
                epoch_data=epoch if v == 6 else None,
            )
            save(marker, result)
        self.completed.append(key + ("/val" if validation else ""))
        if not validation:
            self.tasks[label, seed] = folder
        self.status("model_complete", task=key)
        return read(marker)

    def stage_ab(self, data):
        results = []
        for v in range(2, 7):
            for seed in self.seeds:
                results += self.job("R" + str(v), seed, "PLE", v, data, True)
        val = pd.DataFrame(results)
        val.to_csv(self.out / "validation.csv", index=False)
        selection = select(val)
        winner = selection["winner"]
        print("frozen", selection)
        save(self.out / "selected_variant.json", selection)
        for seed in self.seeds:
            for v in range(7):
                self.job("R" + str(v), seed, "PLE", v, data)
            for j, family in enumerate(["DIN", "DCNv2", "PLE"]):
                for i, v in enumerate([0, 1, winner]):
                    label = "B" + str(j * 3 + i)
                    if family == "PLE":
                        self.tasks[label, seed] = self.tasks["R" + str(v), seed]
                    else:
                        self.job(label, seed, family, v, data)
            for i, v in enumerate([0, 4]):
                self.tasks["C" + str(i), seed] = self.tasks["R" + str(v), seed]

    def stage_c(self, old, test, tev, cut):
        out = self.out
        old, full = prepare(out, old, cut, self.smoke, self.status)
        gc.collect()
        torch.cuda.empty_cache()
        if self.smoke:
            test = test.iloc[:2048]
            tev = tev.iloc[:2048]
        for source, rows in [("original", old), ("complete", full)]:
            ev = pd.read_parquet(out / f"agent_item_evidence_{source}.parquet")
            for mode in ["multi"] if source == "original" else ["single", "multi"]:
                self.status("encode", source=source, mode=mode)
                evidence = (
                    ev if mode == "multi" else ev.assign(tool_turns=1, relax_level=0)
                )
                data = encoded(
                    out, source + "_" + mode, rows, evidence, test, tev, cut, self.smoke
                )
                first = 2 if source == "original" else 4 if mode == "single" else 6
                for seed in self.seeds:
                    for i, v in enumerate([0, 4] if first == 4 else [4, 5]):
                        self.job("C" + str(first + i), seed, "PLE", v, data)


def run(q, resume):
    from robust_report import report

    out = q.out
    manifest(out, q.smoke, resume)
    q.status("preflight")
    old = pd.read_parquet(D / "agent_subset_train.parquet")
    test = pd.read_parquet(D / "agent_subset_test_rank.parquet")
    cut = old.time_index.quantile(0.9)
    tev = pd.read_parquet(E / "agent_item_evidence_test.parquet")
    ev = pd.read_parquet(E / "agent_item_evidence_train.parquet")
    data = Dataset(F, old, ev, test, tev, cut)
    numerical_audit(out, data)
    r = audit(data.x)
    joined = pools(r, out)
    check(r[K].equals(joined[K]), "test order")
    joined["missing"] = tev.price_missing_mask.to_numpy()
    joined["turns"] = tev.tool_turns.to_numpy()
    joined["relaxed"] = tev.relax_level.to_numpy() > 0
    q.stage_ab(data)
    q.stage_c(old, test, tev, cut)
    q.status("analysis")
    report(q, joined)
    q.status("complete")
    (out / "COMPLETE").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tag", default="v1")
    args = parser.parse_args()
    out = Path("runs/phase3_3") / (("smoke-" if args.smoke else "full-") + args.tag)
    out.mkdir(exist_ok=True, parents=True)
    queue = Queue(out, args.smoke)
    if (out / "COMPLETE").exists():
        manifest(out, args.smoke, args.resume)
        print("already complete", out)
    else:
        try:
            run(queue, args.resume)
        except Exception:
            save(
                out / "failure.json",
                dict(
                    trace=traceback.format_exc(),
                    status=(
                        read(out / "status.json")
                        if (out / "status.json").exists()
                        else "preflight"
                    ),
                ),
            )
            raise
