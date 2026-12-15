"""PLE with session-preserving optimizer steps and epoch recovery."""

import time
import numpy as np
import torch
from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.multi_task import PLE
from sklearn.metrics import roc_auc_score
from scale_data import SP, DN, Y, AGENT_SPARSE_COLS, AGENT_DENSE_COLS
from scale_loss import DROP, batches, ranking
from unified_rerank import save, check, evaluate, S
from robust_queue import read
from robust_features import saturation


def atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


class Trainer:
    def __init__(self, data, variant, seed):
        frames, sizes, sp, dn = data
        self.frames = frames
        drop = DROP[variant] if variant else AGENT_SPARSE_COLS + AGENT_DENSE_COLS
        self.sp = [x for x in SP if x not in drop]
        self.dn = [x for x in DN if x not in drop]
        torch.manual_seed(seed)
        feats = [
            SparseFeature(c, vocab_size=sizes[c], embed_dim=16) for c in self.sp
        ] + [DenseFeature(c) for c in self.dn]
        model = PLE(
            features=feats,
            task_types=["classification"] * 2,
            n_level=2,
            n_expert_specific=2,
            n_expert_shared=2,
            expert_params={"dims": [128, 64], "dropout": 0.1},
            tower_params_list=[{"dims": [64, 32], "dropout": 0.1} for _ in range(2)],
        )
        # Retain both towers, expose pre-sigmoid outputs for stable pair differences.
        model.predict_layers = torch.nn.ModuleList(
            [torch.nn.Identity(), torch.nn.Identity()]
        )
        self.model = model.cuda()
        self.x = [
            (
                torch.as_tensor(a, device="cuda", dtype=torch.long),
                torch.as_tensor(b, device="cuda"),
            )
            for a, b in zip(sp, dn)
        ]

    def forward(self, i, ix):
        a, b = self.x[i]
        a, b = a[ix], b[ix]
        d = {c: a[:, SP.index(c)] for c in self.sp}
        d.update({c: b[:, DN.index(c)] for c in self.dn})
        if self.model.training and len(a) == 1:
            norms = [
                m for m in self.model.modules() if isinstance(m, torch.nn.BatchNorm1d)
            ]
            for m in norms:
                m.eval()
            try:
                return self.model(d)
            finally:
                for m in norms:
                    m.train()
        return self.model(d)

    @torch.inference_mode()
    def predict(self, i):
        self.model.eval()
        result = []
        times = []
        n = len(self.frames[i])
        torch.cuda.synchronize()
        for start in range(0, n, 2048):
            t = time.perf_counter()
            result.append(
                self.forward(i, slice(start, start + 2048)).sigmoid().cpu().numpy()
            )
            times.append((time.perf_counter() - t) * 1000)
        pred = np.concatenate(result)
        check(np.isfinite(pred).all(), "invalid predictions")
        return pred, dict(
            batch_ms_p50=np.median(times),
            batch_ms_p95=np.percentile(times, 95),
            rows_per_s=n * 1000 / sum(times),
            request_qps=self.frames[i][S].nunique() * 1000 / sum(times),
        )

    def fit(self, path, seed, obj, smoke, status):
        tr, val, _ = self.frames
        model = self.model
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        y = tr[Y].to_numpy(np.float32)
        labels = torch.as_tensor(y, device="cuda")
        groups = list(tr.groupby(S, sort=False).indices.values())
        mixed = {int(g[0]): int(0 < y[g, 0].sum() < len(g)) for g in groups}
        last = path / "last.pt"
        start = 1
        best = None
        elapsed = 0
        cap, chunk = 1024, 128
        if last.exists():
            state = torch.load(last, map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            torch.set_rng_state(state["cpu"])
            torch.cuda.set_rng_state(state["cuda"])
            start, best, elapsed, cap, chunk = state["progress"]
            del state
        torch.cuda.reset_peak_memory_stats()

        def step(batch):
            opt.zero_grad(set_to_none=True)
            n = sum(map(len, batch))
            count = max(1, sum(mixed[int(g[0])] for g in batch))
            for sub in batches(batch, cap):
                ix = np.concatenate(sub)
                idx = torch.as_tensor(ix, device="cuda")
                z = self.forward(0, idx)
                loss = (
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        z, labels[idx], reduction="sum"
                    )
                    / n
                )
                if obj:
                    loss = (
                        loss
                        + 0.2
                        * ranking(z[:, 0], y[ix, 0], list(map(len, sub)), obj, chunk)
                        / count
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite loss")
                loss.backward()

        for ep in range(start, 2 if smoke else 13):
            if best and ep - best["epoch"] > 3:
                break
            t = time.monotonic()
            model.train()
            order = np.random.default_rng([seed, ep]).permutation(len(groups))
            for j, batch in enumerate(batches(groups[k] for k in order)):
                rng = torch.cuda.get_rng_state()
                while True:
                    try:
                        step(batch)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if chunk > 1:
                            chunk //= 2
                        elif cap > 1:
                            cap //= 2
                        else:
                            raise
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    torch.cuda.set_rng_state(rng)
                    print("retry", cap, chunk)
                opt.step()
                if j == 0:
                    print("optimizer step", path.name, ep, "rows", sum(map(len, batch)))
            pred, _ = self.predict(1)
            info, _ = evaluate(val, pred[:, 0], pred[:, 1])
            buy = (
                roc_auc_score(val.is_purchased, pred[:, 1])
                if val.is_purchased.nunique() > 1
                else 0.5
            )
            duration = time.monotonic() - t
            elapsed += duration
            key = [info["GAUC"], -info["LogLoss"], buy]
            check(np.isfinite(key).all(), "validation")
            if not best or key > best["key"]:
                best = dict(
                    **info, key=key, epoch=ep, saturation=saturation(pred[:, 0])
                )
                atomic(model.state_dict(), path / f"best{ep}.pt")
            atomic(
                dict(
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    cpu=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(),
                    progress=(ep + 1, best, elapsed, cap, chunk),
                ),
                last,
            )
            for file in path.glob("best*.pt"):
                if file.name != f"best{best['epoch']}.pt":
                    file.unlink()
            save(path / f"epoch{ep}.json", dict(epoch=ep, seconds=duration, **info))
            status(
                "epoch",
                task=path.name,
                epoch=ep,
                seconds=duration,
                gauc=key[0],
                train_rows=len(tr),
            )
        best.update(seconds=elapsed, peak_mb=torch.cuda.max_memory_allocated() / 2**20)
        best["epochs"] = len(list(path.glob("epoch*.json")))
        save(path / "validation.json", best)
        last.unlink(missing_ok=True)
        return best

    def replay(self, path):
        best = read(path / "validation.json")
        self.model.load_state_dict(
            torch.load(
                path / f"best{best['epoch']}.pt", map_location="cpu", weights_only=True
            )
        )
        p, timing = self.predict(2)
        np.save(path / "pred.npy", p)
        save(path / "timing.json", timing)
