import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torchvision.transforms import functional as TF

from octbench.cache import open_cache
from octbench.common import file_sha256, obj_sha256, read_json, write_json
from octbench.train import build_model


def module_by_name(model, name):
    m = model
    for part in name.split("."):
        m = m[int(part)] if part.isdigit() else getattr(m, part)
    return m


def normalise(x1, t):
    x = x1.expand(-1, 3, -1, -1)
    mean = torch.tensor(t["mean"], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(t["std"], device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def to_grid(act, prefix):
    if act.dim() == 3:
        tok = act[:, prefix:, :]
        s = int(round(tok.shape[1] ** 0.5))
        return tok.transpose(1, 2).reshape(act.shape[0], act.shape[2], s, s)
    return act


class Explainer:
    def __init__(self, model, layer_name, t, xcfg, prefix):
        self.model = model
        self.t = t
        self.x = xcfg
        self.prefix = prefix
        self.layer = module_by_name(model, layer_name)
        self.store = {}
        self.layer.register_forward_hook(self._hook)
        self.attn = []

    def _hook(self, m, i, o):
        if o.requires_grad:
            o.retain_grad()
        self.store["act"] = o

    def probs(self, x1, amp=True):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp and x1.is_cuda):
            out = []
            for s in range(0, len(x1), 64):
                out.append(torch.softmax(self.model(normalise(x1[s:s + 64], self.t)).float(), 1))
            return torch.cat(out)

    def cam(self, x1, cls, plus):
        self.model.zero_grad(set_to_none=True)
        x = normalise(x1, self.t).requires_grad_(False)
        logits = self.model(x)
        score = logits[torch.arange(len(cls)), cls].sum()
        score.backward()
        a = to_grid(self.store["act"], self.prefix).float()
        g = to_grid(self.store["act"].grad, self.prefix).float()
        if plus:
            g2 = g ** 2
            g3 = g2 * g
            denom = 2 * g2 + a.sum((2, 3), keepdim=True) * g3
            alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
            w = (alpha * F.relu(g)).sum((2, 3), keepdim=True)
        else:
            w = g.mean((2, 3), keepdim=True)
        m = F.relu((w * a).sum(1, keepdim=True))
        return F.interpolate(m, size=x1.shape[-2:], mode="bilinear", align_corners=False)[:, 0].detach()

    def ig(self, x1, cls):
        steps = self.x["ig_steps"]
        out = []
        for i in range(len(x1)):
            base = torch.zeros_like(x1[i:i + 1])
            alphas = torch.arange(1, steps + 1, device=x1.device, dtype=x1.dtype).view(-1, 1, 1, 1) / steps
            xi = (base + alphas * (x1[i:i + 1] - base)).requires_grad_(True)
            logits = self.model(normalise(xi, self.t))
            g, = torch.autograd.grad(logits[:, int(cls[i])].sum(), xi)
            out.append(((x1[i:i + 1] - base) * g.mean(0, keepdim=True))[:, 0].detach())
        return torch.cat(out)

    def rollout(self, x1):
        self.attn = []
        handles = []
        for b in self.model.blocks:
            b.attn.fused_attn = False
            handles.append(b.attn.attn_drop.register_forward_hook(lambda m, i, o: self.attn.append(o.detach())))
        with torch.no_grad():
            self.model(normalise(x1, self.t))
        for h in handles:
            h.remove()
        for b in self.model.blocks:
            b.attn.fused_attn = True
        n = self.attn[0].shape[-1]
        r = torch.eye(n, device=x1.device).expand(len(x1), n, n)
        for a in self.attn:
            a = a.float().mean(1) + torch.eye(n, device=x1.device)
            a = a / a.sum(-1, keepdim=True)
            r = a @ r
        v = r[:, 0, self.prefix:]
        s = int(round(v.shape[1] ** 0.5))
        m = v.reshape(len(x1), 1, s, s)
        return F.interpolate(m, size=x1.shape[-2:], mode="bilinear", align_corners=False)[:, 0]

    def explain(self, name, x1, cls):
        if name == "gradcam":
            return self.cam(x1, cls, False)
        if name == "gradcampp":
            return self.cam(x1, cls, True)
        if name == "ig":
            return self.ig(x1, cls)
        if name == "rollout":
            return self.rollout(x1)
        raise ValueError(name)

    def curves(self, x1, maps, cls):
        frac = self.x["curve_fraction_per_step"]
        sigma = self.x["blur_sigma_px"]
        ks = 2 * int(np.ceil(3 * sigma)) + 1
        blurred = TF.gaussian_blur(x1, [ks, ks], [sigma, sigma])
        hw = x1.shape[-1] * x1.shape[-2]
        n_steps = int(round(1 / frac))
        dele, ins = [], []
        for i in range(len(x1)):
            order = torch.argsort(maps[i].flatten(), descending=True)
            rank = torch.empty_like(order)
            rank[order] = torch.arange(hw, device=x1.device)
            ks_ = torch.tensor([int(round(k * frac * hw)) for k in range(n_steps + 1)], device=x1.device)
            masks = (rank[None, :] < ks_[:, None]).view(n_steps + 1, 1, *x1.shape[-2:]).float()
            xd = x1[i:i + 1] * (1 - masks) + blurred[i:i + 1] * masks
            xi = blurred[i:i + 1] * (1 - masks) + x1[i:i + 1] * masks
            pd_ = self.probs(xd)[:, cls[i]].cpu().numpy()
            pi_ = self.probs(xi)[:, cls[i]].cpu().numpy()
            dele.append(float(np.trapezoid(pd_, dx=1.0 / n_steps)))
            ins.append(float(np.trapezoid(pi_, dx=1.0 / n_steps)))
        return dele, ins


def spearman_rows(a, b):
    out = []
    for i in range(len(a)):
        r = spearmanr(a[i].flatten().cpu().numpy(), b[i].flatten().cpu().numpy()).statistic
        out.append(float(r) if np.isfinite(r) else 0.0)
    return out


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def explain_run(cfg, model_key, seed, split_csv, xai_csv, kermany_cache, results_dir, tag="benchmark"):
    xc = cfg["xai"]
    t = cfg["train"]
    classes = cfg["classes"]
    run_dir = Path(results_dir) / tag / model_key / ("seed" + str(seed))
    ckpt = run_dir / "best.pt"
    ckpt_sha = file_sha256(ckpt)
    if ckpt_sha != read_json(run_dir / "run.json")["best_checkpoint_sha256"]:
        raise RuntimeError("checkpoint hash differs from run.json: " + str(ckpt))
    out = Path(results_dir) / "xai" / tag / model_key / ("seed" + str(seed))
    out.mkdir(parents=True, exist_ok=True)
    explainers = [e for e in xc["explainers"] if e != "rollout" or model_key in xc["rollout_models"]]
    key = {"checkpoint_sha256": ckpt_sha, "xai": xc, "train": t, "split_sha256": file_sha256(split_csv),
           "xai_subset_sha256": file_sha256(xai_csv), "explainers": explainers}
    key_hash = obj_sha256(key)
    meta_path = out / "meta.json"
    meta = read_json(meta_path) if meta_path.exists() else {}
    if meta.get("key_hash") != key_hash:
        for f in out.glob("part_*.csv"):
            f.unlink()
        meta = {"key_hash": key_hash, "key": key, "done": []}
        write_json(meta_path, meta)
    df = pd.read_csv(split_csv)
    sub = pd.read_csv(xai_csv)
    rows = df.reset_index().set_index("image_id").loc[sub["image_id"]]
    idx = rows["index"].values
    labels = rows["label"].map({c: i for i, c in enumerate(classes)}).values
    ids = sub["image_id"].values
    chunk = xc["chunk"]
    jobs = [(e, s) for e in explainers for s in range(0, len(ids), chunk)]
    if all(f"{e}_{s}" in meta["done"] for e, s in jobs):
        print("skip", out)
        return out
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = open_cache(kermany_cache)
    model = build_model(cfg["models"][model_key], len(classes), pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.to(device).eval()
    torch.manual_seed(xc["random_init_seed"])
    rand_model = build_model(cfg["models"][model_key], len(classes), pretrained=False).to(device).eval()
    prefix = getattr(model, "num_prefix_tokens", 0)
    ex = Explainer(model, xc["target_layers"][model_key], t, xc, prefix)
    rex = Explainer(rand_model, xc["target_layers"][model_key], t, xc, prefix)
    gen = torch.Generator(device="cpu")
    for e, s in jobs:
        name = f"{e}_{s}"
        if name in meta["done"]:
            continue
        sel = slice(s, s + chunk)
        x = torch.from_numpy(np.array(images[idx[sel]])).float().div(255.0)[:, None].to(device)
        x1 = F.interpolate(x, size=(t["image_size"], t["image_size"]), mode="bilinear", align_corners=False,
                           antialias=True)
        p = ex.probs(x1)
        cls = p.argmax(1)
        maps = []
        secs = []
        for i in range(len(x1)):
            sync(device)
            t0 = time.perf_counter()
            maps.append(ex.explain(e, x1[i:i + 1], cls[i:i + 1]))
            sync(device)
            secs.append(time.perf_counter() - t0)
        maps = torch.cat(maps)
        rmaps = torch.cat([rex.explain(e, x1[i:i + 1], cls[i:i + 1]) for i in range(len(x1))])
        gen.manual_seed(xc["noise_seed"] + s)
        std = torch.tensor(t["std"]).mean().item()
        noise = torch.randn(x1.shape, generator=gen).to(device) * xc["noise_sd"] * std
        nmaps = torch.cat([ex.explain(e, (x1 + noise)[i:i + 1], cls[i:i + 1]) for i in range(len(x1))])
        dele, ins = ex.curves(x1, maps, cls.tolist())
        part = pd.DataFrame({"image_id": ids[sel], "label_index": labels[sel], "pred_index": cls.cpu().numpy(),
                             "p_pred": p.max(1).values.cpu().numpy(), "explainer": e,
                             "deletion_auc": dele, "insertion_auc": ins,
                             "randomisation_spearman": spearman_rows(maps, rmaps),
                             "stability_spearman": spearman_rows(maps, nmaps), "seconds": secs})
        part.to_csv(out / f"part_{e}_{s:05d}.csv", index=False)
        np.savez_compressed(out / f"maps_{e}_{s:05d}.npz", image_id=ids[sel],
                            maps=F.interpolate(maps[:, None], size=(56, 56), mode="area")[:, 0].cpu().numpy().astype(np.float16))
        meta["done"] = sorted(set(meta["done"]) | {name})
        write_json(meta_path, meta)
        print(model_key, seed, e, s, flush=True)
    parts = sorted(out.glob("part_*.csv"))
    pd.concat([pd.read_csv(f) for f in parts]).to_csv(out / "measures.csv", index=False)
    return out
