import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from octbench.common import file_sha256, obj_sha256, read_json, seed_everything, write_json


class OCTDataset(Dataset):
    def __init__(self, root, df, classes, tf):
        self.paths = [str(Path(root) / p) for p in df["rel_path"]]
        self.labels = [classes.index(c) for c in df["label"]]
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.tf(im.convert("L").convert("RGB"))
        return x, self.labels[i]


def build_transforms(t, train):
    norm = transforms.Normalize(t["mean"], t["std"])
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(t["image_size"], scale=tuple(t["rrc_scale"]), ratio=tuple(t["rrc_ratio"]),
                                         interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomHorizontalFlip(t["hflip_p"]),
            transforms.RandomRotation(t["rotation_deg"], interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            norm,
        ])
    return transforms.Compose([
        transforms.Resize((t["image_size"], t["image_size"]), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        norm,
    ])


def build_model(timm_name, n_classes, pretrained=True):
    return timm.create_model(timm_name, pretrained=pretrained, num_classes=n_classes)


def lr_lambda_factory(warmup_steps, total_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + np.cos(np.pi * min(1.0, p)))
    return f


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    probs = []
    labels = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(x)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def run_training(cfg, model_key, seed, split_csv, data_root, out_dir, max_epochs=None, tag="benchmark"):
    t = cfg["train"]
    classes = cfg["classes"]
    max_epochs = max_epochs or t["max_epochs"]
    run_spec = {"model": cfg["models"][model_key], "seed": seed, "train": t, "classes": classes,
                "split_sha256": file_sha256(split_csv), "max_epochs": max_epochs, "tag": tag}
    run_hash = obj_sha256(run_spec)
    out = Path(out_dir) / tag / model_key / ("seed" + str(seed))
    done = out / "run.json"
    if done.exists() and read_json(done).get("run_hash") == run_hash:
        print("skip", out)
        return read_json(done)
    out.mkdir(parents=True, exist_ok=True)

    seed_everything(seed)
    torch.backends.cudnn.benchmark = t["cudnn_benchmark"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(split_csv)
    tr = df[df["subset"] == "train"].reset_index(drop=True)
    va = df[df["subset"] == "val_select"].reset_index(drop=True)
    g = torch.Generator()
    g.manual_seed(seed)
    tl = DataLoader(OCTDataset(data_root, tr, classes, build_transforms(t, True)), batch_size=t["batch_size"],
                    shuffle=True, num_workers=t["num_workers"], pin_memory=True, drop_last=False, generator=g,
                    persistent_workers=t["num_workers"] > 0)
    vl = DataLoader(OCTDataset(data_root, va, classes, build_transforms(t, False)),
                    batch_size=cfg["inference"]["batch_size"], shuffle=False, num_workers=t["num_workers"],
                    pin_memory=True)

    counts = tr["label"].value_counts().reindex(classes).values.astype(np.float64)
    weights = counts.sum() / (len(classes) * counts)
    model = build_model(cfg["models"][model_key], len(classes)).to(device)
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    crit = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"], betas=tuple(t["betas"]))
    steps_per_epoch = len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(t["warmup_epochs"] * steps_per_epoch,
                                                                     max_epochs * steps_per_epoch))
    scaler = torch.amp.GradScaler("cuda", enabled=t["amp"] and device.type == "cuda")

    state_path = out / "last_state.pt"
    log_path = out / "log.csv"
    start_epoch, best_f1, best_epoch, bad, elapsed = 0, -1.0, -1, 0, 0.0
    log = []
    if state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        if st["run_hash"] == run_hash:
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            scaler.load_state_dict(st["scaler"])
            start_epoch, best_f1, best_epoch, bad, elapsed = st["epoch"] + 1, st["best_f1"], st["best_epoch"], st["bad"], st["elapsed"]
            torch.set_rng_state(st["rng_cpu"])
            g.set_state(st["rng_loader"])
            log = pd.read_csv(log_path).to_dict(orient="records") if log_path.exists() else []
            print("resume", out, "epoch", start_epoch)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(start_epoch, max_epochs):
        if bad >= t["patience"]:
            break
        model.train()
        t0 = time.time()
        loss_sum, n_seen = 0.0, 0
        for x, y in tl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=t["amp"] and device.type == "cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            n_seen += len(y)
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time = time.time() - t0
        t1 = time.time()
        p, yv = predict(model, vl, device, cfg["inference"]["amp"])
        val_time = time.time() - t1
        f1 = float(f1_score(yv, p.argmax(1), average="macro", labels=list(range(len(classes))), zero_division=0))
        elapsed += train_time + val_time
        improved = f1 > best_f1
        if improved:
            best_f1, best_epoch, bad = f1, epoch, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
        log.append({"epoch": epoch, "train_loss": loss_sum / n_seen, "val_select_macro_f1": f1,
                    "train_seconds": train_time, "val_seconds": val_time, "lr_end": sched.get_last_lr()[0]})
        pd.DataFrame(log).to_csv(log_path, index=False)
        torch.save({"run_hash": run_hash, "model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "best_f1": best_f1,
                    "best_epoch": best_epoch, "bad": bad, "elapsed": elapsed, "rng_cpu": torch.get_rng_state(),
                    "rng_loader": g.get_state()}, state_path)
        print(model_key, seed, "epoch", epoch, "loss", round(loss_sum / n_seen, 4), "val_f1", round(f1, 4),
              "sec", round(train_time + val_time, 1))

    peak = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else None
    res = {"run_hash": run_hash, "spec": run_spec, "n_params": n_params, "best_epoch": best_epoch,
           "best_val_select_macro_f1": best_f1, "epochs_run": len(log), "train_wallclock_seconds": elapsed,
           "peak_train_memory_bytes_since_last_start": peak,
           "best_checkpoint_sha256": file_sha256(out / "best.pt"),
           "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
           "torch": torch.__version__, "timm": timm.__version__,
           "cuda": torch.version.cuda, "n_train": len(tr), "n_val_select": len(va),
           "class_weights": dict(zip(classes, weights.tolist()))}
    write_json(done, res)
    if state_path.exists():
        state_path.unlink()
    return res
