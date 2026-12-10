import os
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


def atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def epoch_order(n, seed, epoch):
    gen = torch.Generator()
    gen.manual_seed(seed * 100003 + epoch)
    return torch.randperm(n, generator=gen).tolist()


def run_training(cfg, model_key, seed, split_csv, data_root, out_dir, max_epochs=None, tag="benchmark"):
    t = cfg["train"]
    classes = cfg["classes"]
    ckpt_minutes = cfg.get("runtime", {}).get("checkpoint_every_minutes", 10)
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
    train_ds = OCTDataset(data_root, tr, classes, build_transforms(t, True))
    vl = DataLoader(OCTDataset(data_root, va, classes, build_transforms(t, False)),
                    batch_size=cfg["inference"]["batch_size"], shuffle=False, num_workers=t["num_workers"],
                    pin_memory=True)
    bs = t["batch_size"]
    steps_per_epoch = (len(train_ds) + bs - 1) // bs

    counts = tr["label"].value_counts().reindex(classes).values.astype(np.float64)
    weights = counts.sum() / (len(classes) * counts)
    model = build_model(cfg["models"][model_key], len(classes)).to(device)
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    crit = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"], betas=tuple(t["betas"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(t["warmup_epochs"] * steps_per_epoch,
                                                                     max_epochs * steps_per_epoch))
    scaler = torch.amp.GradScaler("cuda", enabled=t["amp"] and device.type == "cuda")

    state_path = out / "last_state.pt"
    log_path = out / "log.csv"
    st = {"epoch": 0, "batch": 0, "loss_sum": 0.0, "n_seen": 0, "epoch_train_seconds": 0.0, "best_f1": -1.0,
          "best_epoch": -1, "bad": 0, "elapsed": 0.0, "log": [], "n_resumes": 0, "peak": 0}
    if state_path.exists():
        saved = torch.load(state_path, map_location=device, weights_only=False)
        if saved["run_hash"] == run_hash:
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["opt"])
            sched.load_state_dict(saved["sched"])
            scaler.load_state_dict(saved["scaler"])
            st = saved["st"]
            st["n_resumes"] += 1
            print("resume", out, "epoch", st["epoch"], "batch", st["batch"])

    def save_state():
        if device.type == "cuda":
            st["peak"] = max(st["peak"], int(torch.cuda.max_memory_allocated()))
        atomic_save({"run_hash": run_hash, "model": model.state_dict(), "opt": opt.state_dict(),
                     "sched": sched.state_dict(), "scaler": scaler.state_dict(), "st": st}, state_path)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    while st["epoch"] < max_epochs and st["bad"] < t["patience"]:
        epoch = st["epoch"]
        if st["batch"] < steps_per_epoch:
            order = epoch_order(len(train_ds), seed, epoch)[st["batch"] * bs:]
            torch.manual_seed(seed * 100003 + epoch * 1009 + st["batch"])
            tl = DataLoader(train_ds, batch_size=bs, sampler=order, num_workers=t["num_workers"], pin_memory=True,
                            drop_last=False)
            model.train()
            seg_start = time.time()
            last_ckpt = seg_start
            for x, y in tl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=t["amp"] and device.type == "cuda"):
                    loss = crit(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                st["loss_sum"] += loss.item() * len(y)
                st["n_seen"] += len(y)
                st["batch"] += 1
                now = time.time()
                if now - last_ckpt > ckpt_minutes * 60 and st["batch"] < steps_per_epoch:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    now = time.time()
                    st["epoch_train_seconds"] += now - seg_start
                    st["elapsed"] += now - seg_start
                    save_state()
                    seg_start = time.time()
                    last_ckpt = seg_start
            if device.type == "cuda":
                torch.cuda.synchronize()
            now = time.time()
            st["epoch_train_seconds"] += now - seg_start
            st["elapsed"] += now - seg_start
            save_state()
        t1 = time.time()
        p, yv = predict(model, vl, device, cfg["inference"]["amp"])
        val_time = time.time() - t1
        st["elapsed"] += val_time
        f1 = float(f1_score(yv, p.argmax(1), average="macro", labels=list(range(len(classes))), zero_division=0))
        if f1 > st["best_f1"]:
            st["best_f1"], st["best_epoch"], st["bad"] = f1, epoch, 0
            atomic_save(model.state_dict(), out / "best.pt")
        else:
            st["bad"] += 1
        st["log"].append({"epoch": epoch, "train_loss": st["loss_sum"] / st["n_seen"], "val_select_macro_f1": f1,
                          "train_seconds": st["epoch_train_seconds"], "val_seconds": val_time,
                          "lr_end": sched.get_last_lr()[0], "resumes_so_far": st["n_resumes"]})
        pd.DataFrame(st["log"]).to_csv(log_path, index=False)
        print(model_key, seed, "epoch", epoch, "loss", round(st["loss_sum"] / st["n_seen"], 4), "val_f1", round(f1, 4),
              "sec", round(st["epoch_train_seconds"] + val_time, 1))
        st.update({"epoch": epoch + 1, "batch": 0, "loss_sum": 0.0, "n_seen": 0, "epoch_train_seconds": 0.0})
        save_state()

    res = {"run_hash": run_hash, "spec": run_spec, "n_params": n_params, "best_epoch": st["best_epoch"],
           "best_val_select_macro_f1": st["best_f1"], "epochs_run": len(st["log"]),
           "train_wallclock_seconds": st["elapsed"], "n_resumes": st["n_resumes"],
           "peak_train_memory_bytes": st["peak"] if device.type == "cuda" else None,
           "best_checkpoint_sha256": file_sha256(out / "best.pt"),
           "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
           "torch": torch.__version__, "timm": timm.__version__,
           "cuda": torch.version.cuda, "n_train": len(tr), "n_val_select": len(va),
           "class_weights": dict(zip(classes, weights.tolist()))}
    write_json(done, res)
    state_path.unlink()
    return res
