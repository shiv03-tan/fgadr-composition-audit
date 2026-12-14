"""Compute cost of every model family in the journal: parameters, GPU memory, latency.

Reads each run's own config.yaml (so the architecture is exactly what was trained),
builds the model with random weights (no downloads, no checkpoints needed; cost does
not depend on the weight values) and measures:
  - total parameters
  - one training step at the training batch size with AMP: time and peak GPU memory
  - inference at batch 1: deterministic (one head pass) and MC dropout (mc_passes head passes)

Usage (from the cloen folder, env activated):
    python profile_compute.py
Writes outputs/tables/compute.csv and prints the table.
"""
import csv
import platform
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from model import CLOEN  # noqa: E402

OUT = Path("outputs")
# (label in paper, run folder) - the first folder that exists is used
RUNS = [
    ("A (ConvNeXt-T, grading only)", ["A_s42"]),
    ("A-R50 (ResNet-50)", ["A_s42_r50"]),
    ("A-ViT (ViT-B)", ["A_s42_vit"]),
    ("A-RF (RETFound ViT-L)", ["A_s42_rf"]),
    ("B (+ segmentation)", ["B_s42"]),
    ("C = CLOEN", ["C_s42"]),
    ("D (+ consistency)", ["D_s42"]),
    ("C-adv (group-adversarial head)", ["C_s42_adv"]),
]
WARMUP, REPS = 10, 50


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def timed(fn, dev, reps):
    for _ in range(WARMUP):
        fn()
    sync(dev)
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    sync(dev)
    return (time.perf_counter() - t) / reps * 1000.0  # ms


def profile(label, folder, dev):
    cfg = yaml.safe_load(open(folder / "config.yaml"))
    cfg["model"]["pretrained"] = False
    cfg["model"]["backbone_ckpt"] = ""
    variant = cfg["run"]["variant"]
    model = CLOEN(cfg, variant).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    size, bs = cfg["data"]["img_size"], cfg["data"]["batch_size"]
    amp = bool(cfg["train"]["amp"]) and dev.type == "cuda"
    mc = int(cfg["eval"]["mc_passes"])

    # ---- one training step (forward + backward + optimiser) at the training batch size
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    xb = torch.randn(bs, 3, size, size, device=dev)

    def train_step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, enabled=amp):
            out = model(xb)
            loss = out["grade_logits"].float().mean()
            if "seg_logits" in out:
                loss = loss + out["seg_logits"].float().mean()
            if "group_logit" in out:
                loss = loss + out["group_logit"].float().mean()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    if dev.type == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t_train = timed(train_step, dev, 20)
    mem_train = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else float("nan")
    del opt, scaler, xb

    # ---- inference at batch 1
    model.eval()
    x1 = torch.randn(1, 3, size, size, device=dev)

    @torch.no_grad()
    def infer(passes):
        with torch.autocast(dev.type, enabled=amp):
            f = model.features(x1)
        h = f["head_input"].float()
        if passes == 1:
            model.eval(); model.head(h)
        else:
            model.enable_mc_dropout()
            for _ in range(passes):
                model.head(h)
            model.eval()

    if dev.type == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t_det = timed(lambda: infer(1), dev, REPS)
    t_mc = timed(lambda: infer(mc), dev, REPS)
    mem_inf = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else float("nan")
    del model, x1
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return dict(model=label, run=folder.name, variant=variant, input=size,
                params_M=round(n_par / 1e6, 1), train_batch=bs,
                train_step_ms=round(t_train), train_mem_GB=round(mem_train, 1),
                infer_det_ms=round(t_det, 1), infer_mc_ms=round(t_mc, 1), mc_passes=mc,
                infer_mem_GB=round(mem_inf, 2))


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU only (times not comparable)"
    torch.backends.cudnn.benchmark = True
    print(f"Device: {gpu} | torch {torch.__version__} | Python {platform.python_version()}")
    rows = []
    for label, cands in RUNS:
        folder = next((OUT / c for c in cands if (OUT / c / "config.yaml").exists()), None)
        if folder is None:
            print(f"skip {label}: no run folder ({', '.join(cands)})")
            continue
        try:
            r = profile(label, folder, dev)
        except Exception as e:  # e.g. out of memory: report and continue
            print(f"FAILED {label}: {e}")
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            continue
        r["device"] = gpu
        rows.append(r)
        print(f"{label:34s} {r['params_M']:6.1f} M  train {r['train_step_ms']:5d} ms/step "
              f"{r['train_mem_GB']:4.1f} GB | infer {r['infer_det_ms']:6.1f} ms (MC {r['infer_mc_ms']:6.1f} ms)")
    if not rows:
        print("No runs found. Run this from the cloen folder (the one with outputs\\).")
        return
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    with open(OUT / "tables" / "compute.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nSaved {OUT / 'tables' / 'compute.csv'}")


if __name__ == "__main__":
    main()
