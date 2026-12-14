"""Datasets for FGADR (train/val/test) and IDRiD (external test)."""
import os
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")  # skip the online version check (slow/hangs offline)

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

LESIONS = ["MA", "HE", "EX", "SE", "IRMA", "NV"]
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


# ----------------------------------------------------------------------------- I/O
def read_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1]
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path, shape):
    if path is None or not Path(path).exists():
        return np.zeros(shape, np.uint8)
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        m = np.array(Image.open(path).convert("L"))
    if m.shape != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (m > 0).astype(np.uint8)


def fundus_bbox(img, thr=10):
    """Bounding box of the circular fundus region (removes black borders)."""
    ys, xs = np.where(img.max(axis=2) > thr)
    if len(ys) == 0:
        return 0, 0, img.shape[0], img.shape[1]
    return ys.min(), xs.min(), ys.max() + 1, xs.max() + 1


def crop_square_resize(img, masks, size):
    """Crop to fundus, pad to square, resize. masks: HxWxL uint8 (L may be 0)."""
    y0, x0, y1, x1 = fundus_bbox(img)
    img = img[y0:y1, x0:x1]
    masks = masks[y0:y1, x0:x1]
    h, w = img.shape[:2]
    s = max(h, w)
    py, px = (s - h) // 2, (s - w) // 2
    img = cv2.copyMakeBorder(img, py, s - h - py, px, s - w - px, cv2.BORDER_CONSTANT, value=0)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    L = masks.shape[2]
    out = np.zeros((size, size, L), np.uint8)
    for c in range(L):
        m = cv2.copyMakeBorder(masks[:, :, c], py, s - h - py, px, s - w - px, cv2.BORDER_CONSTANT, value=0)
        # area interpolation keeps small lesions (MA) that nearest-neighbour would drop
        m = cv2.resize(m.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
        out[:, :, c] = (m >= 0.25).astype(np.uint8)
    return img, out


# ----------------------------------------------------------------------------- records
def _read_grade_csv(path):
    df = pd.read_csv(path, header=None)
    # drop a header row if present (second column not numeric)
    if not str(df.iloc[0, 1]).strip().lstrip("-").isdigit():
        df = df.iloc[1:]
    names = df.iloc[:, 0].astype(str).str.strip()
    grades = df.iloc[:, 1].astype(int)
    return dict(zip(names, grades))


def _find_file(folder, stem):
    for ext in IMG_EXTS:
        for e in (ext, ext.upper()):
            p = Path(folder) / f"{stem}{e}"
            if p.exists():
                return p
    return None


def build_fgadr_records(cfg):
    root = Path(cfg["paths"]["fgadr_root"])
    fc = cfg["fgadr"]
    grades = _read_grade_csv(root / fc["grade_csv"])
    img_dir = root / fc["image_dir"]
    records = []
    for name, g in grades.items():
        stem = Path(name).stem
        img = _find_file(img_dir, stem)
        if img is None:
            print(f"[warn] image not found for {name}, skipped")
            continue
        masks = {les: _find_file(root / fc["mask_dirs"][les], stem) for les in LESIONS}
        records.append(dict(id=stem, image=img, masks=masks, grade=int(g),
                            seg_avail=[1] * len(LESIONS), source="FGADR"))
    return records


def build_idrid_seg_records(cfg):
    root = Path(cfg["paths"]["idrid_root"])
    ic = cfg["idrid"]
    records = []
    for s in ic["seg_sets"]:
        img_dir = root / s["image_dir"]
        if not img_dir.exists():
            print(f"[warn] IDRiD seg folder missing: {img_dir}")
            continue
        for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS):
            masks, avail = {}, []
            for les in LESIONS:
                if les in ic["seg_mask_dirs"]:
                    masks[les] = root / s["mask_root"] / ic["seg_mask_dirs"][les] / f"{img.stem}{ic['seg_mask_suffix'][les]}"
                    avail.append(1)
                else:
                    masks[les] = None
                    avail.append(0)
            records.append(dict(id=img.stem, image=img, masks=masks, grade=-1,
                                seg_avail=avail, source="IDRiD-seg"))
    return records


def build_idrid_grade_records(cfg):
    root = Path(cfg["paths"]["idrid_root"])
    records = []
    for s in cfg["idrid"]["grade_sets"]:
        csv = root / s["csv"]
        if not csv.exists():
            print(f"[warn] IDRiD grade csv missing: {csv}")
            continue
        df = pd.read_csv(csv)
        df.columns = [c.strip() for c in df.columns]
        for _, r in df.iterrows():
            if pd.isna(r["Image name"]):
                continue
            img = _find_file(root / s["image_dir"], str(r["Image name"]).strip())
            if img is None:
                continue
            records.append(dict(id=img.stem, image=img, masks={les: None for les in LESIONS},
                                grade=int(r["Retinopathy grade"]), seg_avail=[0] * len(LESIONS),
                                source="IDRiD-grade"))
    return records


def _find_dir(root, rel):
    """Case-insensitive path lookup (DDR folder names differ between downloads)."""
    p = Path(root)
    for part in Path(rel).parts:
        if (p / part).exists():
            p = p / part
            continue
        hit = [c for c in p.iterdir() if c.name.lower() == part.lower()] if p.exists() else []
        if not hit:
            return None
        p = hit[0]
    return p


def build_ddr_grade_records(cfg, key="grade_sets", source="DDR-grade"):
    """DDR grading set: label files contain '<image name> <grade>'; grade 5 = ungradable (excluded).
    key="train_sets" gives the DDR training images (v7 multi-dataset training)."""
    root = cfg["paths"]["ddr_root"]
    records = []
    sets = cfg.get("ddr", {}).get(key)
    if not sets and key == "train_sets":        # older config.yaml without train_sets: standard DDR layout
        sets = [{"image_dir": "DR_grading/train", "labels": "DR_grading/train.txt"},
                {"image_dir": "DR_grading/valid", "labels": "DR_grading/valid.txt"}]
    for s in sets or []:
        img_dir, lab = _find_dir(root, s["image_dir"]), _find_dir(root, s["labels"])
        if img_dir is None or lab is None:
            print(f"[warn] DDR grading set missing: {s}")
            continue
        for line in open(lab):
            parts = line.split()
            if len(parts) < 2 or int(parts[1]) > 4:
                continue
            img = img_dir / parts[0]
            if not img.exists():
                img = _find_file(img_dir, Path(parts[0]).stem)
            if img is None:
                continue
            records.append(dict(id=img.stem, image=img, masks={les: None for les in LESIONS},
                                grade=int(parts[1]), seg_avail=[0] * len(LESIONS), source=source))
    return records


def build_aptos_records(cfg):
    """APTOS 2019 (Kaggle) training set: train.csv with id_code, diagnosis; images in train_images/."""
    root = Path(cfg["paths"].get("aptos_root") or "")
    csv, img_dir = root / "train.csv", root / "train_images"
    if not csv.exists() or not img_dir.exists():
        print(f"[warn] APTOS not found at {root} (need train.csv and train_images/)")
        return []
    df = pd.read_csv(csv)
    records = []
    for _, r in df.iterrows():
        img = _find_file(img_dir, str(r["id_code"]))
        if img is None:
            continue
        records.append(dict(id=str(r["id_code"]), image=img, masks={les: None for les in LESIONS},
                            grade=int(r["diagnosis"]), seg_avail=[0] * len(LESIONS), source="APTOS"))
    return records


def style_key(r):
    """Acquisition 'style' cell used by v7 sampling and style mixing: FGADR _1, FGADR _2/_3, DDR, APTOS."""
    if r["source"] == "FGADR":
        return "FGADR_1" if str(r["id"]).endswith("_1") else "FGADR_23"
    return r["source"]


# ----------------------------------------------------------------------------- v7 style augmentation
def fourier_style_mix(img, ref, beta, lam):
    """Swap the low-frequency amplitude spectrum (colour, illumination, vignetting) of img towards ref,
    keeping img's phase (vessels, lesions). Fourier domain adaptation, Yang & Soatto 2020."""
    a = img.astype(np.float32); b = ref.astype(np.float32)
    fa, fb = np.fft.fft2(a, axes=(0, 1)), np.fft.fft2(b, axes=(0, 1))
    amp_a, pha_a, amp_b = np.abs(fa), np.angle(fa), np.abs(fb)
    amp_a, amp_b = np.fft.fftshift(amp_a, axes=(0, 1)), np.fft.fftshift(amp_b, axes=(0, 1))
    h, w = a.shape[:2]
    r = max(1, int(beta * min(h, w)))
    cy, cx = h // 2, w // 2
    sl = (slice(cy - r, cy + r + 1), slice(cx - r, cx + r + 1))
    amp_a[sl] = (1 - lam) * amp_a[sl] + lam * amp_b[sl]
    amp_a = np.fft.ifftshift(amp_a, axes=(0, 1))
    out = np.real(np.fft.ifft2(amp_a * np.exp(1j * pha_a), axes=(0, 1)))
    out = np.clip(out, 0, 255)
    out[img.max(axis=2) <= 10] = 0                     # keep the black border black
    return out.astype(np.uint8)


def degrade(img, rng):
    """Random blur / sharpening / sensor noise: the _1 and _2/_3 groups also differ in sharpness and noise."""
    inside = img.max(axis=2) > 10
    f = img.astype(np.float32)
    u = rng.random()
    if u < 0.35:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.5, 2.0))
    elif u < 0.6:
        bl = cv2.GaussianBlur(f, (0, 0), rng.uniform(1.0, 3.0))
        f = f + rng.uniform(0.3, 1.0) * (f - bl)
    if rng.random() < 0.5:
        f = f + rng.normal(0, rng.uniform(2, 8), f.shape)
    f = np.clip(f, 0, 255); f[~inside] = 0
    return f.astype(np.uint8)


def build_ddr_seg_records(cfg):
    """DDR lesion segmentation set: masks for MA, HE, EX, SE (no IRMA, NV)."""
    root, dc = cfg["paths"]["ddr_root"], cfg["ddr"]
    records = []
    for s in dc["seg_sets"]:
        img_dir, mroot = _find_dir(root, s["image_dir"]), _find_dir(root, s["mask_root"])
        if img_dir is None or mroot is None:
            print(f"[warn] DDR segmentation set missing: {s}")
            continue
        for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS):
            masks, avail = {}, []
            for les in LESIONS:
                if les in dc["seg_mask_dirs"]:
                    mdir = _find_dir(mroot, dc["seg_mask_dirs"][les])
                    masks[les] = _find_file(mdir, img.stem) if mdir is not None else None
                    avail.append(1)
                else:
                    masks[les] = None
                    avail.append(0)
            records.append(dict(id=img.stem, image=img, masks=masks, grade=-1, seg_avail=avail, source="DDR-seg"))
    return records


def color_normalize(img, method):
    """Remove illumination/colour differences between cameras (applied after crop, before caching).
    graham: subtract local average colour (Ben Graham, Kaggle DR 2015), keeps lesion contrast.
    grayworld: scale each channel so the fundus has the same mean colour."""
    if method in (None, "", "none"):
        return img
    inside = img.max(axis=2) > 10
    f = img.astype(np.float32)
    if method == "graham":
        blur = cv2.GaussianBlur(f, (0, 0), img.shape[0] / 30)
        f = 4 * f - 4 * blur + 128
    elif method == "grayworld":
        m = f[inside].mean(axis=0) + 1e-6
        f = f * (m.mean() / m)
    else:
        raise ValueError(f"unknown color_norm: {method}")
    f = np.clip(f, 0, 255)
    f[~inside] = 0
    return f.astype(np.uint8)


# ----------------------------------------------------------------------------- transforms
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def get_transforms(train):
    if train:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=30, border_mode=cv2.BORDER_CONSTANT, p=0.7),
            A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
            A.CLAHE(clip_limit=2.0, p=0.2),
            A.Normalize(MEAN, STD),
            ToTensorV2(transpose_mask=True),
        ])
    return A.Compose([A.Normalize(MEAN, STD), ToTensorV2(transpose_mask=True)])


# ----------------------------------------------------------------------------- dataset
class FundusDataset(Dataset):
    def __init__(self, records, img_size, train=False, cache_dir=None, color_norm="none", style=None):
        self.records = records
        self.style = style if train else None     # dict(p_mix, beta, p_degrade) for v7 training
        if self.style:
            keys = [style_key(r) for r in records]
            self.keys = keys
            self.by_key = {k: [i for i, kk in enumerate(keys) if kk == k] for k in set(keys)}
        self.size = img_size
        self.color_norm = color_norm or "none"
        self.tf = get_transforms(train)
        sub = f"{img_size}" if self.color_norm == "none" else f"{img_size}_{self.color_norm}"
        self.cache_dir = Path(cache_dir) / sub if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.records)

    def _load(self, r):
        cpath = self.cache_dir / f"{r['source']}_{r['id']}.npz" if self.cache_dir else None
        if cpath is not None and cpath.exists():
            d = np.load(cpath)
            return d["img"], d["mask"]
        img = read_image(r["image"])
        masks = np.stack([read_mask(r["masks"][les], img.shape[:2]) for les in LESIONS], axis=2)
        img, masks = crop_square_resize(img, masks, self.size)
        img = color_normalize(img, self.color_norm)
        if cpath is not None:
            np.savez_compressed(cpath, img=img, mask=masks)
        return img, masks

    def __getitem__(self, i):
        r = self.records[i]
        img, masks = self._load(r)
        if self.style:
            rng = np.random.default_rng()
            others = [k for k in self.by_key if k != self.keys[i]]
            if others and rng.random() < self.style.get("p_mix", 0.5):
                j = int(rng.choice(self.by_key[others[rng.integers(len(others))]]))   # partner from another style cell
                ref, _ = self._load(self.records[j])
                img = fourier_style_mix(img, ref, self.style.get("beta", 0.02), rng.uniform(0.3, 1.0))
            if rng.random() < self.style.get("p_degrade", 0.5):
                img = degrade(img, rng)
        out = self.tf(image=img, mask=masks)
        return dict(
            image=out["image"].float(),
            mask=out["mask"].float(),
            seg_avail=torch.tensor(r["seg_avail"], dtype=torch.float32),
            grade=torch.tensor(r["grade"], dtype=torch.long),
            group=torch.tensor(float(r["source"] == "FGADR" and str(r["id"]).endswith("_1"))),
            id=r["id"],
        )


def split_records(records, split_csv):
    df = pd.read_csv(split_csv, dtype={"id": str})
    m = dict(zip(df["id"], df["split"]))
    out = {"train": [], "val": [], "test": []}
    for r in records:
        if r["id"] in m:
            out[m[r["id"]]].append(r)
    return out
