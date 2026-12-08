"""
weather_aug.py - Augmentasi kondisi lingkungan nyata (kabut, hujan, cahaya kuat,
cahaya redup, blur gerak) untuk dataset format YOLO.

Semua transformasi bersifat fotometrik, jadi label bounding box TIDAK berubah
(label cukup disalin).

Output:
  <out>/robust_test/<kondisi>/{images,labels}   -> test set yang "dirusak" (untuk uji ketahanan)
  <out>/train_weather/{images,labels}           -> train asli + salinan ber-cuaca (untuk training)

Contoh:
  python weather_aug.py --root datasets/tomato --out datasets/tomato_weather --frac 0.3
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def fog(img, rng):
    # Model hamburan atmosfer: I = J*t + A*(1-t), t dalam [0.2, 0.8]
    t = rng.uniform(0.2, 0.8)
    A = rng.uniform(0.7, 1.0) * 255
    out = img.astype(np.float32) * t + A * (1 - t)
    return np.clip(out, 0, 255).astype(np.uint8)


def strong_light(img, rng):
    gain = rng.uniform(1.4, 1.9)
    out = img.astype(np.float32) * gain + rng.uniform(10, 40)
    return np.clip(out, 0, 255).astype(np.uint8)


def low_light(img, rng):
    gamma = rng.uniform(1.8, 2.8)
    out = 255.0 * (img.astype(np.float32) / 255.0) ** gamma
    return np.clip(out, 0, 255).astype(np.uint8)


def rain(img, rng):
    h, w = img.shape[:2]
    layer = np.zeros((h, w), np.uint8)
    n = int(rng.uniform(0.0003, 0.0008) * h * w)
    for _ in range(n):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        length = int(rng.integers(10, 25))
        cv2.line(layer, (x, y), (x + 3, y + length), 255, 1)
    layer = cv2.GaussianBlur(layer, (3, 3), 0).astype(np.float32)
    out = img.astype(np.float32) * 0.85 + layer[..., None] * 0.5
    return np.clip(out, 0, 255).astype(np.uint8)


def blur(img, rng):
    k = int(rng.choice([5, 7, 9]))
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    angle = float(rng.uniform(0, 180))
    m = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, m, (k, k))
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(img, -1, kernel)


CONDITIONS = {
    "fog": fog,
    "strong_light": strong_light,
    "low_light": low_light,
    "rain": rain,
    "blur": blur,
}


def list_images(d: Path):
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)


def label_of(img_path: Path):
    return img_path.parent.parent / "labels" / (img_path.stem + ".txt")


def build_robust_test(root: Path, out: Path, split: str, seed: int):
    # Nama file dipendekkan (img00001) agar path tidak melewati batas 260 karakter Windows.
    src = root / split / "images"
    files = list_images(src)
    for cond, fn in CONDITIONS.items():
        rng = np.random.default_rng(seed)
        d_img = out / "robust_test" / cond / "images"
        d_lbl = out / "robust_test" / cond / "labels"
        d_img.mkdir(parents=True, exist_ok=True)
        d_lbl.mkdir(parents=True, exist_ok=True)
        n_ok = 0
        for i, p in enumerate(files):
            img = cv2.imread(str(p))
            if img is None:
                print(f"  [lewati] gagal membaca: {p.name[:60]}...")
                continue
            name = f"img{i:05d}"
            if not cv2.imwrite(str(d_img / f"{name}.jpg"), fn(img, rng)):
                print(f"  [lewati] gagal menulis: {name}")
                continue
            lb = label_of(p)
            if lb.exists():
                shutil.copy(lb, d_lbl / f"{name}.txt")
            n_ok += 1
        print(f"[robust_test] {cond}: {n_ok}/{len(files)} gambar")


def build_train_weather(root: Path, out: Path, frac: float, seed: int):
    src = root / "train" / "images"
    dst_i = out / "train_weather" / "images"
    dst_l = out / "train_weather" / "labels"
    dst_i.mkdir(parents=True, exist_ok=True)
    dst_l.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    fns = list(CONDITIONS.values())
    n_aug = 0
    for i, p in enumerate(list_images(src)):
        name = f"tr{i:05d}"
        shutil.copy(p, dst_i / f"{name}{p.suffix.lower()}")
        lb = label_of(p)
        if lb.exists():
            shutil.copy(lb, dst_l / f"{name}.txt")
        if rng.random() < frac and lb.exists():
            img = cv2.imread(str(p))
            if img is None:
                continue
            fn = fns[int(rng.integers(0, len(fns)))]
            if cv2.imwrite(str(dst_i / f"{name}_wx.jpg"), fn(img, rng)):
                shutil.copy(lb, dst_l / f"{name}_wx.txt")
                n_aug += 1
    print(f"[train_weather] {n_aug} gambar ber-cuaca ditambahkan")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder dataset YOLO (berisi train/ valid/ test/)")
    ap.add_argument("--out", required=True, help="folder output")
    ap.add_argument("--split", default="test", help="split untuk robust test set")
    ap.add_argument("--frac", type=float, default=0.3, help="proporsi gambar train yang diberi cuaca")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    build_robust_test(root, out, a.split, a.seed)
    build_train_weather(root, out, a.frac, a.seed)