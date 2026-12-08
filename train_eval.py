"""
train_eval.py - Lightweight YOLO (nano) + Data Augmentation untuk deteksi penyakit daun tomat.

Tiga eksperimen (ablasi augmentasi) pada model yang sama:
  baseline     : tanpa augmentasi
  aug          : augmentasi online (mosaic, mixup, HSV, flip, scale, dll)
  aug_weather  : aug + salinan gambar ber-cuaca (kabut/hujan/cahaya) dari weather_aug.py

Setiap model dievaluasi di test set bersih + 5 kondisi "lingkungan nyata".
Hasil: results.csv (mAP50, mAP50-95, P, R, parameter) -> bahan tabel laporan.

Persiapan:
  pip install ultralytics opencv-python-headless pyyaml
  python weather_aug.py --root datasets/tomato --out datasets/tomato_weather
Jalankan:
  python train_eval.py --root datasets/tomato --aug-root datasets/tomato_weather --model yolo11n.pt --epochs 100
"""
import argparse
import csv
from pathlib import Path

import yaml
from ultralytics import YOLO

CONDS = ["fog", "strong_light", "low_light", "rain", "blur"]

NO_AUG = dict(mosaic=0.0, mixup=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
              degrees=0.0, translate=0.0, scale=0.0, fliplr=0.0, flipud=0.0)
AUG = dict(mosaic=1.0, mixup=0.1, hsv_h=0.02, hsv_s=0.7, hsv_v=0.5,
           degrees=10.0, translate=0.1, scale=0.5, fliplr=0.5, flipud=0.2,
           close_mosaic=10)


def make_yaml(names, train_imgs, val_imgs, path: Path):
    cfg = {"train": str(Path(train_imgs).resolve()),
           "val": str(Path(val_imgs).resolve()),
           "names": names}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(path)


def main(a):
    root, aug_root = Path(a.root), Path(a.aug_root)
    base_cfg = yaml.safe_load(open(root / "data.yaml"))
    names = base_cfg["names"]
    cfg_dir = Path(a.project) / "yaml"

    val_imgs = root / "valid" / "images"
    clean_test = root / "test" / "images"
    exps = {
        "baseline": (NO_AUG, root / "train" / "images"),
        "aug": (AUG, root / "train" / "images"),
        "aug_weather": (AUG, aug_root / "train_weather" / "images"),
    }

    rows = []
    for name, (hyp, train_imgs) in exps.items():
        print(f"\n=== TRAIN: {name} ===")
        data_yaml = make_yaml(names, train_imgs, val_imgs, cfg_dir / f"{name}.yaml")
        model = YOLO(a.model)
        model.train(data=data_yaml, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                    project=a.project, name=name, exist_ok=True, seed=a.seed, **hyp)
        best = YOLO(str(Path(a.project) / name / "weights" / "best.pt"))
        n_params = sum(p.numel() for p in best.model.parameters())

        test_sets = {"clean": clean_test}
        for c in CONDS:
            test_sets[c] = aug_root / "robust_test" / c / "images"

        for cond, imgs in test_sets.items():
            ty = make_yaml(names, train_imgs, imgs, cfg_dir / f"{name}_{cond}.yaml")
            r = best.val(data=ty, imgsz=a.imgsz, split="val", verbose=False)
            rows.append({"experiment": name, "condition": cond,
                         "precision": round(float(r.box.mp), 4),
                         "recall": round(float(r.box.mr), 4),
                         "mAP50": round(float(r.box.map50), 4),
                         "mAP50-95": round(float(r.box.map), 4),
                         "params": n_params})
            print(name, cond, rows[-1]["mAP50"])

    out_csv = Path(a.project) / "results.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nHasil disimpan: {out_csv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dataset YOLO (train/valid/test + data.yaml)")
    ap.add_argument("--aug-root", required=True, help="output weather_aug.py")
    ap.add_argument("--model", default="yolo11n.pt", help="yolo11n.pt / yolov8n.pt / yolov10n.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--project", default="runs_tomato")
    main(ap.parse_args())