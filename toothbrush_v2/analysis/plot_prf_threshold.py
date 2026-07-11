# analysis/plot_prf_threshold.py
import sys, json
from pathlib import Path

import numpy as np
import matplotlib

# Force headless backend so no GUI / Qt is needed.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.evaluate import preprocess, iou_box  # reuse helpers
from training.dataset import ToothbrushDataset
from training.model import ToothbrushDetector
import torch
import cv2


def load_model(ckpt_path, img_size=224, device="cpu"):
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model_state_dict"]
    model = ToothbrushDetector(backbone="mobilenet", pretrained=False, img_size=img_size)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def collect_preds_gts(model, ds, img_size=224, device="cpu"):
    preds, gts = [], []
    for img_path, ann_path in ds.samples:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        x = preprocess(img, img_size)
        x = torch.from_numpy(np.expand_dims(x, 0)).to(device)
        with torch.no_grad():
            p = model(x)[0].cpu().numpy()  # [xc,yc,w,h,conf]
        preds.append(p)
        # load GT in center/width/height form to reuse iou_box
        with open(ann_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    _, xc, yc, w, h = map(float, parts[:5])
                    gts.append([xc, yc, w, h])
                    break
    return np.array(preds), np.array(gts)


def metrics_for_threshold(preds, gts, conf_th, iou_th):
    tp = fp = fn = 0
    for p, g in zip(preds, gts):
        box_p, c = p[:4], float(p[4])
        if c < conf_th:
            fn += 1  # treat as miss
            continue
        iou = iou_box(box_p, g)
        if iou >= iou_th:
            tp += 1
        else:
            fp += 1
    fn += max(0, len(gts) - (tp + fn))  # in case of mismatches
    prec = tp / (tp + fp + 1e-6)
    rec = tp / (tp + fn + 1e-6)
    f1 = 2 * prec * rec / (prec + rec + 1e-6)
    return prec, rec, f1


def main():
    ckpt = "checkpoints/best_model.pth"
    img_dir = "data/dataset_224_gray/test/images"
    ann_dir = "data/dataset_224_gray/test/labels"
    img_size = 224
    iou_th = 0.5

    ds = ToothbrushDataset(img_dir, ann_dir, img_size=img_size, grayscale=True, is_training=False)
    model = load_model(ckpt, img_size=img_size)
    preds, gts = collect_preds_gts(model, ds, img_size=img_size)

    ths = np.linspace(0.1, 0.9, 17)
    P, R, F1 = [], [], []
    for t in ths:
        p, r, f1 = metrics_for_threshold(preds, gts, t, iou_th)
        P.append(p); R.append(r); F1.append(f1)

    plt.figure()
    plt.plot(ths, P, label="Precision")
    plt.plot(ths, R, label="Recall")
    plt.plot(ths, F1, label="F1")
    plt.xlabel("Confidence threshold")
    plt.ylabel("Score")
    plt.grid(True)
    plt.legend()
    plt.title("Precision / Recall / F1 vs threshold")
    plt.tight_layout()
    out_path = Path(__file__).resolve().parent / "prf_vs_threshold.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()