"""Frozen converted-label evaluator. Uses audited matching/AP; no model execution."""

from types import SimpleNamespace

import numpy as np
import torch

from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class, box_iou

IOUV = torch.linspace(0.5, 0.95, 10)


def match(pred, gt):
    # pred: xyxy,confidence,class; gt: class,xyxy, in original-image coordinates.
    return BaseValidator.match_predictions(
        SimpleNamespace(iouv=IOUV), pred[:, 5], gt[:, 0], box_iou(gt[:, 1:5], pred[:, :4]), use_scipy=False
    ).numpy()


def evaluate(rows, targets, names):
    tp, conf, classes, truth = [], [], [], []
    fixed_tp = np.zeros(len(names))
    fixed_pred = fixed_tp.copy()
    counts = fixed_tp.copy()
    for row in rows:
        p = torch.tensor(row["predictions"], dtype=torch.float32).reshape(-1, 6)
        g = targets[row["id"]]
        tp.append(match(p, g))
        conf.append(p[:, 4].numpy())
        classes.append(p[:, 5].numpy())
        truth.append(g[:, 0].numpy())
        # Rematch at the declared operating point so low-confidence matches cannot steal GT.
        q = p[p[:, 4] >= 0.25]
        correct = match(q, g)[:, 0]
        for c in range(len(names)):
            selected = q[:, 5].numpy() == c
            fixed_tp[c] += correct[selected].sum()
            fixed_pred[c] += selected.sum()
            counts[c] += int((g[:, 0] == c).sum())
    ap_result = ap_per_class(
        np.concatenate(tp),
        np.concatenate(conf),
        np.concatenate(classes),
        np.concatenate(truth),
        names=dict(enumerate(names)),
    )
    ap, ids = ap_result[5:7]
    precision = np.divide(fixed_tp, fixed_pred, out=np.zeros_like(fixed_tp), where=fixed_pred > 0)
    recall = np.divide(fixed_tp, counts, out=np.zeros_like(fixed_tp), where=counts > 0)
    return {
        "images": len(rows),
        "ground_truth": int(counts.sum()),
        "predictions": sum(len(r["predictions"]) for r in rows),
        "map50_95": float(ap.mean()),
        "ap50": float(ap[:, 0].mean()),
        "ap75": float(ap[:, 5].mean()),
        "precision_macro_at_conf025_iou050": float(precision.mean()),
        "recall_macro_at_conf025_iou050": float(recall.mean()),
        "precision_micro_at_conf025_iou050": float(fixed_tp.sum() / max(fixed_pred.sum(), 1)),
        "recall_micro_at_conf025_iou050": float(fixed_tp.sum() / max(counts.sum(), 1)),
        "per_class": {
            str(int(c)): {
                "name": names[c],
                "gt": int(counts[c]),
                "ap50_95": float(ap[i].mean()),
                "ap50": float(ap[i, 0]),
                "ap75": float(ap[i, 5]),
                "ap_iou_vector": ap[i].tolist(),
                "precision": float(precision[c]),
                "recall": float(recall[c]),
            }
            for i, c in enumerate(ids)
        },
    }


def fixtures():
    gt = torch.tensor([[0.0, 0, 0, 10, 10]])
    cases = {
        "perfect": [[0, 0, 10, 10, 0.9, 0]],
        "empty": [],
        "wrong_class": [[0, 0, 10, 10, 0.9, 1]],
        "duplicate": [[0, 0, 10, 10, 0.9, 0], [0.1, 0.1, 10, 10, 0.8, 0]],
    }
    result = {}
    for name, pred in cases.items():
        p = torch.tensor(pred, dtype=torch.float32).reshape(-1, 6)
        m = match(p, gt)
        a = evaluate([{"id": "fixture", "predictions": pred}], {"fixture": gt}, ["class0", "class1"])
        expected = 0.995 if name in ("perfect", "duplicate") else 0.0
        assert np.isclose(a["map50_95"], expected), (name, a)
        assert m[:, 0].sum() == (1 if name in ("perfect", "duplicate") else 0)
        if name == "duplicate":
            assert m[:, 0].tolist() == [True, False]
        result[name] = {
            "pass": True,
            "ap": a["map50_95"],
            "matching": m.tolist(),
            "precision_micro": a["precision_micro_at_conf025_iou050"],
        }
    # Boundary: IoU exactly .5 is included; a wrong class never matches even at identical coordinates.
    p = torch.tensor([[0.0, 0, 20, 10, 0.9, 0]])
    assert match(p, gt)[0].tolist() == [True] + [False] * 9
    result["iou_boundary"] = {"pass": True, "iou": 0.5, "inclusive": True}
    return result
