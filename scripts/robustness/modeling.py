"""Native sparse detector, fixed-assignment losses and explicitly adaptive attacks."""

import contextlib
import hashlib
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ultralytics.nn.mixture_loss import initialize_mixture_loss_ema_buffer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.nms import non_max_suppression

REPO = Path(__file__).resolve().parents[2]
LAYERS = (3, 6, 9, 12)
NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "little") % 2**63


class HardForwardDenseBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hard, dense):
        return hard

    @staticmethod
    def backward(ctx, gradient):
        return None, gradient


class RegionalCorrection(nn.Module):
    """Correct a fixed fraction of high-variation tiles; no labels at inference."""

    def __init__(self, channels, fraction=0.25, tile=4):
        super().__init__()
        rank = channels // 16
        self.down = nn.Conv2d(channels, rank, 1, bias=False)
        self.spatial = nn.Conv2d(rank, rank, 3, padding=1, groups=rank, bias=False)
        self.up = nn.Conv2d(rank, channels, 1, bias=False)
        nn.init.zeros_(self.up.weight)
        self.fraction, self.tile, self.bpda = fraction, tile, False

    def transform(self, x):
        return self.up(F.silu(self.spatial(self.down(x))))

    def forward(self, x):
        b, c, h, w = x.shape
        t = self.tile
        assert h % t == w % t == 0
        nh, nw = h // t, w // t
        tiles = x.reshape(b, c, nh, t, nw, t).permute(0, 2, 4, 1, 3, 5).reshape(b, nh * nw, c, t, t)
        # The score is a hypothesis about feature risk, not an adversarial detector.
        score = tiles.detach().var(dim=(-1, -2), unbiased=False).mean(-1)
        k = max(1, math.ceil(self.fraction * nh * nw))
        idx = score.argsort(dim=1, descending=True, stable=True)[:, :k]
        index = idx[:, :, None, None, None].expand(-1, -1, c, t, t)
        selected = tiles.gather(1, index).reshape(b * k, c, t, t)
        corrected = self.transform(selected).reshape(b, k, c, t, t)
        delta = torch.zeros_like(tiles).scatter(1, index, corrected)
        if self.bpda and torch.is_grad_enabled():
            # Exact hard forward, dense tile-correction surrogate derivative.
            dense = self.transform(tiles.reshape(-1, c, t, t)).reshape_as(tiles)
            delta = HardForwardDenseBackward.apply(delta.detach(), dense)
        delta = delta.reshape(b, nh, nw, c, t, t).permute(0, 3, 1, 4, 2, 5).reshape_as(x)
        return x + delta

    def macs(self, h, w):
        k = max(1, math.ceil(self.fraction * (h // self.tile) * (w // self.tile)))
        c, r = self.down.in_channels, self.down.out_channels
        return k * self.tile**2 * (2 * c * r + 9 * r)


def _correct(block, args):
    return (block.robust_correction(args[0]),)


def build(checkpoint, arm, cfg, device="cuda"):
    torch.manual_seed(cfg["seed"])
    model = DetectionModel(
        str(REPO / "ultralytics/cfg/models/master/v0/det/yolo-master-esmoe-n-visdrone.yaml"), ch=3, nc=10, verbose=False
    )
    initialize_mixture_loss_ema_buffer(model)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert len(state) == 840
    model.load_state_dict(state, strict=True)
    if arm == "regional_margin_at":
        for i in (3, 6):
            block = model.model[i]
            block.add_module(
                "robust_correction", RegionalCorrection(block.in_channels, cfg["correction_fraction"], cfg["tile_size"])
            )
            block.register_forward_pre_hook(_correct)
    model.float().eval().to(device)
    model.names = dict(enumerate(NAMES))
    for i in LAYERS:
        block = model.model[i]
        assert block.top_k == 2 and block.use_sparse_inference and block.use_top_k
        block.dynamic_threshold = 0.4
    for name, p in model.named_parameters():
        p.requires_grad_("dfl.conv" not in name)
    return model


def sample(row, device):
    x = torch.from_numpy(np.load(row["cache"], allow_pickle=False)).to(device).float().unsqueeze(0) / 255
    labels = torch.tensor(row["target_padded"], dtype=torch.float32, device=device).reshape(-1, 5)
    batch = {
        "cls": labels[:, :1],
        "bboxes": labels[:, 1:],
        "batch_idx": torch.zeros(len(labels), dtype=torch.long, device=device),
    }
    return x, batch


class Objective:
    def __init__(self, model):
        proxy = SimpleNamespace(
            parameters=model.parameters,
            model=model.model,
            args=SimpleNamespace(box=7.5, cls=0.5, dfl=1.5, stal_mode="fixed"),
        )
        self.criterion = v8DetectionLoss(proxy, tal_topk=10)

    def freeze(self, raw, batch):
        captured = []
        hook = self.criterion.assigner.register_forward_hook(
            lambda mod, args, out: captured.append(tuple(v.detach().clone() for v in out))
        )
        try:
            with torch.no_grad():
                parts, native, _ = self.criterion.get_assigned_targets_and_loss(raw, batch)
        finally:
            hook.remove()
        self.labels, self.boxes, self.scores, self.fg, self.gtidx = captured[0]
        self.anchors, self.strides = (v.detach().clone() for v in parts[3:])
        self.D = self.scores.sum().clamp_min(1).detach()
        self.imgsz = raw["boxes"].new_tensor([640.0, 640.0])
        with torch.no_grad():
            _, terms = self.value(raw)
        assert torch.allclose(terms, native, atol=1e-5, rtol=1e-5), (terms, native)

    def decoded(self, raw):
        dist = raw["boxes"].permute(0, 2, 1).contiguous()
        logits = raw["scores"].permute(0, 2, 1).contiguous()
        boxes = self.criterion.bbox_decode(self.anchors, dist)
        return dist, logits, boxes

    def value(self, raw, kind="combined"):
        dist, logits, boxes = self.decoded(raw)
        cls = self.criterion.bce(logits, self.scores).sum() / self.D
        box = dfl = dist.sum() * 0
        if bool(self.fg.any()):
            box, dfl = self.criterion.bbox_loss(
                dist,
                boxes,
                self.anchors,
                self.boxes / self.strides,
                self.scores,
                self.D,
                self.fg,
                self.imgsz,
                self.strides,
            )
        terms = torch.stack([box * 7.5, cls * 0.5, dfl * 1.5])
        loss = terms.sum() if kind == "combined" else cls
        if not bool(torch.isfinite(terms).all()):
            raise FloatingPointError("Nonfinite detection objective")
        return loss, terms

    def margin(self, raw, cfg):
        """Object-balanced classification/rival/IoU margins on frozen teacher supports."""
        _, logits, boxes = self.decoded(raw)
        if not bool(self.fg.any()):
            return logits.sum() * 0
        s = logits[self.fg]
        labels = self.labels[self.fg].long()
        positive = s.gather(1, labels[:, None]).squeeze(1)
        rivals = s.masked_fill(F.one_hot(labels, s.shape[-1]).bool(), -float("inf")).amax(-1)
        class_loss = F.relu(cfg["classification_margin"] - positive + rivals)
        class_loss = class_loss + F.relu(math.log(0.25 / 0.75) + cfg["classification_margin"] - positive)
        p = (boxes * self.strides)[self.fg]
        g = self.boxes[self.fg]
        inter = (torch.minimum(p[:, 2:], g[:, 2:]) - torch.maximum(p[:, :2], g[:, :2])).clamp_min(0).prod(-1)
        pa = (p[:, 2:] - p[:, :2]).clamp_min(0).prod(-1)
        ga = (g[:, 2:] - g[:, :2]).clamp_min(0).prod(-1)
        iou = inter / (pa + ga - inter).clamp_min(1e-7)
        loc = torch.stack([F.relu(t - iou) for t in cfg["iou_targets"]]).mean(0)
        # Center/scale term preserves a gradient if IoU is zero.
        loc = loc + 0.1 * ((p - g).abs() / (g[:, 2:] - g[:, :2]).clamp_min(1).repeat(1, 2)).mean(-1)
        ids = self.gtidx[self.fg]
        return torch.stack([(class_loss[ids == i] + loc[ids == i]).mean() for i in ids.unique()]).mean()


class Domain:
    def __init__(self, x, prep, epsilon):
        self.x, self.eps = x, epsilon / 255
        self.mask = torch.zeros_like(x, dtype=torch.bool)
        left, _, top, _ = prep["padding_lrtb"]
        w, h = prep["resized_wh"]
        self.mask[:, :, top : top + h, left : left + w] = True
        lo, hi = (x.double() - self.eps).clamp(0, 1), (x.double() + self.eps).clamp(0, 1)
        low, high = lo.float(), hi.float()
        self.low = torch.where(low.double() < lo, torch.nextafter(low, torch.full_like(low, float("inf"))), low)
        self.high = torch.where(high.double() > hi, torch.nextafter(high, torch.full_like(high, -float("inf"))), high)

    def project(self, z):
        return torch.where(self.mask, torch.maximum(self.low, torch.minimum(self.high, z)), self.x).detach()

    def validate(self, z):
        delta = (z.double() - self.x.double()).abs()
        assert torch.isfinite(z).all() and float(delta.max()) <= self.eps
        assert float(z.min()) >= 0 and float(z.max()) <= 1
        assert torch.equal(z[~self.mask], self.x[~self.mask])
        return {"linf": float(delta.max()), "padding_exact": True}


@contextlib.contextmanager
def backward_surrogate(model, enabled):
    modules = [m for m in model.modules() if isinstance(m, RegionalCorrection)]
    previous = [m.bpda for m in modules]
    for m in modules:
        m.bpda = enabled
    try:
        yield
    finally:
        for m, old in zip(modules, previous):
            m.bpda = old


def pgd(
    model,
    obj,
    x,
    prep,
    epsilon,
    steps,
    starts,
    seed,
    kind="combined",
    alpha=None,
    cfg=None,
    bpda=False,
    margin_obj=None,
):
    domain = Domain(x, prep, epsilon)
    best = x.detach().clone()
    trace = []

    def value(raw):
        base, terms = obj.value(raw, "combined" if kind == "margin" else kind)
        if kind == "margin":
            base = 0.5 * base + cfg["margin_weight"] * (margin_obj or obj).margin(raw, cfg)
        return base, terms

    with torch.no_grad():
        j, _ = value(model(x)[1])
        bestj = float(j)
    selected = [-1, 0]
    with backward_surrogate(model, bpda):
        for start in range(starts):
            gen = torch.Generator(device=x.device).manual_seed(seed + start)
            z = (
                x.clone()
                if starts > 1 and start == 0
                else domain.project(x + (2 * torch.rand(x.shape, device=x.device, generator=gen) - 1) * domain.eps)
            )
            for step in range(steps + 1):
                z = z.detach().requires_grad_(step < steps)
                with torch.set_grad_enabled(step < steps):
                    j, _terms = value(model(z)[1])
                val = float(j.detach())
                if not math.isfinite(val):
                    raise FloatingPointError("Nonfinite attack objective")
                if val > bestj:
                    bestj, best, selected = val, z.detach().clone(), [start, step]
                trace.append([start, step, val, bestj])
                if step < steps:
                    (grad,) = torch.autograd.grad(j, z)
                    if not bool(torch.isfinite(grad).all()) or not bool(grad[domain.mask].abs().sum() > 0):
                        raise FloatingPointError("Zero/nonfinite attack gradient; robustness cannot be assessed")
                    z = domain.project(z.detach() + (alpha if alpha is not None else domain.eps / 4) * grad.sign())
    return best, {
        "objective": kind,
        "bpda": bpda,
        "best_j": bestj,
        "selected": selected,
        "constraints": domain.validate(best),
        "trajectory": trace,
    }


class Warnings(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def postprocess(decoded, prep, cap):
    handler = Warnings()
    LOGGER.addHandler(handler)
    try:
        p = non_max_suppression(
            decoded.detach().clone(),
            conf_thres=0.001,
            iou_thres=0.7,
            classes=None,
            agnostic=False,
            multi_label=True,
            labels=(),
            max_det=cap,
            nc=10,
            max_time_img=10,
            max_nms=30000,
            max_wh=7680,
            rotated=False,
            end2end=False,
        )[0].clone()
    finally:
        LOGGER.removeHandler(handler)
    assert not any("time limit" in x.lower() for x in handler.messages), handler.messages
    left, _, top, _ = prep["padding_lrtb"]
    w, h = prep["original_wh"]
    p[:, [0, 2]] = ((p[:, [0, 2]] - left) / prep["nominal_gain"]).clamp(0, w)
    p[:, [1, 3]] = ((p[:, [1, 3]] - top) / prep["nominal_gain"]).clamp(0, h)
    assert bool(torch.isfinite(p).all())
    return p.cpu().tolist()


@contextlib.contextmanager
def dispatch_counts(model):
    costs, calls, handles = [], [], []
    for layer in LAYERS:
        for eid, expert in enumerate(model.model[layer].experts):

            def before(mod, args, l=layer, e=eid):
                b, c, h, w = args[0].shape
                kernel = (3, 5, 7, 9)[e]
                costs.append(b * h * w * (c * kernel**2 + c**2))
                calls.append([l, e, b])

            handles.append(expert.register_forward_pre_hook(before))
    record = {"costs": costs, "calls": calls}
    try:
        yield record
    finally:
        for handle in handles:
            handle.remove()
