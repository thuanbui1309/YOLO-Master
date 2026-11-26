"""One-command, resumable server experiment. Importing this module never trains."""

import argparse
import csv
import hashlib
import html
import io
import json
import math
import os
import shutil
import signal
import subprocess
import tarfile
import time
import traceback
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("YOLO_AUTOINSTALL", "False")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch

from . import metrics
from .assets import prepare
from .modeling import (
    NAMES,
    REPO,
    Objective,
    build,
    dispatch_counts,
    pgd,
    postprocess,
    sample,
    seed_for,
)
from .storage import load_reference, save_adversarial

STOP = False


def request_stop(signum, frame):
    global STOP
    STOP = True


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".pending")
    with temp.open("w") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def save_tensor(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pending")
    with temp.open("wb") as f:
        torch.save(data, f)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def append(path, data):
    with Path(path).open("a") as f:
        f.write(json.dumps(data, allow_nan=False) + "\n")
        f.flush()


class Observer:
    def __init__(self, root):
        self.root = root
        self.started = time.time()

    def __call__(self, stage, message, **fields):
        row = {
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "stage": stage,
            "message": message,
            "pid": os.getpid(),
            **fields,
        }
        atomic_json(self.root / "status.json", row)
        append(self.root / "events.jsonl", row)
        color = "\033[31;1m" if stage in ("FAILED", "STOPPED") else "\033[32;1m" if stage == "DONE" else "\033[36;1m"
        details = " ".join(f"{k}={v}" for k, v in fields.items() if isinstance(v, (str, int, float)))
        print(f"{color}[{stage}]\033[0m {message} {details}", flush=True)


def disk_status(root, emit):
    # GNU du counts shared cache/environment hardlinks once within this tree.
    used_kb = int(subprocess.check_output(["du", "-sk", str(root)], text=True).split()[0])
    emit(
        "DISK",
        "Runtime storage; shared hardlinks counted once",
        used_gb=round(used_kb * 1024 / 1e9, 3),
        free_gb=round(shutil.disk_usage(root).free / 1e9, 3),
    )


def check_stop():
    if STOP:
        raise InterruptedError(
            "Requested stop; committed checkpoint/evaluation rows preserved. Run the same command to resume."
        )


def source_fingerprint():
    paths = sorted((REPO / "ultralytics").rglob("*.py")) + sorted((REPO / "ultralytics").rglob("*.yaml"))
    paths += sorted((REPO / "scripts/robustness").glob("*.py"))
    paths += [REPO / "scripts/robustness/protocol.json", REPO / "scripts/robustness/requirements.lock"]
    return {str(p.relative_to(REPO)): digest(p) for p in paths}


def wait_for_gpu(root, emit):
    """Wait for the existing admission reserve without changing the experiment."""
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        raise RuntimeError("CUDA unavailable. This server experiment requires a working NVIDIA driver/GPU.")
    required = 6 * 1024**3
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
    lock_path = root / "device-lock.json"
    has_results = any((root / "results").rglob("identity.json")) or any((root / "results").rglob("*.pt"))
    if has_results and not lock_path.exists():
        raise RuntimeError("Existing results are missing their GPU identity lock; refusing to change devices.")
    # --prepare-only freezes sources on CPU but has no GPU identity yet. With
    # no evaluation/checkpoint to preserve, its first GPU selection is valid.
    established = has_results or ((root / "protocol-lock.json").exists() and lock_path.exists())
    selected = None
    if established:
        selected = json.loads(lock_path.read_text())
        if selected["visible_devices"] != visible:
            raise RuntimeError("CUDA_VISIBLE_DEVICES changed since the frozen run")
        device_id = selected["index"]
        if not 0 <= device_id < torch.cuda.device_count():
            raise RuntimeError("Previously selected GPU is unavailable")
        properties = torch.cuda.get_device_properties(device_id)
        if selected["uuid"] != str(getattr(properties, "uuid", properties.name)):
            raise RuntimeError("Selected GPU identity changed")
    # Old versions wrote this lock even when startup failed. Without a frozen
    # protocol/evaluation/checkpoint it is provisional and may be reselected.
    indices = [selected["index"]] if selected is not None else list(range(torch.cuda.device_count()))
    while True:
        check_stop()
        candidates = []
        for index in indices:
            free, total = torch.cuda.mem_get_info(index)
            candidates.append((free, index, total))
        eligible = [entry for entry in candidates if entry[2] >= required]
        if not eligible:
            raise RuntimeError("Visible GPU capacity is below the configured 6 GiB reserve; use a larger GPU.")
        free, device_id, total = max(eligible)
        properties = torch.cuda.get_device_properties(device_id)
        fields = {
            "gpu_index": device_id,
            "gpu_name": properties.name,
            "free_gib": round(free / 1024**3, 2),
            "total_gib": round(total / 1024**3, 2),
            "required_free_gib": 6,
        }
        if free >= required:
            emit("GPU", "GPU has the configured free-memory reserve", **fields)
            return {
                "index": device_id,
                "visible_devices": visible,
                "uuid": str(getattr(properties, "uuid", properties.name)),
            }
        emit("WAIT_GPU", "Waiting for free VRAM; automatic retry in 30 seconds", **fields)
        for _ in range(30):
            check_stop()
            time.sleep(1)


def preflight(root, emit, cpu=False):
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    if not cpu:
        # Reject changed experiment code before an indefinite resource wait.
        protocol_path = root / "protocol-lock.json"
        if protocol_path.exists():
            previous = json.loads(protocol_path.read_text())
            cfg = json.loads(Path(__file__).with_name("protocol.json").read_text())
            if previous != {"protocol": cfg, "sources": source_fingerprint()}:
                raise RuntimeError("Frozen sources/protocol changed. Preserve old run; use its original checkout.")
        selected = wait_for_gpu(root, emit)
        torch.cuda.set_device(selected["index"])
        x = torch.ones(8, 8, device="cuda")
        assert float((x @ x).sum()) == 512
        torch.cuda.synchronize()
        atomic_json(root / "device-lock.json", selected)
    import cv2
    import torchvision

    import ultralytics

    assert Path(ultralytics.__file__).resolve().is_relative_to(REPO)
    info = {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "cuda_build": torch.version.cuda,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "gpu": None if cpu else torch.cuda.get_device_name(),
        "gpu_index": None if cpu else torch.cuda.current_device(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
        "source": source_fingerprint(),
        "evaluator_fixtures": metrics.fixtures(),
    }
    atomic_json(root / "environment.json", info)
    emit("PREFLIGHT", "Imports, evaluator and runtime passed", gpu=info["gpu"] or "CPU self-test")
    return info


def evaluate(model, rows, folder, cfg, emit, attack="clean", steps=0, starts=1, bpda=False):
    """Atomic per-image records allow exact evaluation continuation after interruption."""
    folder.mkdir(parents=True, exist_ok=True)
    identity = {
        "model_state_sha256": state_digest(model),
        "rows": [r["id"] for r in rows],
        "input_hashes": [r["input_sha256"] if "input_sha256" in r else digest(r["cache"]) for r in rows],
        "protocol": cfg,
        "attack": attack,
        "steps": steps,
        "starts": starts,
        "bpda": bpda,
        "gpu": str(next(model.parameters()).device),
        "torch": torch.__version__,
    }
    identity_path = folder / "identity.json"
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == identity, f"Evaluation identity changed: {folder}"
    else:
        assert not (folder / "metrics.json").exists() and not (folder / "images").exists()
        atomic_json(identity_path, identity)
    target = folder / "metrics.json"
    if target.exists():
        return json.loads(target.read_text())
    obj = Objective(model)
    for ordinal, row in enumerate(rows, 1):
        path = folder / "images" / (row["id"] + ".json")
        if path.exists():
            continue
        check_stop()
        x, batch = sample(row, next(model.parameters()).device)
        with torch.no_grad():
            decoded, raw = model(x)
        attack_meta = None
        if attack != "clean":
            obj.freeze(raw, batch)
            z, attack_meta = pgd(
                model,
                obj,
                x,
                row["prep"],
                cfg["epsilon"],
                steps,
                starts,
                seed_for(cfg["evaluation_seed"], row["id"]),
                kind=attack,
                cfg=cfg,
                bpda=bpda,
            )
            with torch.no_grad():
                decoded, _ = model(z)
            attack_meta["tensor_storage"] = save_adversarial(
                folder / "adversarial" / (row["id"] + ".npz"), z.detach().cpu().numpy(), load_reference(row)
            )
            attack_meta["tensor_storage"]["reference_normalization"] = "uint8-float32-div255-cpu"
            attack_meta["tensor_storage"]["attack_clean_sha256"] = hashlib.sha256(
                x.detach().cpu().numpy().tobytes()
            ).hexdigest()
        predictions = {str(cap): postprocess(decoded, row["prep"], cap) for cap in (300, 500)}
        atomic_json(path, {"id": row["id"], "predictions": predictions, "attack": attack_meta})
        if ordinal % 4 == 0 or ordinal == 1 or ordinal == len(rows):
            emit("EVAL", folder.name, image=ordinal, total=len(rows), attack=attack, steps=steps)
    records = [json.loads((folder / "images" / (r["id"] + ".json")).read_text()) for r in rows]
    targets = {r["id"]: torch.tensor(r["gt_original"], dtype=torch.float32).reshape(-1, 5) for r in rows}
    results = {
        str(cap): metrics.evaluate(
            [{"id": r["id"], "predictions": r["predictions"][str(cap)]} for r in records], targets, NAMES
        )
        for cap in (300, 500)
    }
    atomic_json(target, results)
    emit("METRIC", folder.name, map_percent=round(100 * results["300"]["map50_95"], 5), images=len(rows))
    return results


def benchmark(model, rows, folder, emit, reference=None):
    path = folder / "efficiency.json"
    if path.exists():
        return json.loads(path.read_text())
    device = next(model.parameters()).device
    xs = [sample(r, device)[0] for r in rows]
    with torch.no_grad():
        for _ in range(3):
            for x in xs:
                model(x)
        times, reference_times, macs, counts = [], [], [], []
        if reference is not None:
            for _ in range(3):
                for x in xs:
                    reference(x)
        # Separate timed forward from instrumented dispatch accounting.
        for repeat in range(5):
            for x in xs:
                pair = [(model, times)] if reference is None else [(model, times), (reference, reference_times)]
                if repeat % 2:
                    pair.reverse()
                for detector, readings in pair:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    detector(x)
                    torch.cuda.synchronize()
                    readings.append(1000 * (time.perf_counter() - start))
        for x in xs:
            with dispatch_counts(model) as observed:
                model(x)
            cost = 3669363488 + sum(observed["costs"])
            for layer, spatial in ((3, 160), (6, 80)):
                correction = getattr(model.model[layer], "robust_correction", None)
                if correction is not None:
                    cost += correction.macs(spatial, spatial)
            macs.append(cost)
            counts.append(observed["calls"])
    result = {
        "forward_median_ms": float(np.median(times)),
        "forward_p95_ms": float(np.percentile(times, 95)),
        "measured_forward_ms": times,
        "mean_macs": float(np.mean(macs)),
        "mac_scope": "convolution/matmul MAC ledger; excludes tile scoring, sorting, gather/scatter; latency includes them",
        "actual_expert_calls": counts,
        "parameters": sum(p.numel() for p in model.parameters()),
        "batch": 1,
        "images": len(xs),
        "precision": "FP32",
        "includes_preprocess_nms": False,
    }
    if reference_times:
        reference_macs = []
        with torch.no_grad():
            for x in xs:
                with dispatch_counts(reference) as observed:
                    reference(x)
                reference_macs.append(3669363488 + sum(observed["costs"]))
        result["paired_native_ms"] = float(np.median(reference_times))
        result["paired_latency_overhead"] = result["forward_median_ms"] / result["paired_native_ms"] - 1
        result["paired_native_macs"] = float(np.mean(reference_macs))
        result["paired_mac_overhead"] = result["mean_macs"] / result["paired_native_macs"] - 1
    atomic_json(path, result)
    emit(
        "SPEED",
        folder.name,
        median_ms=round(result["forward_median_ms"], 3),
        macs_g=round(result["mean_macs"] / 1e9, 4),
    )
    return result


def state_digest(model):
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str(tensor.dtype).encode())
        h.update(str(list(tensor.shape)).encode())
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train(arm, data, cfg, root, emit, fingerprint):
    folder = root / "results" / arm
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / "final.pt"
    model = build(data["checkpoint"], arm, cfg)
    completion = folder / "training-complete.json"
    if final.exists() and completion.exists():
        assert json.loads(completion.read_text())["checkpoint_sha256"] == digest(final)
        model.load_state_dict(torch.load(final, map_location="cpu", weights_only=True), strict=True)
        return model
    initial = cpu_state(model)
    teacher = build(data["checkpoint"], "native", cfg).requires_grad_(False) if "margin" in arm else None
    original = [p for n, p in model.named_parameters() if p.requires_grad and "robust_correction" not in n]
    added = [p for n, p in model.named_parameters() if p.requires_grad and "robust_correction" in n]
    groups = [{"params": original, "lr": cfg["lr"], "initial_lr": cfg["lr"]}]
    if added:
        groups.append({"params": added, "lr": cfg["correction_lr"], "initial_lr": cfg["correction_lr"]})
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    obj, teacher_obj = Objective(model), Objective(model) if teacher is not None else None
    rows = data["train_rows"]
    total = cfg["epochs"] * math.ceil(len(rows) / cfg["accumulate"])
    epoch = cursor = step = seen = 0
    prior_seconds = 0.0
    resume = folder / "latest.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        assert state["fingerprint"] == fingerprint, "Source/protocol changed; refusing inconsistent resume"
        model.load_state_dict(state["model"], strict=True)
        opt.load_state_dict(state["optimizer"])
        epoch, cursor, step, seen = (state[k] for k in ("epoch", "cursor", "step", "seen"))
        prior_seconds = state["seconds"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state
        emit("RESUME", arm, epoch=epoch + 1, update=step, cursor=cursor)
    began, log_time = time.perf_counter(), 0.0

    def checkpoint():
        save_tensor(
            resume,
            {
                "model": cpu_state(model),
                "optimizer": opt.state_dict(),
                "epoch": epoch,
                "cursor": cursor,
                "step": step,
                "seen": seen,
                "fingerprint": fingerprint,
                "seconds": prior_seconds + time.perf_counter() - began,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
            },
        )
        emit("CHECKPOINT", arm, epoch=epoch + 1, update=step, total_updates=total)

    if not resume.exists():
        checkpoint()
    dev = [r for i in cfg["development_ids"] for r in data["val_rows"] if r["id"] == i]
    while epoch < cfg["epochs"]:
        order = np.random.default_rng(cfg["seed"] + epoch).permutation(len(rows)).tolist()
        # cursor=len(rows) means training finished but pending epoch evaluation must resume.
        while cursor < len(rows):
            if STOP:
                checkpoint()
                check_stop()
            window = [rows[i] for i in order[cursor : cursor + cfg["accumulate"]]]
            opt.zero_grad(set_to_none=True)
            values, foreground, normalizers, margins = [], [], [], []
            for row in window:
                x, batch = sample(row, "cuda")
                with torch.no_grad():
                    _, raw = model(x)
                obj.freeze(raw, batch)
                foreground.append(int(obj.fg.sum()))
                normalizers.append(float(obj.D))
                if teacher is not None:
                    with torch.no_grad():
                        _, teacher_raw = teacher(x)
                    teacher_obj.freeze(teacher_raw, batch)
                attack = None
                if arm != "clean_ft":
                    # Fixed teacher supports prevent the margin term's targets drifting within/across steps.
                    z, _attack = pgd(
                        model,
                        obj,
                        x,
                        row["prep"],
                        cfg["epsilon"],
                        cfg["train_pgd_steps"],
                        1,
                        seed_for(cfg["seed"], epoch, row["id"]),
                        kind="margin" if teacher is not None else "combined",
                        alpha=cfg["train_alpha"],
                        cfg=cfg,
                        margin_obj=teacher_obj,
                    )
                _, clean_raw = model(x)
                clean, _ = obj.value(clean_raw)
                clean_value = float(clean.detach())
                ((1.0 if arm == "clean_ft" else 0.5) * clean / len(window)).backward()
                del clean_raw, clean
                adv_value = margin_value = 0.0
                if arm != "clean_ft":
                    _, adv_raw = model(z)
                    adv, _ = obj.value(adv_raw)
                    margin = teacher_obj.margin(adv_raw, cfg) if teacher_obj is not None else adv * 0
                    adv_value, margin_value = float(adv.detach()), float(margin.detach())
                    ((0.5 * adv + cfg["margin_weight"] * margin) / len(window)).backward()
                    del z, adv_raw, adv, margin
                values.append([clean_value, adv_value])
                margins.append(margin_value)
                del x, raw
            factor = min(1.0, (step + 1) / cfg["warmup_updates"]) * (
                cfg["lr_final_ratio"]
                + (1 - cfg["lr_final_ratio"]) * 0.5 * (1 + math.cos(math.pi * step / max(total - 1, 1)))
            )
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * factor
            norm = float(
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], cfg["clip_norm"], error_if_nonfinite=True
                )
            )
            opt.step()
            opt.zero_grad(set_to_none=True)
            cursor += len(window)
            step += 1
            seen += len(window)
            elapsed = prior_seconds + time.perf_counter() - began
            record = {
                "arm": arm,
                "epoch": epoch + 1,
                "step": step,
                "cursor": cursor,
                "seen": seen,
                "loss_clean": float(np.mean(values, axis=0)[0]),
                "loss_adversarial": float(np.mean(values, axis=0)[1]),
                "loss_margin": float(np.mean(margins)),
                "gradient_norm": norm,
                "foreground_mean": float(np.mean(foreground)),
                "quality_normalizer_mean": float(np.mean(normalizers)),
                "lr": opt.param_groups[0]["lr"],
                "seconds": elapsed,
                "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
            }
            append(folder / "training.jsonl", record)
            if step % 10 == 0 or time.perf_counter() - log_time > 30:
                emit(
                    "TRAIN",
                    arm,
                    epoch=epoch + 1,
                    update=f"{step}/{total}",
                    progress_percent=round(step / total * 100, 2),
                    eta_hours=round(elapsed / step * (total - step) / 3600, 2),
                    clean_loss=round(record["loss_clean"], 4),
                    adv_loss=round(record["loss_adversarial"], 4),
                )
                log_time = time.perf_counter()
            if step % cfg["save_every"] == 0 or STOP:
                checkpoint()
        checkpoint()
        if epoch + 1 in cfg["development_epochs"]:
            model.requires_grad_(False)
            evaluate(model, dev, folder / f"epoch-{epoch + 1:02d}-dev-clean", cfg, emit)
            evaluate(
                model,
                dev,
                folder / f"epoch-{epoch + 1:02d}-dev-pgd20",
                cfg,
                emit,
                attack="combined",
                steps=cfg["eval_steps"],
                starts=cfg["eval_starts"],
            )
            for name, p in model.named_parameters():
                p.requires_grad_("dfl.conv" not in name)
            write_report(root, cfg)
        epoch, cursor = epoch + 1, 0
        checkpoint()
    params = dict(model.named_parameters())
    changed = []
    for key, value in model.state_dict().items():
        equal = torch.equal(value.detach().cpu(), initial[key])
        if key not in params or not params[key].requires_grad:
            assert equal, f"Frozen buffer/DFL changed: {key}"
        elif not equal:
            changed.append(key)
    assert any(k.startswith("model.0.") for k in changed), "Stem never updated"
    assert any(k.startswith("model.25.") for k in changed), "Detect head never updated"
    atomic_json(folder / "state-validation.json", {"frozen_buffers_and_dfl_exact": True, "changed_keys": changed})
    save_tensor(final, cpu_state(model))
    atomic_json(
        folder / "training-complete.json",
        {
            "updates": step,
            "images_seen": seen,
            "epochs": epoch,
            "checkpoint_sha256": digest(final),
            "selection": cfg["selection"],
        },
    )
    del teacher
    torch.cuda.empty_cache()
    return model


def final_evaluation(model, arm, data, cfg, root, emit):
    folder = root / "results" / arm
    folder.mkdir(parents=True, exist_ok=True)
    model.requires_grad_(False)
    dev = [r for i in cfg["development_ids"] for r in data["val_rows"] if r["id"] == i]
    holdout = [r for i in cfg["holdout_ids"] for r in data["val_rows"] if r["id"] == i]
    assert len(dev) == 32 and len(holdout) == 64
    evaluate(model, dev, folder / "dev-clean", cfg, emit)
    evaluate(
        model,
        dev,
        folder / "dev-pgd20",
        cfg,
        emit,
        attack="combined",
        steps=cfg["eval_steps"],
        starts=cfg["eval_starts"],
    )
    reference = build(data["checkpoint"], "native", cfg).requires_grad_(False) if arm != "native" else None
    benchmark(model, dev, folder, emit, reference=reference)
    del reference
    evaluate(model, data["val_rows"], folder / "val548-clean", cfg, emit)
    evaluate(model, holdout, folder / "holdout-clean", cfg, emit)
    for attack in ("combined", "cls"):
        evaluate(
            model,
            holdout,
            folder / f"holdout-pgd50-{attack}",
            cfg,
            emit,
            attack=attack,
            steps=cfg["confirm_steps"],
            starts=cfg["confirm_starts"],
        )
    if arm == "regional_margin_at":
        for attack in ("combined", "cls"):
            evaluate(
                model,
                holdout,
                folder / f"holdout-bpda50-{attack}",
                cfg,
                emit,
                attack=attack,
                steps=cfg["confirm_steps"],
                starts=cfg["confirm_starts"],
                bpda=True,
            )
    write_report(root, cfg)
    summary = json.loads((root / "summary.json").read_text())
    result = next(row for row in summary["rows"] if row["arm"] == arm)
    emit(
        "RESULT",
        arm,
        clean_val_percent=result["val548-clean"],
        clean_holdout_percent=result["holdout-clean"],
        robust_percent=result["robust_worst_suite"],
        recovery_pp=result["recovery_pp"],
        target=result["target_check"],
        research_acceptance=result["research_acceptance"],
    )


def write_report(root, cfg):
    rows = []
    for arm in ["native"] + cfg["arms"]:
        folder = root / "results" / arm
        row = {"arm": arm}
        for key in (
            "dev-clean",
            "dev-pgd20",
            "val548-clean",
            "holdout-clean",
            "holdout-pgd50-combined",
            "holdout-pgd50-cls",
            "holdout-bpda50-combined",
            "holdout-bpda50-cls",
        ):
            path = folder / key / "metrics.json"
            row[key] = 100 * json.loads(path.read_text())["300"]["map50_95"] if path.exists() else None
        p = folder / "efficiency.json"
        eff = json.loads(p.read_text()) if p.exists() else {}
        row.update(
            latency_ms=eff.get("forward_median_ms"),
            macs=eff.get("mean_macs"),
            paired_latency_overhead=eff.get("paired_latency_overhead", 0.0 if arm == "native" else None),
            paired_mac_overhead=eff.get("paired_mac_overhead", 0.0 if arm == "native" else None),
        )
        keys = ["holdout-pgd50-combined", "holdout-pgd50-cls"]
        if arm == "regional_margin_at":
            keys += ["holdout-bpda50-combined", "holdout-bpda50-cls"]
        attacks = [row[k] for k in keys]
        required = len(keys)
        row["robust_worst_suite"] = (
            min(attacks) if len(attacks) == required and all(x is not None for x in attacks) else None
        )
        rows.append(row)
    native = rows[0]
    for row in rows:
        row["recovery_pp"] = None
        row["target_check"] = "PENDING"
        if row["robust_worst_suite"] is not None and native["robust_worst_suite"] is not None:
            row["recovery_pp"] = row["robust_worst_suite"] - native["robust_worst_suite"]
            row["gap_to_matched_clean_pp"] = row["holdout-clean"] - row["robust_worst_suite"]
            row["clean_drop_pp"] = native["val548-clean"] - row["val548-clean"]
            row["latency_overhead"] = row["paired_latency_overhead"]
            row["mac_overhead"] = row["paired_mac_overhead"]
            passed = (
                row["recovery_pp"] >= cfg["required_gain_pp"]
                and row["clean_drop_pp"] <= cfg["max_clean_loss_pp"]
                and row["latency_overhead"] <= cfg["max_latency_overhead"]
                and row["mac_overhead"] <= cfg["max_mac_overhead"]
            )
            row["target_check"] = "NUMERIC_TARGET_MET" if passed else "NO_GO_THIS_CONFIGURATION"
        row["research_acceptance"] = "NOT_ESTABLISHED_SINGLE_SEED"
    lookup = {r["arm"]: r for r in rows}
    for row in rows:
        for control in ("ordinary_at", "margin_at"):
            a, b = row["robust_worst_suite"], lookup[control]["robust_worst_suite"]
            row["gain_over_" + control + "_pp"] = None if a is None or b is None else a - b
    atomic_json(
        root / "summary.json",
        {
            "rows": rows,
            "protocol": cfg,
            "caution": "Converted-label AP, not official VisDrone ignored-region scoring. Single seed. No A-star acceptance.",
        },
    )
    fields = sorted(set().union(*(r.keys() for r in rows)))
    with (root / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    columns = [
        "arm",
        "dev-clean",
        "dev-pgd20",
        "val548-clean",
        "robust_worst_suite",
        "recovery_pp",
        "latency_ms",
        "target_check",
    ]
    table = "<tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in columns) + "</tr>"
    for row in rows:
        table += (
            "<tr>"
            + "".join(
                f"<td>{html.escape(str(round(row[c], 4) if isinstance(row[c], float) else row[c]))}</td>"
                for c in columns
            )
            + "</tr>"
        )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for arm in cfg["arms"]:
        log = root / "results" / arm / "training.jsonl"
        if not log.exists():
            continue
        unique = {}
        for line in log.read_text().splitlines():
            try:
                r = json.loads(line)
                unique[r["step"]] = r
            except json.JSONDecodeError:
                continue
        records = sorted(unique.values(), key=lambda r: r["step"])
        for ax, key in zip(axes, ("loss_adversarial", "quality_normalizer_mean")):
            ax.plot([r["step"] for r in records], [r[key] for r in records], label=arm, alpha=0.7)
            ax.set(xlabel="Optimizer update", ylabel=key)
            ax.legend()
    fig.tight_layout()
    fig.savefig(root / "learning-curves.png", dpi=140)
    buf = io.StringIO()
    fig.savefig(buf, format="svg")
    plt.close(fig)
    page = (
        '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="60">'
        "<title>YOLO robustness experiment</title><style>body{font:16px system-ui;margin:32px;color:#132338}"
        "table{border-collapse:collapse}td,th{border:1px solid #ccd;padding:9px}th{background:#def}svg{max-width:100%}</style>"
        "<h1>YOLO robustness experiment</h1><p>mAP values use percent; recovery uses absolute percentage points. "
        "Minimum target +5 pp; preferred +7 pp. None means pending. Single-seed results do not establish research acceptance.</p>"
        "<p>Clean validation: 548 images. Strong attacks: separate 64-image holdout; compare only matched splits.</p>"
        "<table>" + table + "</table>" + buf.getvalue()
    )
    (root / "report.html").write_text(page)


def bundle(root):
    output = root / "results-bundle.tar.gz"
    with tarfile.open(str(output) + ".pending", "w:gz") as tar:
        for name in (
            "status.json",
            "asset-summary.json",
            "device-lock.json",
            "environment.json",
            "protocol-lock.json",
            "summary.json",
            "summary.csv",
            "report.html",
            "learning-curves.png",
            "events.jsonl",
            "failure.json",
        ):
            p = root / name
            if p.exists():
                tar.add(p, arcname=name)
        for p in sorted((root / "results").rglob("*")):
            if p.is_file() and p.suffix in (".json", ".jsonl", ".csv"):
                tar.add(p, arcname=str(p.relative_to(root)))
    Path(str(output) + ".pending").replace(output)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=REPO / ".robustness")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--self-test", action="store_true", help="CPU fixtures only; never trains")
    args = ap.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    emit = Observer(root)
    cfg = json.loads(Path(__file__).with_name("protocol.json").read_text())
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        info = preflight(root, emit, cpu=args.self_test or args.prepare_only)
        if args.self_test:
            emit("DONE", "CPU preflight passed; no training executed")
            return
        lock = {"protocol": cfg, "sources": info["source"]}
        path = root / "protocol-lock.json"
        if path.exists():
            assert json.loads(path.read_text()) == lock, (
                "Frozen sources/protocol changed. Preserve old run; use a different --root."
            )
        else:
            atomic_json(path, lock)
        fingerprint = digest(path)
        emit("SETUP", "Automatic data/checkpoint preparation")
        data = prepare(root, emit)
        atomic_json(
            root / "asset-summary.json",
            {k: data[k] for k in ("sources", "checkpoint_metadata", "train_summary", "val_summary")},
        )
        if args.prepare_only:
            emit("DONE", "Assets prepared; no training executed")
            return
        write_report(root, cfg)
        disk_status(root, emit)
        emit(
            "PROTOCOL",
            "Four matched arms, ten epochs; final checkpoints fixed in advance",
            images=len(data["train_rows"]),
            arms=",".join(cfg["arms"]),
            epochs=cfg["epochs"],
        )
        model = build(data["checkpoint"], "native", cfg)
        final_evaluation(model, "native", data, cfg, root, emit)
        del model
        torch.cuda.empty_cache()
        for arm in cfg["arms"]:
            check_stop()
            emit("ARM", f"Start/resume {arm}")
            model = train(arm, data, cfg, root, emit, fingerprint)
            final_evaluation(model, arm, data, cfg, root, emit)
            del model
            torch.cuda.empty_cache()
            bundle(root)
            disk_status(root, emit)
        emit(
            "DONE",
            "All scheduled experiments completed; inspect report.html and return results-bundle.tar.gz",
            report=str(root / "report.html"),
            bundle=str(root / "results-bundle.tar.gz"),
        )
        bundle(root)
    except BaseException as error:
        stopped = isinstance(error, (InterruptedError, KeyboardInterrupt))
        atomic_json(
            root / "failure.json",
            {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
                "stopped": stopped,
            },
        )
        emit("STOPPED" if stopped else "FAILED", str(error), resume="bash run_robustness.sh")
        try:
            write_report(root, cfg)
            bundle(root)
        except (OSError, ValueError, RuntimeError, KeyError):
            traceback.print_exc()
        if stopped:
            raise SystemExit(130) from error
        raise


if __name__ == "__main__":
    main()
