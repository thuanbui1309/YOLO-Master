"""CPU-only contract checks; no detector optimizer steps or local training."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from .modeling import Domain, Objective, RegionalCorrection, backward_surrogate
from .run import atomic_json, save_tensor, state_digest, write_report


class RuntimeTests(unittest.TestCase):
    def test_domain_strict_float64_and_padding(self):
        x = torch.rand(1, 3, 12, 12)
        d = Domain(x, {"padding_lrtb": [2, 2, 3, 3], "resized_wh": [8, 6]}, 2)
        for sign in (-1, 1):
            z = d.project(x + sign)
            self.assertTrue(d.validate(z)["padding_exact"])
            self.assertLessEqual(float((z.double() - x.double()).abs().max()), 2 / 255)

    def test_regional_initial_parity_and_bpda_forward(self):
        torch.manual_seed(13)
        layer = RegionalCorrection(16)
        x = torch.randn(1, 16, 16, 16, requires_grad=True)
        self.assertTrue(torch.equal(layer(x), x))
        # Exercise trained-like weights without running an optimizer.
        with torch.no_grad():
            layer.up.weight.normal_(std=0.1)
        hard = layer(x)
        with backward_surrogate(layer, True):
            surrogate = layer(x)
            self.assertTrue(torch.equal(hard, surrogate))
            (grad,) = torch.autograd.grad(surrogate.square().mean(), x)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertFalse(layer.bpda)
        self.assertEqual(layer.macs(16, 16), 4 * 16 * (32 + 9))
        # Only 4/16 tiles may receive nonzero correction.
        delta = (hard - x).detach().reshape(1, 16, 4, 4, 4, 4).permute(0, 2, 4, 1, 3, 5)
        self.assertEqual(int(delta.abs().sum((-1, -2, -3)).gt(0).sum()), 4)

    def test_atomic_tensor_state_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.pt"
            layer = torch.nn.Linear(4, 2)
            before = state_digest(layer)
            save_tensor(
                path,
                {
                    "model": layer.state_dict(),
                    "epoch": 3,
                    "cursor": 19,
                    "step": 41,
                    "torch_rng": torch.get_rng_state(),
                    "optimizer": {"state": {}, "param_groups": []},
                },
            )
            state = torch.load(path, weights_only=True)
            other = torch.nn.Linear(4, 2)
            other.load_state_dict(state["model"], strict=True)
            self.assertEqual(state_digest(other), before)
            self.assertEqual(state["cursor"], 19)
            self.assertFalse(path.with_suffix(".pending").exists())

    def test_margin_rewards_classification_and_localization(self):
        obj = Objective.__new__(Objective)
        obj.fg = torch.tensor([[True, True]])
        obj.scores = torch.zeros(1, 2, 2)  # TAL foreground may have zero quality.
        obj.labels = torch.tensor([[0, 1]])
        obj.boxes = torch.tensor([[[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 40.0, 40.0]]])
        obj.strides = torch.ones(2, 1)
        obj.gtidx = torch.tensor([[0, 1]])
        obj.decoded = lambda raw: (None, raw["scores"], raw["boxes"])
        cfg = {"classification_margin": 0.5, "iou_targets": [0.5, 0.75]}
        good = {"scores": torch.tensor([[[3.0, -3.0], [-3.0, 3.0]]]), "boxes": obj.boxes.clone()}
        bad = {"scores": torch.zeros(1, 2, 2, requires_grad=True), "boxes": (obj.boxes + 100).requires_grad_()}
        self.assertEqual(float(obj.margin(good, cfg)), 0.0)
        loss = obj.margin(bad, cfg)
        self.assertGreater(float(loss.detach()), 0.0)
        (grad,) = torch.autograd.grad(loss, bad["boxes"])
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_report_pending_does_not_become_success(self):
        cfg = json.loads(Path(__file__).with_name("protocol.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_report(root, cfg)
            rows = json.loads((root / "summary.json").read_text())["rows"]
            self.assertTrue(all(r["target_check"] == "PENDING" for r in rows))
            self.assertTrue((root / "report.html").exists())

    def test_report_numeric_gate_and_controls(self):
        cfg = json.loads(Path(__file__).with_name("protocol.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for arm in ["native"] + cfg["arms"]:
                folder = root / "results" / arm
                native = arm == "native"
                for key in ["dev-clean", "val548-clean", "holdout-clean"]:
                    atomic_json(folder / key / "metrics.json", {"300": {"map50_95": 0.2}})
                attacks = ["dev-pgd20", "holdout-pgd50-combined", "holdout-pgd50-cls"]
                if arm == "regional_margin_at":
                    attacks += ["holdout-bpda50-combined", "holdout-bpda50-cls"]
                for key in attacks:
                    atomic_json(folder / key / "metrics.json", {"300": {"map50_95": 0.0016 if native else 0.07}})
                atomic_json(
                    folder / "efficiency.json",
                    {
                        "forward_median_ms": 10,
                        "mean_macs": 100,
                        "paired_latency_overhead": 0.01,
                        "paired_mac_overhead": 0.01,
                    },
                )
            write_report(root, cfg)
            rows = json.loads((root / "summary.json").read_text())["rows"]
            self.assertEqual(rows[-1]["target_check"], "NUMERIC_TARGET_MET")
            self.assertEqual(rows[-1]["research_acceptance"], "NOT_ESTABLISHED_SINGLE_SEED")
            self.assertAlmostEqual(rows[-1]["recovery_pp"], 6.84)
            self.assertAlmostEqual(rows[-1]["gain_over_margin_at_pp"], 0.0)


if __name__ == "__main__":
    unittest.main()
