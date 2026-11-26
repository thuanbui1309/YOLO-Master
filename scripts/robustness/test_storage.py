"""Storage-only checks; no training, attack generation or model inference."""

import hashlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from .assets import letterbox
    from .storage import load_adversarial, load_input, load_reference, save_adversarial
except ImportError:
    from storage import load_adversarial, load_input, load_reference, save_adversarial

    from assets import letterbox


class StorageTests(unittest.TestCase):
    def test_float32_edge_bits_and_noncontiguous_round_trip(self):
        x = np.array([0, -0.0, 1, np.nextafter(np.float32(0), np.float32(1)), 0.5, 0.25], np.float32)
        z = np.array([-0.0, 0, np.nextafter(np.float32(1), np.float32(0)), 0, 0.503, 0.247], np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.npz"
            for clean, adversarial in ((x, z), (x.reshape(2, 3).T, z.reshape(2, 3).T)):
                metadata = save_adversarial(path, adversarial, clean)
                actual = load_adversarial(path, clean)
                self.assertEqual(actual.tobytes(), adversarial.tobytes())
                self.assertEqual(metadata["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertEqual(metadata["bytes"], path.stat().st_size)
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_random_image_exact_and_smaller(self):
        rng = np.random.default_rng(23)
        clean = rng.integers(0, 256, (1, 3, 64, 64), dtype=np.uint8).astype(np.float32) / 255
        adversarial = np.clip(clean + rng.uniform(-2 / 255, 2 / 255, clean.shape).astype(np.float32), 0, 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.npz"
            metadata = save_adversarial(path, adversarial, clean)
            self.assertEqual(load_adversarial(path, clean).tobytes(), adversarial.tobytes())
            self.assertLess(metadata["bytes"], adversarial.nbytes)
            with self.assertRaisesRegex(ValueError, "Clean input SHA256"):
                load_adversarial(path, np.zeros_like(clean))
            with self.assertRaisesRegex(ValueError, "shape"):
                load_adversarial(path, clean.reshape(-1))

    def test_canonical_reference_preserves_cuda_style_attack_bits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = np.tile(np.arange(256, dtype=np.uint8), (3, 2, 1))
            np.save(root / "clean.npy", raw, allow_pickle=False)
            row = {"cache": str(root / "clean.npy")}
            reference = load_reference(row)
            expected = raw.astype(np.float32)[None] / np.float32(255)
            self.assertEqual(reference.tobytes(), expected.tobytes())
            # CUDA uses float32 reciprocal multiplication for this division.
            actual_clean = raw.astype(np.float32)[None] * np.float32(1 / 255)
            self.assertTrue(np.any(actual_clean.view(np.uint32) != reference.view(np.uint32)))
            adversarial = np.minimum(np.nextafter(actual_clean, np.float32(1)), np.float32(1))
            path = root / "attack.npz"
            save_adversarial(path, adversarial, reference)
            restored = load_adversarial(path, load_reference(row))
            self.assertEqual(restored.tobytes(), adversarial.tobytes())
            with self.assertRaisesRegex(ValueError, "Clean input SHA256"):
                load_adversarial(path, actual_clean)

    def test_changed_delta_or_metadata_is_rejected(self):
        clean = np.full((3, 4, 4), 0.5, np.float32)
        adversarial = clean + np.float32(0.003)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.npz"
            save_adversarial(path, adversarial, clean)
            with np.load(path, allow_pickle=False) as stored:
                members = {key: stored[key] for key in stored.files}
            members["delta"][0, 0] ^= 1
            np.savez_compressed(path, **members)
            with self.assertRaisesRegex(ValueError, "Reconstructed adversarial SHA256"):
                load_adversarial(path, clean)
            members["extra"] = np.zeros(1, np.uint8)
            np.savez_compressed(path, **members)
            with self.assertRaisesRegex(ValueError, "archive members"):
                load_adversarial(path, clean)

    def test_invalid_save_inputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.npz"
            for value in (np.array([1.0], np.float64), np.array([np.nan], np.float32), np.array([-1], np.float32)):
                with self.assertRaises(ValueError):
                    save_adversarial(path, value, value)
            with self.assertRaisesRegex(ValueError, "shapes differ"):
                save_adversarial(path, np.zeros(2, np.float32), np.zeros(3, np.float32))

    def test_zip_replacement_invalidates_open_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "images.zip"
            member = "VisDrone2019-DET-val/images/example.jpg"
            for channel_value in (12, 197):
                buffer = io.BytesIO()
                Image.fromarray(np.full((20, 30, 3), channel_value, np.uint8)).save(buffer, format="JPEG")
                encoded = buffer.getvalue()
                with Image.open(io.BytesIO(encoded)) as image:
                    expected, _ = letterbox(np.asarray(image.convert("RGB")))
                temporary = root / "replacement.zip"
                with zipfile.ZipFile(temporary, "w") as output:
                    output.writestr(member, encoded)
                temporary.replace(archive)
                row = {
                    "image_archive": str(archive),
                    "image_member": member,
                    "image_sha256": hashlib.sha256(encoded).hexdigest(),
                    "input_sha256": hashlib.sha256(expected.tobytes()).hexdigest(),
                }
                self.assertEqual(load_input(row).tobytes(), expected.tobytes())

    def test_zip_image_matches_legacy_cache_exactly(self):
        rgb = np.random.default_rng(14).integers(0, 256, (35, 71, 3), dtype=np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="JPEG")
        encoded = buffer.getvalue()
        with Image.open(io.BytesIO(encoded)) as image:
            expected, _ = letterbox(np.asarray(image.convert("RGB")))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "images.zip"
            member = "VisDrone2019-DET-val/images/example.jpg"
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr(member, encoded)
            np.save(root / "legacy.npy", expected, allow_pickle=False)
            row = {
                "image_archive": str(archive),
                "image_member": member,
                "image_sha256": hashlib.sha256(encoded).hexdigest(),
                "input_sha256": hashlib.sha256(expected.tobytes()).hexdigest(),
            }
            actual = load_input(row)
            np.testing.assert_array_equal(actual, load_input({"cache": str(root / "legacy.npy")}))
            self.assertEqual(actual.tobytes(), expected.tobytes())
            row["input_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "Prepared input SHA256"):
                load_input(row)
            row["image_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "Image source SHA256"):
                load_input(row)


if __name__ == "__main__":
    unittest.main()
