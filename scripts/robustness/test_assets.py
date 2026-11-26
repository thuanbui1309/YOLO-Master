"""CPU checks for preparation contracts; no model training or network access."""

import hashlib
import io
import stat
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

try:
    from . import assets
    from .static_checkpoint import Record, parse
except ImportError:
    from static_checkpoint import Record, parse

    import assets


class AssetTests(unittest.TestCase):
    def make_zip(self, names):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for name in names:
                archive.writestr(name, b"x")
        buffer.seek(0)
        return zipfile.ZipFile(buffer)

    def test_archive_rejects_traversal_and_symlink(self):
        for name in ("../escape", "/absolute", "VisDrone2019-DET-val/../escape", "VisDrone2019-DET-val\\escape"):
            with self.make_zip([name]) as archive, self.assertRaises(ValueError):
                assets.validate_archive(archive, "val")
        info = zipfile.ZipInfo("VisDrone2019-DET-val/images/a.jpg")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        with self.make_zip([info]) as archive, self.assertRaises(ValueError):
            assets.validate_archive(archive, "val")

    def test_archive_requires_pairs(self):
        with self.make_zip(["VisDrone2019-DET-val/images/a.jpg"]) as archive, self.assertRaises(ValueError):
            assets.validate_archive(archive, "val")
        with self.make_zip(["VisDrone2019-DET-val/images/a.jpg", "VisDrone2019-DET-val/annotations/a.txt"]) as archive:
            self.assertEqual(len(assets.validate_archive(archive, "val")), 1)

    def test_inert_globals_never_execute(self):
        value = parse(b"\x80\x02cos\nsystem\nX\x04\x00\x00\x00true\x85R.")
        self.assertIsInstance(value, Record)
        self.assertEqual(value.target.target, "os system")
        with self.assertRaises(ValueError):
            parse(b"\x80\x02N.trailing")
        with self.assertRaises(ValueError):
            parse(b"\x80\x04N.")

    def test_training_clips_and_excludes_zero_area(self):
        raw = b"-1,1,4,5,1,2,0,0\n1,2,0,0,1,3,0,0\n1,2,3,4,0,0,0,0\n"
        gt, ignored, edits = assets.annotations(raw, 10, 10, False)
        np.testing.assert_array_equal(gt, [[1, 0, 1, 3, 6]])
        self.assertEqual(len(ignored), 2)
        self.assertEqual([x["action"] for x in edits], ["clip", "exclude_zero_area_after_clip"])
        with self.assertRaises(ValueError):
            assets.annotations(raw, 10, 10, True)

    def test_validation_nine_decimal_float32_round_trip(self):
        gt, _, _ = assets.annotations(b"3,7,19,29,1,1,0,0\n", 137, 93, True)
        normalized = np.array([[float(f"{v:.9f}") for v in (12.5 / 137, 21.5 / 93, 19 / 137, 29 / 93)]], np.float32)
        dims = np.array([137, 93], np.float32)
        xy, wh = normalized[:, :2], normalized[:, 2:]
        expected = np.concatenate((np.zeros((1, 1), np.float32), (xy - wh / 2) * dims, (xy + wh / 2) * dims), axis=1)
        np.testing.assert_array_equal(gt, expected)

    def test_letterbox_padding_and_target_geometry(self):
        rgb = np.zeros((50, 100, 3), np.uint8)
        cache, prep = assets.letterbox(rgb)
        self.assertEqual(cache.shape, (3, 640, 640))
        self.assertEqual(prep["nominal_gain"], 1.0)
        self.assertEqual(prep["padding_lrtb"], [270, 270, 295, 295])
        self.assertEqual(int(cache[:, 0, 0].min()), 114)
        target = assets.padded_targets(np.array([[0, 0, 0, 100, 50]], np.float32), prep)
        np.testing.assert_array_equal(target, np.array([[0, 0.5, 0.5, 100 / 640, 50 / 640]], np.float32))

    def test_atomic_local_source_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local = root / "local"
            local.mkdir()
            (local / "data.bin").write_bytes(b"verified")
            source = {"filename": "data.bin", "bytes": 8, "sha256": hashlib.sha256(b"verified").hexdigest()}
            result = assets.download(source, root / "downloads", lambda *args, **kwargs: None, local)
            self.assertEqual(result.read_bytes(), b"verified")
            self.assertFalse(result.with_suffix(".bin.part").exists())
            result.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                assets.download(source, root / "downloads", lambda *args, **kwargs: None, local)

    def test_resume_range_keeps_verified_prefix(self):
        class Response(io.BytesIO):
            status = 206

            def __init__(self, content):
                super().__init__(content)
                self.headers = {"Content-Range": "bytes 3-7/8"}

            def geturl(self):
                return "https://example.org/data.bin"

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data.bin.part").write_bytes(b"ver")
            source = {
                "filename": "data.bin",
                "url": "https://example.org/data.bin",
                "bytes": 8,
                "sha256": hashlib.sha256(b"verified").hexdigest(),
            }
            with patch.object(assets.urllib.request, "urlopen", return_value=Response(b"ified")) as opener:
                result = assets.download(source, root, lambda *args, **kwargs: None)
            self.assertEqual(opener.call_args.args[0].get_header("Range"), "bytes=3-")
            self.assertEqual(result.read_bytes(), b"verified")

    def test_canonical_digest_covers_dtype_shape_and_values(self):
        base = {"a": torch.tensor([1, 2], dtype=torch.int64)}
        digest = assets.canonical_state_hash(base)
        for different in ({"a": torch.tensor([1, 3])}, {"a": torch.tensor([[1, 2]])}, {"a": torch.tensor([1.0, 2.0])}):
            self.assertNotEqual(digest, assets.canonical_state_hash(different))

    def test_unrecognized_checkpoint_fails_before_parsing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.pt"
            path.write_bytes(b"not a model")
            with patch.object(assets, "parse") as parser:
                with self.assertRaises(ValueError):
                    assets.convert_checkpoint(path, Path(directory) / "output.pt")
                parser.assert_not_called()


if __name__ == "__main__":
    unittest.main()
