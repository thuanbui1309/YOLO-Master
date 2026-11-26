"""GPU admission/resume tests with mocked CUDA; no GPU work or training."""

import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from . import run

GIB = 1024**3


@contextmanager
def cuda_fixture(count=2, memory=None, available=True):
    if memory is None:
        memory = lambda index: (8 * GIB, 24 * GIB)
    with patch.multiple(
        run.torch.cuda,
        is_available=Mock(return_value=available),
        device_count=Mock(return_value=count),
        mem_get_info=Mock(side_effect=memory),
        get_device_properties=Mock(side_effect=lambda i: SimpleNamespace(name=f"GPU {i}", uuid=f"uuid-{i}")),
    ), patch.dict(run.os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}), patch.object(run, "STOP", False):
        yield


class GpuTests(unittest.TestCase):
    def lock(self, root, frozen=True):
        value = {"index": 0, "uuid": "uuid-0", "visible_devices": "0,1"}
        run.atomic_json(root / "device-lock.json", value)
        if frozen:
            run.atomic_json(root / "protocol-lock.json", {})
        return value

    def test_wait_reselects_new_run_and_ignores_failed_start_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = self.lock(root, frozen=False)
            sleeps = Mock()
            emit = Mock()

            def memory(index):
                free = (3.93 if index == 0 else 2) if sleeps.call_count == 0 else (3 if index == 0 else 6.1)
                return int(free * GIB), 24 * GIB

            with cuda_fixture(memory=memory), patch.object(run.time, "sleep", sleeps):
                selected = run.wait_for_gpu(root, emit)
            self.assertEqual(selected["index"], 1)
            self.assertEqual([c.args[0] for c in emit.call_args_list], ["WAIT_GPU", "GPU"])
            self.assertEqual(emit.call_args_list[0].kwargs["free_gib"], 3.93)
            self.assertEqual(sleeps.call_count, 30)
            # Selection is not committed until the subsequent CUDA operation succeeds.
            self.assertEqual(json.loads((root / "device-lock.json").read_text()), original)

    def test_frozen_run_waits_for_its_gpu_even_when_another_is_free(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = self.lock(root)
            sleeps = Mock()
            queried = []

            def memory(index):
                queried.append(index)
                return int((3.93 if sleeps.call_count == 0 else 6.1) * GIB), 24 * GIB

            with cuda_fixture(memory=memory), patch.object(run.time, "sleep", sleeps):
                selected = run.wait_for_gpu(root, Mock())
            self.assertEqual(selected, original)
            self.assertEqual(queried, [0, 0])

    def test_changed_or_missing_frozen_identity_is_rejected(self):
        for key, value in (("uuid", "changed"), ("visible_devices", "1,0"), ("index", -1), (None, None)):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                identity = self.lock(root)
                if key is None:
                    run.atomic_json(root / "results/native/dev-clean/identity.json", {"gpu": "cuda:0"})
                    (root / "device-lock.json").unlink()
                else:
                    identity[key] = value
                    run.atomic_json(root / "device-lock.json", identity)
                with cuda_fixture(), self.assertRaises(RuntimeError):
                    run.wait_for_gpu(root, Mock())

    def test_cpu_prepare_only_can_select_its_first_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run.atomic_json(root / "protocol-lock.json", {"protocol": {}, "sources": {}})
            run.atomic_json(root / "environment.json", {"gpu": None, "gpu_index": None})
            with cuda_fixture(memory=lambda i: ((7 + i) * GIB, 24 * GIB)):
                selected = run.wait_for_gpu(root, Mock())
            self.assertEqual(selected["index"], 1)
            self.assertFalse((root / "device-lock.json").exists())

    def test_stop_interrupts_wait_without_creating_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with cuda_fixture(memory=lambda _: (4 * GIB, 24 * GIB)), patch.object(
                run.time, "sleep", side_effect=lambda _: run.request_stop(None, None)
            ) as sleep, self.assertRaises(InterruptedError):
                run.wait_for_gpu(root, Mock())
            sleep.assert_called_once_with(1)
            self.assertFalse((root / "device-lock.json").exists())

    def test_unavailable_or_insufficient_total_capacity_fails_without_wait(self):
        for available, count, total in ((False, 2, 24), (True, 0, 24), (True, 1, 4)):
            with self.subTest(available=available, count=count, total=total), tempfile.TemporaryDirectory() as tmp:
                with cuda_fixture(
                    count=count, available=available, memory=lambda _, total=total: (2 * GIB, total * GIB)
                ), patch.object(run.time, "sleep") as sleep, self.assertRaises(RuntimeError):
                    run.wait_for_gpu(Path(tmp), Mock())
                sleep.assert_not_called()

    def test_cuda_operation_failure_does_not_create_device_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with cuda_fixture(), patch.object(run.torch.cuda, "set_device"), patch.object(
                run.torch, "ones", side_effect=RuntimeError("CUDA fixture failure")
            ), self.assertRaisesRegex(RuntimeError, "CUDA fixture failure"):
                run.preflight(root, Mock())
            self.assertFalse((root / "device-lock.json").exists())

    def test_changed_sources_fail_before_waiting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run.atomic_json(root / "protocol-lock.json", {"protocol": {}, "sources": {}})
            with patch.object(run, "source_fingerprint", return_value={"changed": "yes"}), patch.object(
                run, "wait_for_gpu"
            ) as wait, self.assertRaisesRegex(RuntimeError, "Frozen sources/protocol changed"):
                run.preflight(root, Mock())
            wait.assert_not_called()


if __name__ == "__main__":
    unittest.main()
