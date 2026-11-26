"""Exercise the actual shell launcher with a harmless stand-in worker."""

import shutil
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parents[2] / "run_robustness.sh"


class LauncherTests(unittest.TestCase):
    def test_disconnect_duplicate_stop_and_restart(self):
        with tempfile.TemporaryDirectory(prefix="robust-launcher-") as tmp:
            root = Path(tmp)
            shutil.copy2(LAUNCHER, root / LAUNCHER.name)
            scripts = root / "scripts/robustness"
            scripts.mkdir(parents=True)
            bootstrap = scripts / "bootstrap.sh"
            bootstrap.write_text(
                "#!/bin/bash\necho boot >> .robustness/boots\nsleep 120 &\necho $! > .robustness/grandchild\nwait\n"
            )

            def command(*args):
                return subprocess.run(
                    ["bash", str(root / LAUNCHER.name), *args],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )

            def wait_until(test):
                until = time.time() + 15
                while time.time() < until:
                    if test():
                        return
                    time.sleep(0.1)
                self.fail("Launcher fixture timed out")

            output = (root / "follower.log").open("w")
            first = subprocess.Popen(["bash", str(root / LAUNCHER.name)], cwd=root, stdout=output, stderr=output)
            try:
                wait_until(lambda: (root / ".robustness/grandchild").exists())
                self.assertIn("[RUNNING]", command("--status").stdout)
                first.send_signal(signal.SIGTERM)  # Detach the log follower only.
                self.assertEqual(first.wait(timeout=10), 0)
                self.assertIn("[RUNNING]", command("--status").stdout)
                second = subprocess.Popen(["bash", str(root / LAUNCHER.name)], cwd=root, stdout=output, stderr=output)
                time.sleep(0.4)
                self.assertEqual((root / ".robustness/boots").read_text().splitlines(), ["boot"])
                grandchild = int((root / ".robustness/grandchild").read_text())
                self.assertEqual(command("--stop").returncode, 0)
                wait_until(lambda: "[NOT RUNNING]" in command("--status").stdout)
                second.wait(timeout=10)
                proc = Path(f"/proc/{grandchild}/stat")
                self.assertTrue(not proc.exists() or proc.read_text().split()[2] == "Z")
                lock = subprocess.run(
                    ["flock", "-n", str(root / ".robustness/run.lock"), "true"], timeout=5, check=False
                )
                self.assertEqual(lock.returncode, 0)
                bootstrap.write_text('#!/bin/bash\necho resumed >> .robustness/boots\necho "[DONE] fixture"\n')
                done = command()
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertEqual((root / ".robustness/boots").read_text().splitlines(), ["boot", "resumed"])
            finally:
                command("--stop")
                if first.poll() is None:
                    first.terminate()
                    first.wait(timeout=10)
                output.close()


if __name__ == "__main__":
    unittest.main()
