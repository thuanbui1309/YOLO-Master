"""Exercise the actual bootstrap disk gate without downloads or GPU work."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

BOOTSTRAP = Path(__file__).with_name("bootstrap.sh")


class BootstrapTests(unittest.TestCase):
    def test_free_space_and_partial_install_resume(self):
        # Real failure case (46 GB), fresh 15 GB, genuinely insufficient space,
        # and resumes where already-installed files count toward the budget.
        for free_gb, used_gb, allowed in (
            (46, 0, True),
            (15.1, 0, True),
            (14, 0, False),
            (5.1, 10, True),
            (1.2, 14, True),
            (0.5, 14.5, False),
        ):
            with self.subTest(free_gb=free_gb, used_gb=used_gb), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                scripts = root / "scripts/robustness"
                scripts.mkdir(parents=True)
                shutil.copy2(BOOTSTRAP, scripts / "bootstrap.sh")
                tools = root / ".robustness/tools"
                tools.mkdir(parents=True)
                binaries = root / "bin"
                binaries.mkdir()
                standins = {
                    binaries / "nvidia-smi": '#!/bin/bash\necho "GPU 0: fixture"\n',
                    binaries
                    / "df": '#!/bin/bash\nprintf "Filesystem 1024-blocks Used Available Capacity Mounted\\nfixture 999999999 0 %s 0%% /\\n" "$TEST_FREE_KB"\n',
                    binaries / "du": '#!/bin/bash\nprintf "%s .robustness\\n" "$TEST_USED_KB"\n',
                    tools
                    / "uv": '#!/bin/bash\nif [[ $1 == --version ]]; then echo "uv 0.9.26"; exit 0; fi\necho "SETUP_REACHED"\nexit 73\n',
                }
                for path, content in standins.items():
                    path.write_text(content)
                    path.chmod(0o755)
                env = dict(
                    os.environ,
                    PATH=str(binaries) + os.pathsep + os.environ["PATH"],
                    TEST_FREE_KB=str(int(free_gb * 1e9 / 1024)),
                    TEST_USED_KB=str(int(used_gb * 1e9 / 1024)),
                )
                result = subprocess.run(
                    ["bash", str(scripts / "bootstrap.sh")],
                    env=env,
                    text=True,
                    capture_output=True,
                    timeout=10,
                    check=False,
                )
                self.assertEqual(result.returncode, 73 if allowed else 1, result.stdout + result.stderr)
                self.assertEqual("SETUP_REACHED" in result.stdout, allowed)
                self.assertIn("[DISK]", result.stdout)
                if not allowed:
                    self.assertIn("more free space", result.stderr)


if __name__ == "__main__":
    unittest.main()
