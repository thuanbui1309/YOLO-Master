#!/usr/bin/env bash
# This shell fixture is deliberately outside the frozen Python experiment sources.
set -Eeuo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
test_python="${ROBUSTNESS_TEST_PYTHON:-python3}"
"$test_python" - "$script_dir/bootstrap.sh" <<'PY'
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

bootstrap = Path(sys.argv[1])
files = [
    'assets.json', 'C05-tensors-only.pt', 'downloads/baseline_sparse_4-2.pt',
    'downloads/VisDrone2019-DET-train.zip', 'downloads/VisDrone2019-DET-val.zip',
]
cases = [
    ('reported_4.45GB_resume', 4.45, None, True),
    ('working_reserve_available', 1.1, None, True),
    ('below_1GiB_working_reserve', 1.0, None, False),
    ('nearly_full_disk', 0.5, None, False),
    ('incomplete_assets', 4.45, 'assets.json', False),
    ('missing_checkpoint', 4.45, 'C05-tensors-only.pt', False),
    ('missing_train_archive', 4.45, 'downloads/VisDrone2019-DET-train.zip', False),
    ('missing_val_archive', 4.45, 'downloads/VisDrone2019-DET-val.zip', False),
    ('missing_source_checkpoint', 4.45, 'downloads/baseline_sparse_4-2.pt', False),
    ('missing_python', 4.45, 'venv/bin/python', False),
    ('missing_dependency_marker', 4.45, 'dependencies.sha256', False),
    ('changed_dependency_lock', 4.45, 'changed_lock', False),
]
for name, free_gb, missing, allowed in cases:
    with tempfile.TemporaryDirectory(prefix='robust-disk-resume-') as tmp:
        root = Path(tmp)
        scripts = root / 'scripts/robustness'
        scripts.mkdir(parents=True)
        shutil.copy2(bootstrap, scripts / 'bootstrap.sh')
        lock = scripts / 'requirements.lock'
        lock.write_text('pinned fixture\n')
        runtime = root / '.robustness'
        (runtime / 'tools').mkdir(parents=True)
        binaries = root / 'bin'
        binaries.mkdir()
        for relative in files:
            path = runtime / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'fixture')
        marker = runtime / 'dependencies.sha256'
        marker.write_text(hashlib.sha256(lock.read_bytes()).hexdigest() + '\n')
        standins = {
            binaries / 'nvidia-smi': '#!/bin/bash\necho "GPU 0: fixture"\n',
            binaries / 'df': '#!/bin/bash\nprintf "Filesystem 1024-blocks Used Available Capacity Mounted\\nfixture 999999999 0 %s 0%% /\\n" "$TEST_FREE_KB"\n',
            binaries / 'du': '#!/bin/bash\nprintf "%s .robustness\\n" "$TEST_USED_KB"\n',
            runtime / 'tools/uv': '#!/bin/bash\nif [[ $1 == --version ]]; then echo "uv 0.9.26"; exit 0; fi\necho "SETUP_REACHED"\nexit 73\n',
            runtime / 'venv/bin/python': '#!/bin/bash\nexit 91\n',
        }
        for path, content in standins.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
            path.chmod(0o755)
        if missing == 'changed_lock':
            lock.write_text('different lock\n')
        elif missing:
            (runtime / missing).unlink()
        env = dict(os.environ, PATH=str(binaries) + os.pathsep + os.environ['PATH'],
                   TEST_FREE_KB=str(int(free_gb * 1e9 / 1024)),
                   TEST_USED_KB=str(int(10.38 * 1e9 / 1024)))
        result = subprocess.run(['bash', str(scripts / 'bootstrap.sh')], env=env,
                                text=True, capture_output=True, timeout=10, check=False)
        output = result.stdout + result.stderr
        assert result.returncode == (73 if allowed else 1), (name, output)
        assert ('SETUP_REACHED' in output) == allowed, (name, output)
        if allowed:
            assert 'Prepared-run resume' in output and '[WARN]' in output, (name, output)
        for relative in files:
            if relative != missing:
                assert (runtime / relative).read_bytes() == b'fixture', (name, relative)
        print(f'PASS {name}')
print(f'PASS {len(cases)} resume disk scenarios; no download, GPU operation or training')
PY
