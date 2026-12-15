"""Top-level runner for the BytePiece test suite.
Executes each test module in an isolated subprocess from a temporary working directory,
ensuring tests exercise the installed package rather than the uncompiled source tree.

Blogs:
- https://kexue.fm/archives/9752
"""

import subprocess
import sys
import tempfile
import time
from pathlib import Path

SUITES = [
    'test_docs.py',
    'run_guide_examples.py',
    'test_innovations.py',
    'test_all_params.py',
    'test_full_api.py',
    'test_roadmap.py',
    'test_audit_round2.py',
    'test_special_fix.py',
    'test_sampling.py',
    'stress_fuzz.py',
    'test_regression.py',
    'test_high_order.py',
]


def main():
    here = Path(__file__).resolve().parent
    selected = sys.argv[1:] or SUITES
    failed = []
    with tempfile.TemporaryDirectory() as work_cwd:
        for suite in selected:
            t0 = time.perf_counter()
            print(f'=== RUN {suite} ===', flush=True)
            proc = subprocess.run([sys.executable, str(here / suite)], cwd=work_cwd)
            dt = time.perf_counter() - t0
            if proc.returncode != 0:
                failed.append(suite)
                print(f'=== FAIL {suite} ({dt:.1f}s) ===', flush=True)
            else:
                print(f'=== PASS {suite} ({dt:.1f}s) ===\n', flush=True)
    if failed:
        print('FAILED SUITES:', ', '.join(failed))
        sys.exit(1)
    print(f'ALL {len(selected)} TEST SUITES PASSED!')


if __name__ == '__main__':
    main()
