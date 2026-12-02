import os
import subprocess
import sys

import pytest

from scripts.check_environment import CASES, compatibility_environment


@pytest.mark.compatibility
@pytest.mark.parametrize("case", CASES)
def test_installed_compatibility(case):
    if os.environ.get("RUN_COMPATIBILITY") != "1":
        pytest.skip("Run explicitly with RUN_COMPATIBILITY=1 after provisioning")
    env = compatibility_environment()
    subprocess.run([sys.executable, "-m", "scripts.check_environment", "--case", case],
                   env=env, check=True, timeout=300)
