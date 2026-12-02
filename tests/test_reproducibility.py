import json
import os
import subprocess
import sys

from src.config import load_config
from src.logging_utils import configure_logging
from src.reproducibility import initialize_run


def test_seed_replays_python_and_numpy():
    import random
    import numpy as np
    config = load_config()
    record = initialize_run(config)
    first = (random.random(), np.random.random())
    initialize_run(config)
    assert first == (random.random(), np.random.random())
    assert record["seed"] == 42 and record["config_digest"] == config.digest


def test_hash_identity_across_process_seeds():
    code = "from src.contracts import canonical_digest; print(canonical_digest({'id':42,'text':'synthetic'}))"
    results = [subprocess.check_output([sys.executable, "-c", code], env=dict(os.environ, PYTHONHASHSEED=seed))
               for seed in ("1", "42")]
    assert results[0] == results[1]


def test_lightweight_imports():
    code = "import src,src.config,src.contracts,src.reproducibility,src.integrity,src.models,src.training; import sys,json; print(json.dumps([m for m in ('tensorflow','torch','numpy','streamlit') if m in sys.modules]))"
    assert json.loads(subprocess.check_output([sys.executable, "-c", code])) == []


def test_logging_setup_is_idempotent():
    logger = configure_logging()
    count = len(logger.handlers)
    assert configure_logging() is logger
    assert len(logger.handlers) == count == 1
