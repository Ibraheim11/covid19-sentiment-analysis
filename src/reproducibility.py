"""Explicit per-process seeding. No framework is imported until selected."""

import logging
import os
import random

from .config import RunConfig


def initialize_run(config: RunConfig, framework: str | None = None) -> dict:
    if framework not in (None, "tensorflow", "torch"):
        raise ValueError("Select tensorflow, torch or no framework")
    random.seed(config.seed)
    import numpy as np
    np.random.seed(config.seed)
    if framework == "tensorflow":
        import tensorflow as tf
        tf.keras.utils.set_random_seed(config.seed)
        tf.config.experimental.enable_op_determinism()
    elif framework == "torch":
        import torch
        torch.manual_seed(config.seed)
        torch.use_deterministic_algorithms(True)
    record = {"seed": config.seed, "config_digest": config.digest, "framework": framework,
              "pythonhashseed_at_launch": os.environ.get("PYTHONHASHSEED"),
              "limits": "Hash seed must be set before launch; cross-platform/version bitwise parity is not guaranteed."}
    logging.getLogger("covid19_sentiment").info("Run initialized: %s", record)
    return record
