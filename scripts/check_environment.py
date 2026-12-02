"""Sequential CPU compatibility checks using only synthetic, locally created models."""

import argparse
import gc
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from src.config import PROJECT_ROOT, load_config
from src.reproducibility import initialize_run

CASES = ("common", "tensorflow", "transformers", "nltk", "streamlit")


def compatibility_environment() -> dict[str, str]:
    runtime = PROJECT_ROOT / ".runtime"
    return dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_NUM_INTEROP_THREADS="1", TF_NUM_INTRAOP_THREADS="1",
                OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0", PYTHONHASHSEED="42",
                MPLCONFIGDIR=str(runtime / "matplotlib"), HF_HOME=str(runtime / "huggingface"),
                TORCH_HOME=str(runtime / "torch"), XDG_CACHE_HOME=str(runtime / "cache"))


def hashes(root: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()}


def check_case(case: str) -> None:
    (PROJECT_ROOT / ".runtime").mkdir(exist_ok=True)
    if case == "common":
        failures = []
        for name in ("numpy", "pandas", "sklearn", "emoji", "contractions", "jupyter",
                     "ipykernel", "matplotlib", "seaborn", "datasets", "pytest", "psutil"):
            try:
                importlib.import_module(name)
            except Exception as exc:
                failures.append(name)
                print("LIBRARY_RESULT " + json.dumps({"name": name, "pass": False,
                                                       "error_type": type(exc).__name__}), flush=True)
            else:
                print("LIBRARY_RESULT " + json.dumps({"name": name, "pass": True}), flush=True)
        import numpy as np
        np.testing.assert_array_equal(np.array([1, 2]) + 1, [2, 3])
        if "pandas" not in failures:
            import pandas as pd
            assert pd.DataFrame({"x": [1, 2]}).x.sum() == 3
        if "sklearn" not in failures:
            from sklearn.metrics import accuracy_score
            assert accuracy_score([0, 1], [0, 1]) == 1
        if failures:
            raise RuntimeError(f"Required library imports failed: {failures}")
    elif case == "tensorflow":
        import numpy as np
        import tensorflow as tf
        from tensorflow.keras.preprocessing.text import Tokenizer
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        initialize_run(load_config(), "tensorflow")
        assert not tf.config.list_physical_devices("GPU")
        with tf.device("/CPU:0"):
            np.testing.assert_allclose(tf.matmul([[1., 2.]], [[3.], [4.]]).numpy(), [[11.]])
            tokenizer = Tokenizer(oov_token="<OOV>")
            tokenizer.fit_on_texts(["synthetic alpha", "synthetic beta"])
            x = pad_sequences(tokenizer.texts_to_sequences(["alpha unknown"]), maxlen=4, padding="post")
            assert x.shape == (1, 4) and x[0, 1] == 1 and x[0, -1] == 0
            model = tf.keras.Sequential([tf.keras.Input(shape=(2,)), tf.keras.layers.Dense(3, activation="softmax")])
            probe = np.array([[1., 2.]], dtype=np.float32)
            expected = model(probe, training=False).numpy()
            with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / ".runtime") as tmp:
                path = Path(tmp) / "synthetic.keras"
                model.save(path)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
                loaded = tf.keras.models.load_model(path, safe_mode=True)
                np.testing.assert_allclose(expected, loaded(probe, training=False).numpy(), atol=1e-6)
            assert np.isfinite(expected).all() and expected.shape == (1, 3)
        print("KERAS_VERSION", tf.keras.__version__)
    elif case == "transformers":
        import numpy as np
        import torch
        from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                                  DistilBertConfig, BertTokenizerFast)
        import accelerate
        initialize_run(load_config(), "torch")
        assert torch.version.cuda is None
        assert (torch.tensor([[1., 2.]]) @ torch.tensor([[3.], [4.]])).item() == 11
        print("TORCH_CPU_PASS", flush=True)
        config = DistilBertConfig(vocab_size=16, max_position_embeddings=128, n_layers=1,
                                 n_heads=2, dim=16, hidden_dim=32, num_labels=3,
                                 id2label=dict(enumerate(load_config().labels)),
                                 label2id={v: k for k, v in enumerate(load_config().labels)})
        model = AutoModelForSequenceClassification.from_config(config).cpu().eval()
        inputs = {"input_ids": torch.tensor([[2, 5, 3]]), "attention_mask": torch.ones((1, 3), dtype=torch.long)}
        with torch.inference_mode():
            expected = model(**inputs).logits.numpy()
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / ".runtime") as tmp:
            folder = Path(tmp)
            model.save_pretrained(folder, safe_serialization=True)
            vocab = folder / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nsynthetic\nalpha\n", encoding="utf-8")
            BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(folder)
            manifest = hashes(folder)
            assert "model.safetensors" in manifest
            assert hashes(folder) == manifest
            tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
            assert len(tokenizer("synthetic", max_length=128, truncation=True)["input_ids"]) <= 128
            loaded = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True).eval()
            with torch.inference_mode():
                np.testing.assert_allclose(expected, loaded(**inputs).logits.numpy(), atol=1e-6)
            del loaded
            gc.collect()
        assert np.isfinite(expected).all() and expected.shape == (1, 3)
        print("TRANSFORMERS_SYNTHETIC_SERIALIZATION_PASS", flush=True)
        from transformers import Trainer
        assert Trainer is not None and accelerate.__version__
    elif case == "nltk":
        from scripts.provision_nltk import verify_resources
        import nltk
        nltk.download = lambda *a, **k: (_ for _ in ()).throw(AssertionError("No runtime downloads"))
        verify_resources()
    elif case == "streamlit":
        import streamlit
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_string("import streamlit as st\nst.write('M1 synthetic runtime check')").run(timeout=30)
        assert not app.exception
        assert app.markdown[0].value == "M1 synthetic runtime check"
    else:
        raise ValueError(case)
    print(f"CASE_PASS {case}")


def run_all() -> dict:
    import psutil
    runtime = PROJECT_ROOT / ".runtime"
    runtime.mkdir(exist_ok=True)
    report = {"evidence_mode": "synthetic_compatibility", "python": sys.version.split()[0],
              "platform": sys.platform, "cpu_only": True,
              "available_ram_before_mib": round(psutil.virtual_memory().available / 2**20, 1), "cases": []}
    env = compatibility_environment()
    for case in CASES:
        started = time.monotonic()
        peak = 0
        with (runtime / f"probe-{case}.log").open("w", encoding="utf-8") as log:
            child = subprocess.Popen([sys.executable, "-m", "scripts.check_environment", "--case", case],
                                     cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            while child.poll() is None:
                try:
                    parent = psutil.Process(child.pid)
                    processes = [parent] + parent.children(recursive=True)
                    rss = 0
                    for process in processes:
                        try:
                            rss += process.memory_info().rss
                        except psutil.NoSuchProcess:
                            pass
                    peak = max(peak, rss)
                except psutil.NoSuchProcess:
                    pass
                if time.monotonic() - started > 300:
                    try:
                        for descendant in psutil.Process(child.pid).children(recursive=True):
                            descendant.kill()
                    except psutil.NoSuchProcess:
                        pass
                    child.kill()
                    child.wait()
                    raise TimeoutError(f"Compatibility timeout: {case}")
                time.sleep(0.1)
        result = {"case": case, "returncode": child.returncode,
                  "seconds": round(time.monotonic() - started, 2),
                  "sampled_peak_process_tree_rss_mib": round(peak / 2**20, 1)}
        output = (runtime / f"probe-{case}.log").read_text(encoding="utf-8", errors="replace")
        if case == "common":
            result["library_imports"] = [json.loads(line.removeprefix("LIBRARY_RESULT "))
                                         for line in output.splitlines() if line.startswith("LIBRARY_RESULT ")]
        if case == "transformers":
            result["torch_cpu_pass"] = "TORCH_CPU_PASS" in output
            result["synthetic_serialization_pass"] = "TRANSFORMERS_SYNTHETIC_SERIALIZATION_PASS" in output
        report["cases"].append(result)
        print(json.dumps(result), flush=True)
    report["versions"] = {name: importlib.metadata.version(name) for name in (
        "tensorflow", "keras", "torch", "transformers", "numpy", "streamlit", "pandas", "scikit-learn",
        "nltk", "emoji", "contractions", "jupyter", "ipykernel", "matplotlib", "seaborn", "datasets",
        "accelerate", "pytest", "pip")}
    report["available_ram_after_mib"] = round(psutil.virtual_memory().available / 2**20, 1)
    out = PROJECT_ROOT / "reports/manifests/environment/compatibility.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if any(item["returncode"] for item in report["cases"]):
        raise RuntimeError("Compatibility failure; inspect .runtime/probe-*.log")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    if args.case:
        check_case(args.case)
    else:
        run_all()
