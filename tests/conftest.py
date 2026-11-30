import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from pathlib import Path

import tensorflow as tf

# The stepper tests compare numpy against Keras at 1e-4. On NVIDIA GPUs, TF32 matmuls
# drift by ~2e-3, so use full float32 precision in tests (serving runs on CPU anyway).
tf.config.experimental.enable_tensor_float_32_execution(False)

import pytest

FIXTURE_DATA = Path(__file__).parent / "fixtures" / "raw"


@pytest.fixture(scope="session")
def fixture_data():
    return FIXTURE_DATA


@pytest.fixture(scope="session")
def tiny_transformer_run(tmp_path_factory, fixture_data):
    import train

    out = tmp_path_factory.mktemp("tiny_run")
    train.run(["--tiny", "--data", str(fixture_data), "--out", str(out)])
    return out
