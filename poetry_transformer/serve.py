"""HTTP service for the transformer demo: the LSTM service's app around a TransformerStepper."""

import os
from pathlib import Path

from serve.app import create_app as _create_app

PREFIX = "/demos/poetry-transformer/api"


def load_transformer_stepper(artifacts_dir: Path):
    import keras

    import poetry_transformer.model  # noqa: F401  registers the custom layers for deserialisation
    from poetry_transformer.stepper import TransformerStepper

    return TransformerStepper(keras.saving.load_model(Path(artifacts_dir) / "model.keras", compile=False))


def create_app(artifacts_dir: Path, **kwargs):
    kwargs.setdefault("prefix", PREFIX)
    kwargs.setdefault("load_stepper", load_transformer_stepper)
    return _create_app(artifacts_dir, **kwargs)


def __getattr__(name):
    # Built lazily so importing this module (tests) does not need POETRY_ARTIFACTS.
    if name == "app":
        global app
        app = create_app(Path(os.environ["POETRY_ARTIFACTS"]))
        return app
    raise AttributeError(name)
