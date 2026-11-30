"""Score a trained transformer run with the LSTM's evaluation: `python evaluate.py --data ... --run ...`."""

from pathlib import Path

from poetry.evaluate import main as poetry_main


def load_transformer(run: Path):
    import keras

    import poetry_transformer.model  # noqa: F401  registers the custom layers

    return keras.saving.load_model(run / "model.keras")


def main(argv=None) -> int:
    return poetry_main(argv, load_model=load_transformer)


if __name__ == "__main__":
    raise SystemExit(main())
