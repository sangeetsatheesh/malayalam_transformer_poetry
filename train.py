"""Train the poet-conditioned character transformer: `python train.py --data data/raw --out runs/x`."""

import argparse
import json
import math
import time
from pathlib import Path

import keras

from poetry.data import POETS, Vocab, load_works, make_dataset, split_works, validation_data
from poetry.generate import write_samples
from poetry.guard import CopyIndex
from poetry_transformer.model import build_transformer
from poetry_transformer.stepper import TransformerStepper

TINY = dict(d_model=16, layers=1, heads=2, context=32, batch=4, steps=5, epochs=1)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--steps", type=int, default=1000, help="steps per epoch")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model-version", default="transformer-v1")
    p.add_argument("--tiny", action="store_true", help="smoke-test sizes for tests/CI")
    args = p.parse_args(argv)
    if args.tiny:
        for k, v in TINY.items():
            setattr(args, k, v)
    return args


def lean_copy(model: keras.Model) -> keras.Model:
    """Same architecture and weights, never compiled, so the saved file carries no optimizer state."""
    lean = keras.Model.from_config(model.get_config())
    lean.set_weights(model.get_weights())
    return lean


def run(argv=None) -> keras.Model:
    args = parse_args(argv)
    keras.utils.set_random_seed(args.seed)
    works = load_works(args.data)
    train_works, val_works = split_works(works, seed=args.seed)
    vocab = Vocab.build(w.text for w in works)
    vocab.model_version = args.model_version

    train_ds = make_dataset(train_works, vocab, args.context, args.batch, args.seed)
    val_ds = validation_data(val_works, vocab, args.context, args.batch)
    model = build_transformer(
        vocab.size,
        len(POETS),
        d_model=args.d_model,
        layers=args.layers,
        heads=args.heads,
        context=args.context,
        dropout=args.dropout,
        lr=args.lr,
    )
    started = time.perf_counter()
    history = model.fit(
        train_ds,
        steps_per_epoch=args.steps,
        epochs=args.epochs,
        validation_data=val_ds,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=args.patience, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
        ],
        shuffle=False,
        verbose=2,
    )
    train_seconds = time.perf_counter() - started
    val_loss = float(model.evaluate(val_ds, verbose=0))
    metrics = {
        "val_bpc": val_loss / math.log(2),
        "epochs": len(history.history["loss"]),
        "params": int(model.count_params()),
        "train_seconds": train_seconds,
        "val_titles": [w.title for w in val_works],
        "history": [  # training loss has dropout on; evaluate.py measures both without it
            {"epoch": i + 1, "train_bpc": a / math.log(2), "val_bpc": b / math.log(2)}
            for i, (a, b) in enumerate(zip(history.history["loss"], history.history["val_loss"]))
        ],
    }

    args.out.mkdir(parents=True, exist_ok=True)
    lean_copy(model).save(args.out / "model.keras")
    vocab.save(args.out / "vocab.json")
    (args.out / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    guard = CopyIndex.build((w.text for w in works), k=40)
    guard.save(args.out / "copy_index.npy")
    write_samples(TransformerStepper(model), vocab, guard, args.out / "samples.txt", args.seed)
    print(f"val_bpc={metrics['val_bpc']:.4f} epochs={metrics['epochs']} params={metrics['params']}")
    return model


def main(argv=None) -> int:
    run(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
