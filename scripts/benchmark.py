"""Time guarded generation on this machine:
`python scripts/benchmark.py --run models/transformer-v1 --out speed.json --model transformer`
Run it with --model lstm on the LSTM run too, so both numbers come from the same machine."""

import argparse
import json
import os
import time
from pathlib import Path

# One thread, like the serving unit, set before numpy/keras are imported.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np

from poetry.data import Vocab
from poetry.generate import generate
from poetry.guard import CopyIndex

LENGTH = 400
POET = "kumaran_asan"


def load_stepper(kind: str, run: Path):
    if kind == "lstm":
        from serve.app import load_lstm_stepper

        return load_lstm_stepper(run)
    from poetry_transformer.serve import load_transformer_stepper

    return load_transformer_stepper(run)


def benchmark(run: Path, kind: str, seed: str, n: int, machine: str) -> dict:
    vocab = Vocab.load(run / "vocab.json")
    guard = CopyIndex.load(run / "copy_index.npy")
    stepper = load_stepper(kind, run)
    rng = np.random.default_rng(0)
    chars, seconds = 0, 0.0
    for _ in range(n):
        t0 = time.perf_counter()
        text = generate(stepper, vocab, POET, seed, length=LENGTH, guard=guard, rng=rng)
        seconds += time.perf_counter() - t0
        chars += len(text)
    return {"chars_per_s": chars / seconds, "machine": machine, "threads": 1}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="folder with model.keras, vocab.json, copy_index.npy")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--machine", default="PC (WSL2, CPU)")
    p.add_argument("--model", choices=["lstm", "transformer"], default="transformer")
    p.add_argument("--n", type=int, default=5, help="number of generations to time")
    p.add_argument("--seed", default="പൂവ്", help="seed text; its characters must be in the vocab")
    args = p.parse_args(argv)
    result = benchmark(args.run, args.model, args.seed, args.n, args.machine)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{result['chars_per_s']:.1f} characters/s ({args.model}, {args.machine})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
