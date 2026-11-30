"""Combine two model result folders into one comparison.json:
`python compare.py --lstm models/lstm-v2 --transformer models/transformer-v1 --out comparison.json`."""

import argparse
import json
import re
import sys
from pathlib import Path

from poetry.generate import SAMPLE_SEEDS

TIE = 0.005  # relative difference under 0.5% is a tie
SAMPLE_HEADER = re.compile(r"^## (.+?) · (.*)$", re.MULTILINE)

# (key, label, better, getter(model_data) -> number or None)
METRICS = [
    ("val_bpc", "Validation bits per character", "lower", lambda m: m["eval"]["val"]["bpc"]),
    ("overfit_gap_bpc", "Overfit gap (validation minus training bpc)", "lower",
     lambda m: m["eval"]["val"]["bpc"] - m["eval"]["train"]["bpc"]),
    ("val_top1", "Validation top-1 accuracy", "higher", lambda m: m["eval"]["val"]["top1"]),
    ("val_top5", "Validation top-5 accuracy", "higher", lambda m: m["eval"]["val"]["top5"]),
    ("next_char_macro_f1", "Next-character macro F1", "higher", lambda m: m["eval"]["next_char"]["macro_f1"]),
    ("attribution_macro_f1", "Poet attribution macro F1", "higher", lambda m: m["eval"]["attribution"]["macro_f1"]),
    ("params", "Parameters", "neutral", lambda m: m["params"]),
    ("train_seconds", "Training time (seconds)", "lower", lambda m: m["train_seconds"]),
    ("chars_per_s", "Generation speed (characters per second)", "higher", lambda m: m["speed"]["chars_per_s"]),
]


class ComparisonError(Exception):
    pass


def _load_json(path: Path, required: bool = True):
    if not path.exists():
        if required:
            raise ComparisonError(f"missing {path}")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(folder: Path) -> dict:
    folder = Path(folder)
    ev = _load_json(folder / "eval.json")
    metrics = _load_json(folder / "metrics.json", required=False) or {}
    sweep = _load_json(folder / "sweep.json", required=False) or []
    speed = _load_json(folder / "speed.json")
    samples = folder / "samples.txt"
    if not samples.exists():
        raise ComparisonError(f"missing {samples}")
    return {
        "eval": ev,
        "version": ev["model_version"],
        "params": ev["architecture"].get("params", metrics.get("params")),
        "train_seconds": metrics.get("train_seconds"),
        "speed": speed,
        "sweep": sweep,
        "samples": parse_samples(samples.read_text(encoding="utf-8")),
    }


def parse_samples(text: str) -> dict:
    """{(poet, seed): text} from `## <poet> · <seed>` blocks."""
    heads = list(SAMPLE_HEADER.finditer(text))
    out = {}
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        out[(h.group(1), h.group(2))] = text[h.end():end].strip("\n")
    return out


def winner(better: str, a, b):
    """'lstm' / 'transformer' / 'tie', or None when there is nothing to rank."""
    if better == "neutral" or a is None or b is None:
        return None
    scale = max(abs(a), abs(b))
    if scale == 0 or abs(a - b) / scale < TIE:
        return "tie"
    if better == "lower":
        return "lstm" if a < b else "transformer"
    return "lstm" if a > b else "transformer"


def check_comparable(lstm: dict, tf: dict) -> None:
    for key in ("vocab_size",):
        if lstm["eval"]["architecture"].get(key) != tf["eval"]["architecture"].get(key):
            raise ComparisonError(
                f"the vocabularies differ ({key}: {lstm['eval']['architecture'].get(key)} vs "
                f"{tf['eval']['architecture'].get(key)}), so the comparison is invalid")
    if lstm["eval"]["corpus"] != tf["eval"]["corpus"]:
        raise ComparisonError(
            f"the train/validation split differs ({lstm['eval']['corpus']} vs {tf['eval']['corpus']}), "
            "so the comparison is invalid")


def bucket_labels(ev: dict) -> list:
    return [f"{c['from']}–{c['to']}" for c in ev["context"]]


def build(lstm_dir: Path, tf_dir: Path) -> dict:
    models = {"lstm": load_model(lstm_dir), "transformer": load_model(tf_dir)}
    lstm, tf = models["lstm"], models["transformer"]
    check_comparable(lstm, tf)

    buckets = bucket_labels(lstm["eval"])
    if buckets != bucket_labels(tf["eval"]):
        raise ComparisonError("the context buckets differ between the two models")
    seed = SAMPLE_SEEDS[0]
    poets = list(dict.fromkeys(poet for poet, _ in lstm["samples"]))
    for poet in poets:
        for name, m in models.items():
            if (poet, seed) not in m["samples"]:
                raise ComparisonError(f"{name} samples.txt has no sample for {poet} with the seed {seed}")

    rows = []
    for key, label, better, get in METRICS:
        a, b = get(lstm), get(tf)
        row = {"key": key, "label": label, "lstm": a, "transformer": b, "better": better}
        row["winner"] = winner(better, a, b)
        rows.append(row)

    return {
        "models": {
            name: {
                "version": m["version"],
                "params": m["params"],
                "train_seconds": m["train_seconds"],
                "chars_per_s": m["speed"]["chars_per_s"],
                "speed_machine": m["speed"].get("machine", ""),
                "sweep": m["sweep"],
            }
            for name, m in models.items()
        },
        "metrics": rows,
        "context": {
            "buckets": buckets,
            "lstm": [c["top1"] for c in lstm["eval"]["context"]],
            "transformer": [c["top1"] for c in tf["eval"]["context"]],
        },
        "attribution": {
            name: {
                "macro_f1": m["eval"]["attribution"]["macro_f1"],
                "confusion": m["eval"]["attribution"]["matrix"],
            }
            for name, m in models.items()
        },
        "baselines": lstm["eval"]["baselines"],
        "samples": [
            {"poet": poet, "seed": seed, "lstm": lstm["samples"][(poet, seed)],
             "transformer": tf["samples"][(poet, seed)]}
            for poet in poets
        ],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lstm", required=True, type=Path)
    p.add_argument("--transformer", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)
    try:
        result = build(args.lstm, args.transformer)
    except ComparisonError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
