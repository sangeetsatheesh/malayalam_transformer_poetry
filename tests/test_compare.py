import json

import pytest

from compare import main
from poetry.generate import SAMPLE_SEEDS

BUCKETS = [(0, 1), (1, 4)]


def write_model(folder, version, *, val_bpc=2.0, train_bpc=1.5, top1=0.5, top5=0.8, f1=0.3, att=0.9,
                params=5_000_000, train_seconds=100.0, chars_per_s=50.0, vocab_size=106,
                corpus_train=1000, samples=None):
    folder.mkdir(parents=True)
    ev = {
        "model_version": version,
        "architecture": {"params": params, "vocab_size": vocab_size},
        "corpus": {"train_chars": corpus_train, "val_chars": 100, "train_works": 10, "val_works": 2},
        "train": {"bpc": train_bpc, "top1": top1, "top5": top5},
        "val": {"bpc": val_bpc, "top1": top1, "top5": top5},
        "baselines": {"uniform_bpc": 6.7, "unigram_bpc": 5.0, "bigram_bpc": 4.0},
        "next_char": {"macro_f1": f1},
        "attribution": {"macro_f1": att, "matrix": [[1, 0], [0, 1]]},
        "context": [{"from": a, "to": b, "top1": 0.1 * (i + 1)} for i, (a, b) in enumerate(BUCKETS)],
    }
    metrics = {"params": params}
    if train_seconds is not None:
        metrics["train_seconds"] = train_seconds
    dump = lambda name, obj: (folder / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    dump("eval.json", ev)
    dump("metrics.json", metrics)
    dump("speed.json", {"chars_per_s": chars_per_s, "machine": "laptop"})
    dump("sweep.json", [{"name": "a", "val_bpc": val_bpc}])
    samples = samples or {("ezhuthachan", "പൂവ്"): f"{version} one", ("ezhuthachan", "അമ്മ"): f"{version} extra",
                          ("ulloor", "പൂവ്"): f"{version} two"}
    (folder / "samples.txt").write_text(
        "\n".join(f"## {p} · {s}\n{t}\n" for (p, s), t in samples.items()), encoding="utf-8")


def run(tmp_path, lstm_kw=None, tf_kw=None):
    write_model(tmp_path / "l", "lstm-v2", **(lstm_kw or {}))
    write_model(tmp_path / "t", "transformer-v1", **(tf_kw or {}))
    out = tmp_path / "out.json"
    code = main(["--lstm", str(tmp_path / "l"), "--transformer", str(tmp_path / "t"), "--out", str(out)])
    return code, (json.loads(out.read_text(encoding="utf-8")) if out.exists() else None)


def row(result, key):
    return next(r for r in result["metrics"] if r["key"] == key)


def test_winner_lower_is_better(tmp_path):
    code, r = run(tmp_path, {"val_bpc": 2.0}, {"val_bpc": 1.8})
    assert code == 0
    assert row(r, "val_bpc")["winner"] == "transformer"
    assert row(r, "val_bpc")["better"] == "lower"
    assert [m["key"] for m in r["metrics"]][:2] == ["val_bpc", "overfit_gap_bpc"]
    assert r["context"]["buckets"] == ["0–1", "1–4"]
    assert r["models"]["lstm"]["version"] == "lstm-v2"


def test_winner_higher_is_better(tmp_path):
    code, r = run(tmp_path, {"top1": 0.60}, {"top1": 0.55})
    assert row(r, "val_top1")["winner"] == "lstm"


def test_tie_under_half_percent(tmp_path):
    code, r = run(tmp_path, {"val_bpc": 2.000}, {"val_bpc": 2.009})
    assert row(r, "val_bpc")["winner"] == "tie"


def test_params_has_no_winner(tmp_path):
    code, r = run(tmp_path, {"params": 5_000_000}, {"params": 5_900_000})
    assert row(r, "params")["winner"] is None
    assert row(r, "params")["better"] == "neutral"


def test_missing_train_seconds_gives_null_and_no_winner(tmp_path):
    code, r = run(tmp_path, {"train_seconds": None}, {})
    assert r["models"]["lstm"]["train_seconds"] is None
    assert row(r, "train_seconds")["winner"] is None


def test_refuses_mismatched_vocab(tmp_path, capsys):
    code, r = run(tmp_path, {"vocab_size": 106}, {"vocab_size": 107})
    assert code == 2
    assert r is None
    assert "vocabular" in capsys.readouterr().err


def test_refuses_mismatched_split(tmp_path):
    code, r = run(tmp_path, {}, {"corpus_train": 999})
    assert code == 2


def test_one_sample_per_poet_with_first_seed_paired(tmp_path):
    # transformer file lists them in the opposite order; pairing must follow poet and seed
    rev = {("ulloor", "പൂവ്"): "T two", ("ezhuthachan", "അമ്മ"): "T extra", ("ezhuthachan", "പൂവ്"): "T one"}
    code, r = run(tmp_path, {}, {"samples": rev})
    got = {(s["poet"], s["seed"]): (s["lstm"], s["transformer"]) for s in r["samples"]}
    assert got == {
        ("ezhuthachan", SAMPLE_SEEDS[0]): ("lstm-v2 one", "T one"),
        ("ulloor", SAMPLE_SEEDS[0]): ("lstm-v2 two", "T two"),
    }


@pytest.mark.parametrize("side", ["lstm", "transformer"])
def test_refuses_poet_missing_first_seed(tmp_path, capsys, side):
    bad = {("ezhuthachan", "പൂവ്"): "x", ("ulloor", "അമ്മ"): "y"}
    kw = {"samples": bad}
    code, r = run(tmp_path, kw if side == "lstm" else {}, kw if side == "transformer" else {})
    assert code == 2
    assert r is None
    assert "ulloor" in capsys.readouterr().err
