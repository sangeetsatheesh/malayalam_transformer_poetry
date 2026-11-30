import json
import zipfile

import poetry.data
import train
from poetry.data import load_works, split_works

CORE = ["model.keras", "vocab.json", "metrics.json", "copy_index.npy", "samples.txt"]


def test_tiny_training_writes_run(tiny_transformer_run):
    for f in CORE:
        assert (tiny_transformer_run / f).exists()
    assert json.loads((tiny_transformer_run / "copy_index.npy.json").read_text())["k"] == 40


def test_chars_per_step_matches_lstm():
    a = train.parse_args(["--data", "x", "--out", "y"])
    assert a.batch * a.context == 128 * 256
    assert (a.steps, a.epochs, a.patience, a.seed, a.model_version) == (1000, 60, 5, 0, "transformer-v1")


def test_same_split_as_lstm(tiny_transformer_run, fixture_data):
    assert train.split_works is poetry.data.split_works
    expected = [w.title for w in split_works(load_works(fixture_data), seed=0)[1]]
    metrics = json.loads((tiny_transformer_run / "metrics.json").read_text())
    assert metrics["val_titles"] == expected


def test_metrics_keys_and_time(tiny_transformer_run):
    m = json.loads((tiny_transformer_run / "metrics.json").read_text())
    assert {"val_bpc", "epochs", "params", "train_seconds", "history"} <= m.keys()
    assert m["train_seconds"] > 0
    assert len(m["history"]) == m["epochs"]


def test_saved_model_has_no_optimizer_state(tiny_transformer_run):
    with zipfile.ZipFile(tiny_transformer_run / "model.keras") as z:
        assert not json.loads(z.read("config.json")).get("compile_config")
        assert not any("optimizer" in n for n in z.namelist())
