import json

import evaluate
from poetry import evaluate as poetry_evaluate


def test_evaluate_schema_matches_lstm(tiny_transformer_run, fixture_data, tmp_path, monkeypatch):
    monkeypatch.setattr(poetry_evaluate, "SEQ_LEN", 32)
    out = tmp_path / "e.json"
    assert evaluate.main(["--data", str(fixture_data), "--run", str(tiny_transformer_run), "--out", str(out)]) == 0
    e = json.loads(out.read_text(encoding="utf-8"))
    assert {"val", "train", "baselines", "next_char", "per_poet", "attribution", "context", "history"} <= e.keys()
    assert e["val"]["bpc"] > 0
