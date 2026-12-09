import importlib.util
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from poetry.data import Vocab
from poetry.text import is_malayalam_letter
from poetry_transformer.serve import PREFIX, create_app

URL = f"{PREFIX}/generate"


@pytest.fixture(scope="session")
def vocab(tiny_transformer_run):
    return Vocab.load(tiny_transformer_run / "vocab.json")


@pytest.fixture(scope="session")
def seed(vocab):
    return "".join([c for c in vocab.chars if is_malayalam_letter(c)][:3])


@pytest.fixture(scope="session")
def client(tiny_transformer_run):
    return TestClient(create_app(tiny_transformer_run))


def post(client, body, ip=None):
    headers = {"CF-Connecting-IP": ip} if ip else {}
    return client.post(URL, json=body, headers=headers)


def test_prefix_is_the_transformer_demo():
    assert PREFIX == "/demos/poetry-transformer/api"


def test_health_reports_transformer_v1(client):
    r = client.get(f"{PREFIX}/health")
    assert r.json() == {"ok": True, "model": "transformer-v1"}


def test_generate_happy_path(client, seed):
    r = post(client, {"poet": "kumaran_asan", "seed": seed, "length": 60})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == "transformer-v1"
    assert body["text"].startswith(seed)


def test_unknown_poet_is_400(client):
    r = post(client, {"poet": "nobody", "seed": "അ"})
    assert r.status_code == 400
    assert r.json()["error"] == "unknown_poet"


def test_rate_limit_is_429_per_ip(tiny_transformer_run, seed):
    # The limit is set here so the test holds whatever the library's default is (10 up to
    # malayalam_poetry v2.0.0, 20 from v2.1.0).
    c = TestClient(create_app(tiny_transformer_run, rate_per_min=10))
    body = {"poet": "ulloor", "seed": seed, "length": 5}
    for _ in range(10):
        assert post(c, body, "1.2.3.4").status_code == 200
    r = post(c, body, "1.2.3.4")
    assert r.status_code == 429
    assert r.json() == {"error": "rate_limited"}
    assert int(r.headers["Retry-After"]) >= 1
    assert post(c, body, "5.6.7.8").status_code == 200


def test_lazy_app_needs_the_env_var(tiny_transformer_run, monkeypatch):
    import poetry_transformer.serve as serve_module

    monkeypatch.setenv("POETRY_ARTIFACTS", str(tiny_transformer_run))
    monkeypatch.delattr(serve_module, "app", raising=False)
    app = serve_module.app
    assert TestClient(app).get(f"{PREFIX}/health").json()["model"] == "transformer-v1"
    with pytest.raises(AttributeError):
        serve_module.nothing_here


def _load_benchmark():
    path = Path(__file__).parent.parent / "scripts" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_speed_benchmark_writes_json(tiny_transformer_run, seed, tmp_path):
    out = tmp_path / "speed.json"
    rc = _load_benchmark().main(
        ["--run", str(tiny_transformer_run), "--out", str(out), "--machine", "test box",
         "--n", "2", "--seed", seed]
    )
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert set(data) == {"chars_per_s", "machine", "threads"}
    assert data["threads"] == 1
    assert data["machine"] == "test box"
    assert data["chars_per_s"] > 0


def test_benchmark_pins_single_thread_env():
    import os
    _load_benchmark()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        assert os.environ[name] == "1"
