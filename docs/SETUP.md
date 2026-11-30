# Setup on the PC (WSL2)

CUDA, the GPU driver and WSL2 itself are covered in the malayalam_poetry repo's
`docs/SETUP-WSL2.md`; do that first and come back here.

## 1. Install

Both repos live on the Linux filesystem (`~/`, not `/mnt/c`).

```bash
git clone https://github.com/sangeetsatheesh/malayalam_poetry ~/malayalam_poetry
git -C ~/malayalam_poetry checkout v2.0.0
git clone <this repo> ~/malayalam_transformer_poetry && cd ~/malayalam_transformer_poetry
python3 -m venv ~/venv-transformer && source ~/venv-transformer/bin/activate

# Training (GPU). The requirements file installs malayalam-poetry from the v2.0.0 git URL;
# to use the local checkout instead, run `pip install -e ~/malayalam_poetry` first.
pip install -r requirements-train.txt
# CPU only (serving, tests): pip install -r requirements-dev.txt
pip install -e .
pytest -q
```

## 2. Train, evaluate, compare

The corpus is the poetry repo's `data/raw` (built there with `scripts/build_corpus.py`).

```bash
python train.py --data ~/malayalam_poetry/data/raw --out models/transformer-v1
python evaluate.py --data ~/malayalam_poetry/data/raw --run models/transformer-v1
python scripts/benchmark.py --run models/transformer-v1 --out models/transformer-v1/speed.json --model transformer
python scripts/benchmark.py --run ~/malayalam_poetry/models/lstm-v2 --out ~/malayalam_poetry/models/lstm-v2/speed.json --model lstm
python compare.py --lstm ~/malayalam_poetry/models/lstm-v2 --transformer models/transformer-v1 --out comparison.json
```

`evaluate.py` writes `eval.json` into the run folder. `benchmark.py` times five guarded
400-character generations on this machine; run it for both models on the same machine so
the speeds are comparable. It takes `--machine`, `--n` and `--seed` (default `പൂവ്`, which
must be in the run's vocabulary).

Early stopping uses each model's own validation windows (512 characters for the transformer, 256 for the LSTM), while final scoring and sweep selection both use `evaluate.py`'s 256-character windows.

## 3. Run the service

The LSTM service listens on 8090 and the transformer service on 8091, side by side:

```bash
# in ~/malayalam_poetry
POETRY_ARTIFACTS=models/lstm-v2 uvicorn serve.app:app --host 127.0.0.1 --port 8090

# in this repo
POETRY_ARTIFACTS=models/transformer-v1 uvicorn poetry_transformer.serve:app --host 127.0.0.1 --port 8091

curl http://127.0.0.1:8091/demos/poetry-transformer/api/health   # {"ok":true,"model":"transformer-v1"}
```

The API is the LSTM's (same endpoints, fields, limits and error codes), under
`/demos/poetry-transformer/api`. The artifacts folder needs `model.keras`, `vocab.json` and
`copy_index.npy`. For the laptop, `deploy/poetry-transformer-demo.service` mirrors the LSTM
unit (same hardening and limits) with the app under `/opt/poetry-transformer-demo/`.
