# Transformer vs LSTM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train lstm-v2 and a size-matched character-level transformer on the same Malayalam corpus, serve both, and show them side by side on a new "Transformer vs LSTM" site page with a model switch and comparison stats.

**Architecture:** Three repos, three parts, each ending in working, tested software. Part A packages `malayalam_poetry` and adds lstm-v2 training. Part B builds the transformer in `malayalam_transformer_poetry`, importing everything shared from `malayalam_poetry` at a pinned tag. Part C adds the page, demo switch, stats and ops in `sangeetsatheesan`. Training runs on Sangeet's PC (WSL2, RTX 4090) via Remote Control; everything else is built and tested in the cloud on CPU with tiny models.

**Tech Stack:** Python 3.12, TensorFlow 2.21 / Keras 3.15.1, numpy 2.5.5, FastAPI 0.165, pytest 9.2; Astro 7, vitest, Playwright; Caddy, systemd, bash.

**Spec:** `docs/superpowers/specs/2026-11-30-transformer-vs-lstm-design.md` (this repo)

## Global Constraints

- Branches are named `feature/<three words>`: `feature/lstm-v2-training` (poetry repo), `feature/transformer-model-training` (this repo), `feature/transformer-comparison-page` (site).
- Same data, same split, same scoring: `load_works`, `split_works(seed=0)`, `Vocab.build` over all works, and `evaluate.evaluate()` from `malayalam_poetry`. Nothing shared is copied into this repo.
- Pinned versions as in `malayalam_poetry/requirements-*.txt` (tensorflow[and-cuda]==2.21.0 for training, tensorflow-cpu==2.21.0 for serving, keras==3.15.1, numpy==2.5.5).
- Matched budget for both models: 32,768 characters per optimizer step, 1,000 steps per epoch, at most 60 epochs, early stopping patience 5 on `val_loss` with best weights restored, `ReduceLROnPlateau(factor=0.5, patience=2)`, seed 0. Three configurations each; the best by validation bpc ships.
- Transformer size within 4.5M–6M parameters (lstm-v1 is 5.47M).
- No GPU for serving. The transformer API matches the LSTM API: same endpoints, request fields, limits and error codes.
- Only public-domain text; the copy guard (k=40) runs on every generated poem.

## Review Focus

1. A seed plus generated text longer than the transformer's 512-character context: generation must keep going (sliding window), not crash or degrade to nonsense. Test in Task B2.
2. Copy-guard rewind on the transformer stepper: rewinding to an earlier state and continuing must give the same logits as a fresh run to that point. Test in Task B2.
3. One service down: the site's switch must show that side's offline state and never show the other model's poem under its label. Test in Task C2.
4. Rapid switching while a request is in flight: a late response must land on the model that sent it, not the one now selected. Test in Task C2.
5. `evaluate.evaluate()` called on a transformer must not need the LSTM's custom layers registered, and must run with `SEQ_LEN=256` inside a 512 context. Test in Task B3.

---

## Part A: `malayalam_poetry`, branch `feature/lstm-v2-training`

### Task A1: Make the repo installable, with its shared parts importable

**Files:**
- Create: `pyproject.toml`
- Move: `evaluate.py` → `poetry/evaluate.py`; leave `evaluate.py` as a 3-line shim calling `poetry.evaluate.main`
- Modify: `poetry/data.py` (gain `validation_data`, moved from `train.py`), `train.py`, `serve/app.py:56-75`
- Test: `tests/test_package.py`, update imports in `tests/test_evaluate.py`

**Interfaces:**
- Produces: package `malayalam-poetry` version `2.0.0`, packages `poetry` and `serve`; `poetry.data.validation_data(val_works, vocab, seq_len, batch_size) -> tf.data.Dataset`; `poetry.evaluate.evaluate(model, vocab, works, history=None, metrics=None) -> dict`; `poetry.evaluate.main(argv=None, load_model=None) -> int` where `load_model: Callable[[Path], keras.Model]` defaults to loading the LSTM; `serve.app.create_app(artifacts_dir, *, prefix="/demos/poetry/api", load_stepper=None, rate_per_min=10, max_concurrent=2, timeout_s=10.0, model=None)`, where `load_stepper: Callable[[Path], Stepper]` defaults to the LSTM loader. A `Stepper` has `start(poet_index) -> state` and `advance(state, token) -> (state, logits)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_installed_package_exposes_shared_parts():
    from poetry.data import validation_data, split_works, Vocab  # noqa: F401
    from poetry.evaluate import evaluate, main  # noqa: F401

def test_create_app_uses_custom_prefix_and_stepper(tiny_run, fake_stepper):
    app = create_app(tiny_run, prefix="/demos/x/api", load_stepper=lambda d: fake_stepper)
    r = TestClient(app).get("/demos/x/api/health")
    assert r.status_code == 200

def test_evaluate_main_accepts_loader(tiny_run, fixture_data, tmp_path):
    calls = []
    def loader(path): calls.append(path); return keras.saving.load_model(path / "model.keras")
    assert main(["--data", str(fixture_data), "--run", str(tiny_run), "--out", str(tmp_path / "e.json")], load_model=loader) == 0
    assert calls == [tiny_run]
```

- [ ] **Step 2: Run them to see them fail**

Run: `pytest tests/test_package.py tests/test_serve.py tests/test_evaluate.py -v`
Expected: FAIL (import errors, unexpected keyword arguments)

- [ ] **Step 3: Implement.** `pyproject.toml` with setuptools, no install-time dependencies pinned (callers use the requirements files). Move the code; keep every CLI working as before.

- [ ] **Step 4: Run the whole suite**

Run: `pip install -e . && pytest -q`
Expected: all tests pass (47 existing plus the new ones)

- [ ] **Step 5: Commit** `git commit -m "Package malayalam-poetry and expose shared parts for other models"`

### Task A2: lstm-v2 training changes

**Files:**
- Modify: `poetry/model.py` (`build_lstm` gains `output_dropout: float`), `train.py`
- Test: `tests/test_model.py`, `tests/test_train.py` (create)

**Interfaces:**
- Produces: `train.py` flags `--dropout` (default 0.2), `--output-dropout` (default 0.2), `--lr` (default 1e-3), `--steps` default 1000, `--batch` default 128, `--seq-len` default 256, `--model-version` default `lstm-v2`. The run folder gets `model.keras` saved **without optimizer state**, plus `metrics.json` with `train_seconds` added.

- [ ] **Step 1: Write the failing tests**

```python
def test_saved_model_has_no_optimizer_state(tmp_path, fixture_data):
    run(["--data", str(fixture_data), "--out", str(tmp_path), "--tiny"])
    m = keras.saving.load_model(tmp_path / "model.keras", compile=False)
    assert not m.optimizer or not m.optimizer.variables

def test_metrics_record_training_time(tmp_path, fixture_data):
    run(["--data", str(fixture_data), "--out", str(tmp_path), "--tiny"])
    assert json.loads((tmp_path / "metrics.json").read_text())["train_seconds"] > 0

def test_output_dropout_layer_present():
    m = build_lstm(20, 5, units=8, layers=1, output_dropout=0.3)
    assert any(isinstance(l, keras.layers.Dropout) for l in m.layers)
```

- [ ] **Step 2: Run them to see them fail** — `pytest tests/test_train.py tests/test_model.py -v`, expected FAIL.

- [ ] **Step 3: Implement.** Add `ReduceLROnPlateau(factor=0.5, patience=2)` beside the existing early stopping. Saving without optimizer: rebuild an uncompiled copy of the architecture, copy weights, save that. `LSTMStepper` must still load the result (the existing stepper test covers it).

- [ ] **Step 4: Run the whole suite** — `pytest -q`, expected all pass.

- [ ] **Step 5: Commit** `git commit -m "lstm-v2: shorter epochs, output dropout, LR schedule, lean model file"`, push, open PR.

### Task A3: Train and evaluate lstm-v2 (on the PC, via Remote Control)

- [ ] **Step 1:** In `~/venvs/poetry-train`, run three configurations into `runs/lstm-v2-{a,b,c}`, logging each to `train.log`:
  - a: `--dropout 0.2 --output-dropout 0.2 --lr 1e-3`
  - b: `--dropout 0.3 --output-dropout 0.3 --lr 1e-3`
  - c: `--dropout 0.3 --output-dropout 0.3 --lr 5e-4`
- [ ] **Step 2:** `python evaluate.py --data data/raw --run runs/lstm-v2-<x>` for each. Expected: an `eval.json` per run.
- [ ] **Step 3:** Pick the lowest `val.bpc`; copy its `eval.json`, `metrics.json`, `samples.txt`, `train.log` to `models/lstm-v2/`, and record all three runs' val bpc in `models/lstm-v2/sweep.json` as `[{"config": "a", "dropout": .., "output_dropout": .., "lr": .., "val_bpc": ..}, ...]`.
- [ ] **Step 4:** Pack `lstm-v2.tar.gz` (model, vocab, copy index, settings) into `C:\Users\sange\OneDrive\Documents\GitHub\poetry-models\`; record its sha256 in `models/lstm-v2/SHA256`.
- [ ] **Step 5:** Commit, push, merge the PR once Sangeet approves, and tag the merge commit `v2.0.0`.

---

## Part B: `malayalam_transformer_poetry`, branch `feature/transformer-model-training`

Layout:

```
pyproject.toml              # package `poetry_transformer`
requirements-train.txt      # malayalam-poetry @ git+...@v2.0.0 (or a local path), tensorflow[and-cuda]==2.21.0, ...
requirements-serve.txt      # same with tensorflow-cpu
requirements-dev.txt
poetry_transformer/model.py     # build_transformer
poetry_transformer/stepper.py   # TransformerStepper (numpy, KV cache)
train.py                        # reuses poetry.data and the same callbacks
evaluate.py                     # wraps poetry.evaluate.main with the transformer loader
compare.py                      # two eval.json + two metrics.json -> comparison.json
serve/app.py                    # poetry's create_app with transformer prefix and stepper
serve/poetry-transformer-demo.service
docs/SETUP.md
tests/
```

### Task B1: The transformer model

**Files:** Create `poetry_transformer/model.py`, `tests/test_model.py`, `pyproject.toml`, requirements files, `pytest.ini` (copy the poetry repo's warning filters).

**Interfaces:**
- Consumes: nothing from earlier tasks except the installed `malayalam-poetry` package.
- Produces: `build_transformer(vocab_size: int, n_poets: int, *, d_model=256, layers=6, heads=8, context=512, dropout=0.1, lr=1e-3) -> keras.Model` with inputs `chars` (B, T int32, T ≤ context) and `poet` (B int32), output next-character logits (B, T, vocab_size). Layer names the stepper reads: `char_embedding`, `poet_embedding`, `position_embedding`, `block_{i}` (each with `ln1`, `attn` q/k/v/o weights, `ln2`, `mlp_in`, `mlp_out`), `final_ln`, `logits`. All custom layers registered under package `poetry_transformer`.

- [ ] **Step 1: Write the failing tests**

```python
def test_output_shape():
    m = build_transformer(30, 5, d_model=32, layers=2, heads=4, context=16)
    out = m.predict([np.zeros((2, 16), "int32"), np.zeros(2, "int32")], verbose=0)
    assert out.shape == (2, 16, 30)

def test_causal_no_peeking():
    m = build_transformer(30, 5, d_model=32, layers=2, heads=4, context=16)
    x = np.random.default_rng(0).integers(1, 30, (1, 16)).astype("int32")
    y = x.copy(); y[0, 10:] = 1
    a = m.predict([x, np.zeros(1, "int32")], verbose=0)
    b = m.predict([y, np.zeros(1, "int32")], verbose=0)
    np.testing.assert_allclose(a[0, :10], b[0, :10], atol=1e-5)

def test_poet_changes_output(): ...  # same chars, poet 0 vs 1 -> logits differ

def test_default_size_in_budget():
    assert 4_500_000 <= build_transformer(106, 5).count_params() <= 6_000_000

def test_save_load_roundtrip(tmp_path): ...  # predictions equal after save/load
```

- [ ] **Step 2:** `pytest tests/test_model.py -v` — expected FAIL (no module).
- [ ] **Step 3:** Implement: pre-layer-norm blocks, causal mask, learned positions, poet embedding (width d_model) added at every position, GELU MLP of width 4·d_model, compiled with AdamW (`lr`, weight decay 0.01, `clipnorm=1.0`) and `SparseCategoricalCrossentropy(from_logits=True)`.
- [ ] **Step 4:** `pytest tests/test_model.py -v` — expected PASS.
- [ ] **Step 5:** Commit `"Add poet-conditioned character transformer"`.

### Task B2: Fast CPU generation with a key/value cache

**Files:** Create `poetry_transformer/stepper.py`, `tests/test_stepper.py`.

**Interfaces:**
- Consumes: `build_transformer` layer names (B1); `poetry.generate.generate(model, vocab, poet, seed, *, length, temperature, top_k, max_lines, guard, rng)` which calls `start`/`advance` on any object that has `advance`.
- Produces: `TransformerStepper(model)` with `start(poet_index) -> State` and `advance(state, token) -> (State, np.ndarray logits)`. `State` is immutable (a tuple of per-layer key/value arrays plus a position count); `advance` never mutates its input. When the context is full, it re-encodes the last `context - 128` tokens and carries on (sliding window).

- [ ] **Step 1: Write the failing tests**

```python
def test_stepper_matches_keras(tiny):  # tiny: built model, context=16
    toks = [3, 5, 7, 2, 9, 4]
    s = TransformerStepper(tiny); st = s.start(1); got = []
    for t in toks: st, lg = s.advance(st, t); got.append(lg)
    want = tiny.predict([np.array([toks], "int32"), np.array([1], "int32")], verbose=0)[0]
    np.testing.assert_allclose(np.stack(got), want, atol=1e-4)

def test_rewind_is_exact(tiny):
    s = TransformerStepper(tiny); st = s.start(0); states = []
    for t in [3, 5, 7, 2]: st, _ = s.advance(st, t); states.append(st)
    _, a = s.advance(states[1], 9)
    _, b = s.advance(s.advance(s.advance(s.start(0), 3)[0], 5)[0], 9)
    np.testing.assert_allclose(a, b, atol=1e-6)

def test_runs_past_context(tiny):
    s = TransformerStepper(tiny); st = s.start(0)
    for i in range(40): st, lg = s.advance(st, 1 + i % 20)   # 40 > context 16
    assert np.isfinite(lg).all()

def test_generate_with_guard_runs(tiny_run):  # reuses poetry.generate.generate
    text = generate(TransformerStepper(model), vocab, "ulloor", seed, length=60, guard=guard, rng=np.random.default_rng(0))
    assert text.startswith(seed)
```

- [ ] **Step 2:** `pytest tests/test_stepper.py -v` — expected FAIL.
- [ ] **Step 3:** Implement in numpy float32. After a sliding-window re-encode, logits match Keras run on the same truncated window (add that as a test assertion in `test_runs_past_context`).
- [ ] **Step 4:** `pytest -q` — expected all pass.
- [ ] **Step 5:** Commit `"Add numpy transformer stepper with KV cache and sliding window"`.

### Task B3: Training and evaluation scripts

**Files:** Create `train.py`, `evaluate.py`, `tests/test_train.py`, `tests/test_evaluate.py`, `tests/fixtures/raw/` (copy the poetry repo's fixture texts).

**Interfaces:**
- Consumes: `poetry.data.{load_works, split_works, Vocab, make_dataset, validation_data}`, `poetry.guard.CopyIndex`, `poetry.evaluate.main(argv, load_model=...)`, the poetry repo's `write_samples` approach (reimplemented here in 10 lines, calling `generate` with `TransformerStepper`).
- Produces: `train.py` flags `--data --out --d-model --layers --heads --context (512) --batch (64) --steps (1000) --epochs (60) --patience (5) --dropout --lr --seed (0) --model-version (transformer-v1) --tiny`. Run folder contents identical to the LSTM's (`model.keras` without optimizer, `vocab.json`, `metrics.json` with `train_seconds`, `copy_index.npy`, settings file, `samples.txt`). `evaluate.py --data --run [--out]` writes the same `eval.json` schema as the LSTM.

- [ ] **Step 1: Write the failing tests**

```python
def test_tiny_training_writes_run(tmp_path, fixture_data):
    run(["--data", str(fixture_data), "--out", str(tmp_path), "--tiny"])
    for f in ["model.keras", "vocab.json", "metrics.json", "copy_index.npy", "samples.txt"]:
        assert (tmp_path / f).exists()

def test_chars_per_step_matches_lstm():
    a = parse_args(["--data", "x", "--out", "y"])
    assert a.batch * a.context == 128 * 256

def test_same_split_as_lstm(fixture_data):
    from poetry.data import load_works, split_works
    assert [w.title for w in split_works(load_works(fixture_data), seed=0)[1]] == VAL_TITLES_FROM_POETRY_FIXTURE

def test_evaluate_schema_matches_lstm(tiny_transformer_run, fixture_data, tmp_path):
    main(["--data", str(fixture_data), "--run", str(tiny_transformer_run), "--out", str(tmp_path / "e.json")])
    e = json.loads((tmp_path / "e.json").read_text())
    assert {"val", "train", "baselines", "next_char", "attribution", "context"} <= e.keys()
```

- [ ] **Step 2:** `pytest tests/test_train.py tests/test_evaluate.py -v` — expected FAIL.
- [ ] **Step 3:** Implement. `--tiny` sets d_model 16, layers 1, heads 2, context 32, batch 4, steps 5, epochs 1. Same callbacks as lstm-v2.
- [ ] **Step 4:** `pytest -q` — expected all pass.
- [ ] **Step 5:** Commit `"Add transformer training and evaluation on the shared split"`.

### Task B4: Comparison file

**Files:** Create `compare.py`, `tests/test_compare.py`.

**Interfaces:**
- Produces: `python compare.py --lstm models/lstm-v2 --transformer models/transformer-v1 --out comparison.json`. Each model folder has `eval.json`, `metrics.json`, `samples.txt`, `sweep.json`, and `speed.json` (`{"chars_per_s": float, "machine": "PC (WSL2, CPU)" | "laptop"}`). `comparison.json` schema:

```json
{"models": {"lstm": {"version": "lstm-v2", "params": 0, "train_seconds": 0, "chars_per_s": 0, "speed_machine": "", "sweep": []},
            "transformer": {"...": "same keys"}},
 "metrics": [{"key": "val_bpc", "label": "Validation bits per character", "lstm": 0, "transformer": 0, "better": "lower", "winner": "lstm|transformer|tie"}],
 "context": {"buckets": ["0–1", "1–4", "4–16", "16–64", "64–256"], "lstm": [], "transformer": []},
 "attribution": {"lstm": {"macro_f1": 0, "confusion": []}, "transformer": {"...": ""}},
 "baselines": {"uniform_bpc": 0, "unigram_bpc": 0, "bigram_bpc": 0},
 "samples": [{"poet": "", "seed": "", "lstm": "", "transformer": ""}]}
```

  Metrics rows, in order: `val_bpc` (lower), `overfit_gap_bpc` = val − train (lower), `val_top1` (higher), `val_top5` (higher), `next_char_macro_f1` (higher), `attribution_macro_f1` (higher), `params` (neutral, no winner), `train_seconds` (lower), `chars_per_s` (higher). A tie is a relative difference under 0.5%.

- [ ] **Step 1: Write the failing tests:** `test_winner_lower_is_better`, `test_winner_higher_is_better`, `test_tie_under_half_percent`, `test_params_has_no_winner`, `test_refuses_mismatched_vocab` (two runs whose vocab chars differ → exit code 2 with a message; the comparison is invalid without the same vocabulary), `test_samples_pair_same_poet_and_seed`.
- [ ] **Step 2:** run, expect FAIL. **Step 3:** implement. **Step 4:** `pytest -q`, expect PASS.
- [ ] **Step 5:** Commit `"Add comparison.json builder"`.

### Task B5: The transformer service

**Files:** Create `serve/app.py`, `serve/poetry-transformer-demo.service`, `tests/test_serve.py`, `docs/SETUP.md`.

**Interfaces:**
- Consumes: `serve.app.create_app` from `malayalam-poetry` (A1) with `prefix="/demos/poetry-transformer/api"` and `load_stepper=lambda d: TransformerStepper(keras.saving.load_model(d / "model.keras", compile=False))`.
- Produces: an ASGI `app` for `uvicorn serve.app:app --host 127.0.0.1 --port 8091`, artifacts folder from `POETRY_ARTIFACTS` as in the LSTM service. `/health` returns `{"ok": true, "model": "transformer-v1"}`.

- [ ] **Step 1: Write the failing tests:** happy path generate with a tiny transformer run; unknown poet → 400 `unknown_poet`; rate limit → 429; health reports `transformer-v1`; and a `test_speed_benchmark_writes_json` for a `scripts/benchmark.py --run <dir> --out speed.json` that times 400-character generations.
- [ ] **Step 2:** run, expect FAIL. **Step 3:** implement; the systemd unit mirrors the LSTM's (same hardening), port 8091. **Step 4:** `pytest -q`, expect PASS.
- [ ] **Step 5:** Commit, push, open PR.

### Task B6: Train, evaluate, compare (on the PC, via Remote Control)

- [ ] **Step 1:** Install into `~/venvs/poetry-train` with `pip install -e ../malayalam_poetry` (tag `v2.0.0` checked out) and `pip install -e .`.
- [ ] **Step 2:** Three runs into `runs/transformer-v1-{a,b,c}`:
  - a: `--d-model 256 --layers 6 --heads 8 --dropout 0.1`
  - b: `--d-model 320 --layers 4 --heads 8 --dropout 0.1`
  - c: `--d-model 256 --layers 6 --heads 8 --dropout 0.2`
- [ ] **Step 3:** Evaluate each, pick the lowest val bpc, copy results to `models/transformer-v1/` with `sweep.json`, as in A3.
- [ ] **Step 4:** Run `scripts/benchmark.py` for both models in `~/venvs/poetry-serve` (CPU); write each `speed.json` with `machine: "PC (WSL2, CPU)"`.
- [ ] **Step 5:** `python compare.py ... --out models/comparison.json`; pack `transformer-v1.tar.gz` with its sha256; commit, push, merge after Sangeet approves; tag `v1.0.0`.
- [ ] **Step 6:** Start the service in WSL tmux `api-transformer` on 127.0.0.1:8091 beside the LSTM one on 8090 (now serving lstm-v2 if it won).

---

## Part C: `sangeetsatheesan`, branch `feature/transformer-comparison-page`

### Task C1: Project entry and comparison stats

**Files:**
- Create: `src/content/projects/transformer-vs-lstm-poetry/index.md` (+ `cover.jpg`), `src/data/poetry-comparison.json` (copied from B6), `src/components/PoetryComparisonStats.astro`
- Modify: `src/content/projects/malayalam-poetry-lstm/index.md` (link to the comparison; lstm-v2 text and v1 note if v2 won), `src/data/poetry-eval.json` (lstm-v2's if it won), `src/pages/projects/[slug].astro:54-55`, `src/content/schemas.ts` (`demo` accepts `poetry-compare`)
- Test: `tests/unit/poetry-comparison.test.ts`, `tests/e2e/projects.spec.ts`

**Interfaces:**
- Consumes: `comparison.json` schema from B4.
- Produces: project frontmatter `demo: poetry-compare`; `[slug].astro` renders `<PoetryCompareDemo />` and `<PoetryComparisonStats />` for it.

- [ ] **Step 1: Write the failing tests:** unit test that the JSON has every metric row and both models; e2e that `/projects/transformer-vs-lstm-poetry/` shows a "How they compare" table where each row names its winner (or "tie"), the parameter row has no winner, both pages link to each other, and the speed figure is labelled with its machine.
- [ ] **Step 2:** `npm test && npx playwright test tests/e2e/projects.spec.ts --trace off` — expected FAIL.
- [ ] **Step 3:** Implement. Table plus the context-accuracy chart with both models (follow the style of `PoetryModelStats.astro`), side-by-side samples, and plain-words page text on the setup (same data, split, scoring; matched size; three runs each).
- [ ] **Step 4:** Re-run, expected PASS.
- [ ] **Step 5:** Commit `"Add Transformer vs LSTM project page with comparison stats"`.

### Task C2: The switch demo

**Files:**
- Create: `src/components/PoetryCompareDemo.astro`, `public/poetry-compare-demo.js`, `tests/e2e/poetry-compare-demo.spec.ts`
- Modify: `astro.config.mjs` (dev proxy `/demos/poetry-transformer/api` → `http://127.0.0.1:8091`)

**Interfaces:**
- Consumes: both APIs' `POST <prefix>/generate` (same body and errors as today's `public/poetry-demo.js`) and `/health`.
- Produces: a demo with the poet picker, seed box, a two-way switch `LSTM | Transformer` (radio group, keyboard-accessible), and one result panel per model; each poem labelled with the `model` field the API returned.

- [ ] **Step 1: Write the failing tests** (mocked routes):
  - `switch keeps poet and seed`
  - `each model's last poem stays when flipping back`
  - `label shows model version from the response`
  - `transformer down shows offline state on that side only`; LSTM side still works
  - `late response lands on the model that sent it` (delay the LSTM mock, switch to transformer mid-flight, assert the LSTM poem appears only in the LSTM panel)
- [ ] **Step 2:** `npx playwright test tests/e2e/poetry-compare-demo.spec.ts --trace off` — expected FAIL.
- [ ] **Step 3:** Implement as a separate script (CSP `default-src 'self'`; no inline JS), sharing nothing at runtime with `poetry-demo.js`.
- [ ] **Step 4:** Re-run, expected PASS; then the whole e2e suite once.
- [ ] **Step 5:** Commit `"Add LSTM/Transformer switch demo"`.

### Task C3: Ops for the transformer service

**Files:**
- Modify: `ops/Caddyfile` (`handle /demos/poetry-transformer/api/*` → `127.0.0.1:8091`, same 4KB body cap, 15 s timeout, `no-store`; add to the `@pages not path` list), `ops/README.md`, `package.json` (`test:ops` gains the new test)
- Create: `ops/demos/poetry-transformer/VERSION`, `ops/demos/poetry-transformer/install.sh`, `tests/ops/poetry-transformer-install.test.sh`

**Interfaces:**
- Consumes: the LSTM installer's structure (`ops/demos/poetry/install.sh`): versioned copies, checksum check, health check, rollback including the service file.
- Produces: `sudo APP_SRC=... LIB_SRC=... MODEL_TARBALL=... bash ops/demos/poetry-transformer/install.sh`, where `LIB_SRC` is a `malayalam_poetry` checkout at `v2.0.0`. `VERSION` keys: `APP_REF`, `LIB_REF=v2.0.0`, `MODEL_RELEASE=transformer-v1`, `MODEL_SHA256`.

- [ ] **Step 1: Write the failing tests:** copy `tests/ops/poetry-install.test.sh` cases for the new installer (bad checksum refused, PENDING refused, failed health check rolls back) plus a Caddy test that the new route proxies to 8091.
- [ ] **Step 2:** `npm run test:ops` — expected FAIL.
- [ ] **Step 3:** Implement, reusing the LSTM installer's functions where it has them; also bump `ops/demos/poetry/VERSION` to lstm-v2 if it won.
- [ ] **Step 4:** `npm run test:ops` — expected PASS.
- [ ] **Step 5:** Commit, push, open PR. Going live waits for the laptop.
