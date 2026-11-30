# Transformer vs LSTM: Malayalam poetry comparison

Status: draft for Sangeet's review · 2026-11-30

## Intent

Train a small character-level transformer on the same five-poet Malayalam corpus as the LSTM, and show the two side by side on a new portfolio page, "Transformer vs LSTM". A visitor picks a poet and a seed, flips a switch between the two models, and reads stats that show how they differ.

The reader is a recruiter or hiring manager. The page should show that Sangeet can run a fair experiment between two architectures: same data, same split, same scoring, both models given the same care, with honest results either way. It is not a "transformers win" demo.

## Goals

- A new repo, `malayalam_transformer_poetry`, with a GPT-style character-level transformer in TensorFlow/Keras, conditioned on the poet, trained on the PC's RTX 4090 (WSL2).
- An improved LSTM, **lstm-v2**, trained in `malayalam_poetry` on a branch of its own, so the LSTM gets the same tuning effort as the transformer (lstm-v1 overfit after its first epoch).
- Both models scored by the same `evaluate.py`, so every number lines up.
- A transformer service with the same API as the LSTM service.
- A new site page with a model switch on the live demo and a comparison of the stats.
- The existing LSTM page keeps its own demo, now on lstm-v2, with a link to the comparison.

## Non-goals

- No new data, poets or pretrained models. Same corpus, same five poets.
- No change to the LSTM service's API.
- No GPU for serving.
- No leaderboard of many architectures. Two models only.

## Anti-goals (a failure even if it works)

- An unfair comparison: different splits, vocabularies or metrics, or one model tuned and the other not.
- Stats that hide a loss. If the LSTM wins on something, the page says so.
- The switch silently falls back to the other model, so a visitor thinks they are reading the transformer when they aren't.
- The transformer copies training text. It goes through the same copy check.
- The page looks broken when the laptop is down (same offline state as the LSTM demo).

## Constraints

- **Stack:** TensorFlow/Keras, matching the LSTM (Sangeet's call, carried over).
- **Shared code (Sangeet's call):** the transformer repo depends on `malayalam_poetry` at a pinned tag and imports its data loading, `split_works(seed=0)`, `Vocab`, text normalisation, copy guard, `generate()` and `evaluate.py`. Nothing shared is copied. `malayalam_poetry` has no packaging yet, so it gains a `pyproject.toml` (installable as `malayalam-poetry`, including `evaluate.py` as a module). Because that repo is private, the dependency is installed from a local checkout or an authenticated git URL; the laptop installer already takes local checkouts.
- **Branches:** named `feature/<three words>` (Sangeet's preference).
- **Training machine:** the PC, WSL2 Ubuntu, venv `~/venvs/poetry-train`. lstm-v1 took about 300 s per 5,300-step epoch.
- **Production host:** the Ubuntu laptop (i5 9th gen, 32 GB RAM), behind Caddy and a Cloudflare tunnel. Not online yet; everything is tested on the PC first, as with the LSTM.
- **Site:** static Astro, CSP `default-src 'self'`, the LSTM demo calls `/demos/poetry/api/*` through Caddy.

## Approaches considered

**Shared code**
1. *Pinned dependency on `malayalam_poetry` (chosen).* Guarantees both models are split and scored by the same code. Cost: the poetry repo needs packaging, and a recruiter can't follow the dependency while that repo is private.
2. *Copy the shared files, with a test that they still match.* Stands alone, but duplicates code. Rejected by Sangeet.

**Site placement**
1. *New "Transformer vs LSTM" project page (chosen by Sangeet).* Two portfolio entries; the comparison has its own story.
2. *Upgrade the existing LSTM page.* Less to maintain, but the transformer gets less weight.

**Serving (my call)**
1. *Two services side by side (chosen).* The LSTM service stays as is; the transformer repo runs its own copy of the same API on its own port. The site switch picks the endpoint. Each repo stays self-contained.
2. *One service that loads both models.* One process, but reworks the LSTM service and couples the repos at runtime.

## Design

### lstm-v2 (in `malayalam_poetry`, branch `feature/lstm-v2-training`)

- Shorter epochs, so early stopping can act before overfitting (my call: about 1,000 steps per epoch instead of 5,300), more dropout (my call: 0.2–0.3 on the LSTM inputs and before the output layer; no recurrent dropout, which would turn off the fast cuDNN path), and a learning-rate schedule that drops on a plateau.
- Save the model without optimizer state (about 25 MB instead of 83 MB).
- Same `evaluate.py` run, new `eval.json`, tagged release `serve-v2` (or similar). lstm-v2 is the best of the same three-run sweep the transformer gets, so the comparison is against lstm-v2 whatever its score (my call). The LSTM page and service move to lstm-v2 if it beats v1 on validation bits per character; otherwise they keep v1. Either way, v1 stays on the LSTM page only as a short note with its numbers (how it overfit, and what v2 changed), with no separate chart.
- The `pyproject.toml` packaging change also lands here, so the transformer repo can pin the tag.

### The transformer (new repo)

- Decoder-only, pre-layer-norm, causal self-attention, learned position embeddings, character embeddings plus a poet embedding added at every position (the same conditioning idea as the LSTM).
- Same inputs and outputs as the LSTM Keras model: `chars` (B, T) and `poet` (B) in, next-character logits out. That is what lets `evaluate.py` score it unchanged.
- **Size matched to the LSTM** (my call): about 5–6M parameters, so the comparison is about architecture, not size. The page reports parameter counts for both.
- **Same training budget and care** as lstm-v2 (my call): each model gets the same small sweep (three configurations, one seed each), the same number of characters per optimizer step (batch size × context length matched), the same steps per epoch, the same early-stopping patience and seed. The best run of each by validation bits per character goes on the page. Scoring for both uses `evaluate.py`'s own window length. The page reports training time for both.
- Context: it must handle a seed plus up to 800 generated characters (the API maximum). The builder picks between a training context that covers that, or a sliding window once the context is full; either is fine, and the page should say which.
- **Fast generation on CPU:** a numpy "stepper" with a key/value cache, following the LSTM's `start`/`advance` interface, so `generate()` (validation, sampling, copy-guard rewind, line trimming) is reused as is. States must be immutable snapshots, because the copy guard rewinds.

### Comparison results

`evaluate.py` produces the same `eval.json` for both models. A small script in the transformer repo combines the two into one `comparison.json` for the site, with:

- validation bits per character, top-1 and top-5 accuracy, and the gap between training and validation (overfitting)
- next-character F1 and poet attribution accuracy
- accuracy by amount of context (where attention and recurrence should differ)
- parameters, training time, and generation speed in characters per second on the laptop's CPU (measured on the PC until the laptop is up, and labelled as such)
- baselines (uniform, unigram, bigram) for scale
- three or four fixed-seed samples from each model, same poet and seed

### Serving

- The transformer repo has its own FastAPI app with the same endpoints and error codes as the LSTM service (`/poets`, `/health`, `/generate`), reusing its rate limit, timeout and validation. `/health` reports the model version so the site can show which model answered.
- Runs on 127.0.0.1:8091 (LSTM stays on 8090). Caddy routes `/demos/poetry-transformer/api/*` to it, with the same body size and time limits.
- An `install.sh` in the site's `ops/demos/` like the LSTM's: pinned version and checksum, local tarball and checkout, automatic rollback on a failed health check.

### Site (in `sangeetsatheesan`)

- New project entry, slug `transformer-vs-lstm-poetry` (my call), linked both ways with the LSTM page.
- Demo: the same poet picker and seed box as the LSTM demo, plus a two-way switch "LSTM | Transformer". Switching keeps the poet and seed, and the last poem from each model stays visible so a visitor can flip back and forth. Each poem is labelled with the model version the API returned. If one service is down, that side shows the offline state; it never answers with the other model.
- Stats: a comparison section built from `comparison.json`, in the style of the LSTM page's "How it performs" section, with both models in each chart or table and the winner stated plainly per metric.
- The page text explains the setup in plain words: same data, same split, same scoring, matched size.

## Order of work

1. `malayalam_poetry`: packaging and lstm-v2 changes, with tests (branch `feature/lstm-v2-training`).
2. Train lstm-v2 on the PC; evaluate; tag.
3. Transformer repo: model, stepper, training script, service, comparison script, with tests, on CPU with a tiny model.
4. Train the transformer on the PC; evaluate; build `comparison.json`.
5. Run both services on the PC.
6. Site: new page, switch demo and comparison stats, tested against both local services and with mocks; LSTM page moved to lstm-v2 if it won.
7. Ops: Caddy route and transformer installer.
8. Going live, once the laptop serves the site.

## Testing

- Transformer: a tiny model trains for a few steps, saves, loads, and the numpy stepper's logits match the Keras model's on the same input; generation is deterministic with a fixed seed; the copy guard still catches a planted line.
- `evaluate.py` scores a tiny transformer without changes.
- Service: the same validation, rate-limit and timeout tests as the LSTM service.
- Site: Playwright checks that the switch keeps poet and seed, shows each model's own label, and shows the offline state per side when one API fails.

## Left to the builder

Exact layer count, width, heads and context length (within the size and budget rules above), the lstm-v2 dropout and schedule values, chart types for the comparison, the sample seeds, and the page's wording.
