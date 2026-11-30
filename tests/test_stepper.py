from pathlib import Path

import numpy as np
import pytest

from poetry.data import Vocab, load_works
from poetry.generate import generate
from poetry.guard import CopyIndex
from poetry_transformer.model import build_transformer
from poetry_transformer.stepper import TransformerStepper, window_keep

FIXTURES = Path(__file__).parent / "fixtures" / "raw"
CONTEXT = 16


def _keras_logits(model, toks, poet):
    return model.predict([np.array([toks], "int32"), np.array([poet], "int32")], verbose=0)[0]


@pytest.fixture(scope="module")
def tiny():
    return build_transformer(30, 5, d_model=32, layers=2, heads=4, context=CONTEXT, dropout=0.0)


@pytest.fixture(scope="module")
def tiny_run():
    """An (untrained) tiny model over the fixture corpus, its vocab, a seed and a copy guard."""
    works = load_works(FIXTURES)
    vocab = Vocab.build(w.text for w in works)
    model = build_transformer(vocab.size, len(vocab.poets), d_model=32, layers=2, heads=4,
                              context=CONTEXT, dropout=0.0)
    guard = CopyIndex.build([w.text for w in works], k=40)
    return model, vocab, "അമ്മേ", guard


def test_stepper_matches_keras(tiny):
    toks = [3, 5, 7, 2, 9, 4]
    s = TransformerStepper(tiny)
    st = s.start(1)
    got = []
    for t in toks:
        st, lg = s.advance(st, t)
        got.append(lg)
    want = _keras_logits(tiny, toks, 1)
    np.testing.assert_allclose(np.stack(got), want, atol=1e-4)


def test_stepper_matches_keras_full_context(tiny):
    toks = list(np.random.default_rng(1).integers(1, 30, CONTEXT))
    s = TransformerStepper(tiny)
    st = s.start(3)
    got = []
    for t in toks:
        st, lg = s.advance(st, int(t))
        got.append(lg)
    np.testing.assert_allclose(np.stack(got), _keras_logits(tiny, toks, 3), atol=1e-4)


def test_rewind_is_exact(tiny):
    s = TransformerStepper(tiny)
    st = s.start(0)
    states = []
    for t in [3, 5, 7, 2]:
        st, _ = s.advance(st, t)
        states.append(st)
    _, a = s.advance(states[1], 9)
    _, b = s.advance(s.advance(s.advance(s.start(0), 3)[0], 5)[0], 9)
    np.testing.assert_allclose(a, b, atol=1e-6)
    # Branching from an old state does not disturb the states after it.
    _, c = s.advance(states[3], 9)
    _, d = s.advance(s.advance(states[2], 2)[0], 9)
    np.testing.assert_allclose(c, d, atol=1e-6)


def test_window_keep():
    assert window_keep(512) == 384
    assert window_keep(129) == 1
    assert window_keep(128) == 64  # tiny models: keep half
    assert window_keep(16) == 8


def test_runs_past_context(tiny):
    """Past the context, logits match Keras on the same truncated window."""
    s = TransformerStepper(tiny)
    st = s.start(0)
    keep = window_keep(CONTEXT)
    window = []
    for i in range(40):  # 40 > context 16: two re-encodes
        t = 1 + i % 20
        st, lg = s.advance(st, t)
        if len(window) == CONTEXT:
            window = window[-keep:]
        window.append(t)
        assert np.isfinite(lg).all()
        np.testing.assert_allclose(lg, _keras_logits(tiny, window, 0)[-1], atol=1e-4)
    assert st.length == len(window)


def test_generate_with_guard_runs(tiny_run):
    model, vocab, seed, guard = tiny_run
    text = generate(TransformerStepper(model), vocab, "ulloor", seed, length=60, guard=guard,
                    rng=np.random.default_rng(0))
    assert text.startswith(seed)
