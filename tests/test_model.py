import keras
import numpy as np
import pytest

from poetry_transformer.model import build_transformer


def _tiny(**kw):
    return build_transformer(30, 5, d_model=32, layers=2, heads=4, context=16, **kw)


def _chars(steps: int = 16, batch: int = 1):
    return np.random.default_rng(0).integers(1, 30, (batch, steps)).astype("int32")


def test_output_shape():
    m = _tiny()
    out = m.predict([np.zeros((2, 16), "int32"), np.zeros(2, "int32")], verbose=0)
    assert out.shape == (2, 16, 30)


def test_shorter_than_context():
    m = _tiny()
    out = m.predict([_chars(5, batch=2), np.zeros(2, "int32")], verbose=0)
    assert out.shape == (2, 5, 30)


def test_causal_no_peeking():
    m = _tiny()
    x = _chars()
    y = x.copy()
    y[0, 10:] = 1
    a = m.predict([x, np.zeros(1, "int32")], verbose=0)
    b = m.predict([y, np.zeros(1, "int32")], verbose=0)
    np.testing.assert_allclose(a[0, :10], b[0, :10], atol=1e-5)
    assert not np.allclose(a[0, 10:], b[0, 10:])


def test_poet_changes_output():
    m = _tiny()
    x = _chars()
    a = m.predict([x, np.zeros(1, "int32")], verbose=0)
    b = m.predict([x, np.ones(1, "int32")], verbose=0)
    assert not np.allclose(a, b)


def test_default_size_in_budget():
    assert 4_500_000 <= build_transformer(106, 5).count_params() <= 6_000_000


def test_stepper_layer_names_and_weights():
    m = _tiny()
    for name in ("char_embedding", "poet_embedding", "position_embedding", "final_ln", "logits"):
        m.get_layer(name)
    assert m.get_layer("position_embedding").embeddings.shape == (16, 32)
    for i in range(2):
        block = m.get_layer(f"block_{i}")
        assert [block.ln1.name, block.attn.name, block.ln2.name] == ["ln1", "attn", "ln2"]
        assert [block.mlp_in.name, block.mlp_out.name] == ["mlp_in", "mlp_out"]
        attn = block.attn
        for p in "qkvo":
            assert getattr(attn, f"{p}_kernel").shape == (32, 32)
            assert getattr(attn, f"{p}_bias").shape == (32,)
        assert attn.heads == 4
        assert block.mlp_in.kernel.shape == (32, 128)
        assert block.mlp_out.kernel.shape == (128, 32)


def test_compiled_with_adamw():
    m = _tiny(lr=3e-4)
    assert isinstance(m.optimizer, keras.optimizers.AdamW)
    assert np.isclose(float(m.optimizer.learning_rate), 3e-4)
    assert m.optimizer.weight_decay == 0.01 and m.optimizer.clipnorm == 1.0
    x = _chars(batch=2)
    loss = m.train_on_batch([x, np.zeros(2, "int32")], x)
    assert np.isfinite(loss)


def test_save_load_roundtrip(tmp_path):
    m = _tiny()
    x = _chars(batch=2)
    poet = np.array([0, 3], "int32")
    m.train_on_batch([x, poet], x)
    path = tmp_path / "model.keras"
    m.save(path)
    loaded = keras.saving.load_model(path)
    np.testing.assert_allclose(
        m.predict([x, poet], verbose=0), loaded.predict([x, poet], verbose=0), atol=1e-5
    )


def test_weight_decay_skips_norms_biases_and_embeddings():
    m = _tiny()
    opt = m.optimizer
    block = m.get_layer("block_0")
    assert not opt._use_weight_decay(block.ln1.gamma)
    assert not opt._use_weight_decay(block.attn.q_bias)
    assert not opt._use_weight_decay(m.get_layer("char_embedding").embeddings)
    assert opt._use_weight_decay(block.attn.q_kernel)


def test_input_longer_than_context_is_a_clear_error():
    m = _tiny()
    with pytest.raises(ValueError, match=r"17.*context.*16|context.*16.*17"):
        m.predict([_chars(17), np.zeros(1, "int32")], verbose=0)
