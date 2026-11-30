"""Single-character inference for a trained `build_transformer` model, in plain numpy.

Keeps a key/value cache per layer, so each new character costs one row of attention
instead of re-running the whole window. States are immutable snapshots (their arrays are
read-only and never written), so `poetry.generate.generate` can keep earlier states and
rewind to them. Dropout is inactive at inference.

Sliding window: when a state already holds `context` tokens, the next `advance` keeps
the last `window_keep(context)` tokens, re-encodes them from scratch at positions
0..keep-1 together with the new token, and carries on from there.
"""

from typing import NamedTuple

import keras
import numpy as np

from poetry_transformer.model import LN_EPSILON

WINDOW_SLIDE = 128
_GELU_C = np.float32(np.sqrt(2.0 / np.pi))


def window_keep(context: int) -> int:
    """Tokens kept when the window slides: `context - 128`.

    Tiny test models (context <= 128) would keep nothing, so they keep `context // 2`.
    """
    return context - WINDOW_SLIDE if context > WINDOW_SLIDE else context // 2


class State(NamedTuple):
    """Per-layer (keys, values), each (length, d_model) and read-only; the window's tokens."""

    kv: tuple
    tokens: tuple
    poet: int

    @property
    def length(self) -> int:
        return len(self.tokens)


def _np(var) -> np.ndarray:
    return np.asarray(keras.ops.convert_to_numpy(var), dtype=np.float32)


def _layer_norm(x, gamma, beta):
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    var = (centered * centered).mean(axis=-1, keepdims=True)
    return centered / np.sqrt(var + np.float32(LN_EPSILON)) * gamma + beta


def _gelu(x):
    return np.float32(0.5) * x * (np.float32(1.0) + np.tanh(_GELU_C * (x + np.float32(0.044715) * x * x * x)))


def _frozen(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


class TransformerStepper:
    def __init__(self, model):
        self.char_emb = _np(model.get_layer("char_embedding").embeddings)
        self.poet_emb = _np(model.get_layer("poet_embedding").embeddings)
        self.pos_emb = _np(model.get_layer("position_embedding").embeddings)
        self.context, self.d_model = self.pos_emb.shape
        self.blocks = []
        i = 0
        while any(layer.name == f"block_{i}" for layer in model.layers):
            b = model.get_layer(f"block_{i}")
            a = b.attn
            self.heads = a.heads
            self.blocks.append({
                "ln1": (_np(b.ln1.gamma), _np(b.ln1.beta)),
                # q, k and v fused into one (D, 3D) matmul.
                "qkv": (np.concatenate([_np(a.q_kernel), _np(a.k_kernel), _np(a.v_kernel)], axis=1),
                        np.concatenate([_np(a.q_bias), _np(a.k_bias), _np(a.v_bias)])),
                "o": (_np(a.o_kernel), _np(a.o_bias)),
                "ln2": (_np(b.ln2.gamma), _np(b.ln2.beta)),
                "mlp_in": (_np(b.mlp_in.kernel), _np(b.mlp_in.bias)),
                "mlp_out": (_np(b.mlp_out.kernel), _np(b.mlp_out.bias)),
            })
            i += 1
        fl = model.get_layer("final_ln")
        self.final_ln = (_np(fl.gamma), _np(fl.beta))
        out = model.get_layer("logits")
        self.out_w, self.out_b = _np(out.kernel), _np(out.bias)
        self.head_dim = self.d_model // self.heads
        self.scale = np.float32(1.0 / np.sqrt(self.head_dim))
        empty = _frozen(np.zeros((0, self.d_model), np.float32))
        self._empty_kv = tuple((empty, empty) for _ in self.blocks)

    def start(self, poet_index: int) -> State:
        return State(self._empty_kv, (), int(poet_index))

    def advance(self, state: State, token: int):
        if state.length >= self.context:
            kept = state.tokens[-window_keep(self.context):] + (int(token),)
            kv, logits = self._encode(self._empty_kv, kept, state.poet)
            return State(kv, kept, state.poet), logits
        kv, logits = self._encode(state.kv, (int(token),), state.poet)
        return State(kv, state.tokens + (int(token),), state.poet), logits

    def _encode(self, cache, tokens, poet):
        """Run `tokens` after the cached ones; new cache and logits for the last token."""
        start, steps = cache[0][0].shape[0], len(tokens)
        H, dh, D = self.heads, self.head_dim, self.d_model
        x = self.char_emb[list(tokens)] + self.pos_emb[start:start + steps]
        x = x + self.poet_emb[poet]
        total = start + steps
        mask = None
        if steps > 1:  # causal mask; a single new token may see every cached key
            mask = np.arange(total)[None, :] > (start + np.arange(steps))[:, None]
        new_cache = []
        for blk, (keys, values) in zip(self.blocks, cache):
            h = _layer_norm(x, *blk["ln1"])
            qkv = h @ blk["qkv"][0] + blk["qkv"][1]
            q, k, v = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
            keys = _frozen(np.concatenate([keys, k]))
            values = _frozen(np.concatenate([values, v]))
            new_cache.append((keys, values))
            qh = q.reshape(steps, H, dh).transpose(1, 0, 2)            # (H, T, dh)
            kh = keys.reshape(total, H, dh).transpose(1, 2, 0)         # (H, dh, S)
            vh = values.reshape(total, H, dh).transpose(1, 0, 2)       # (H, S, dh)
            scores = (qh @ kh) * self.scale                            # (H, T, S)
            if mask is not None:
                scores = np.where(mask[None], np.float32(-1e9), scores)
            scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
            weights = scores / scores.sum(axis=-1, keepdims=True)
            att = (weights @ vh).transpose(1, 0, 2).reshape(steps, D)
            x = x + (att @ blk["o"][0] + blk["o"][1])
            h = _gelu(_layer_norm(x, *blk["ln2"]) @ blk["mlp_in"][0] + blk["mlp_in"][1])
            x = x + (h @ blk["mlp_out"][0] + blk["mlp_out"][1])
        last = _layer_norm(x[-1], *self.final_ln)
        return tuple(new_cache), last @ self.out_w + self.out_b
