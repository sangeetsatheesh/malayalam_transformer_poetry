"""Poet-conditioned character-level transformer (GPT-style, pre-layer-norm).

The numpy stepper reads the weights by layer name, so the names here are a contract:
`char_embedding`, `poet_embedding`, `position_embedding`, `block_{i}` (with `ln1`,
`attn`, `ln2`, `mlp_in`, `mlp_out`), `final_ln` and `logits`.
"""

import keras
from keras import layers as L
from keras import ops

LN_EPSILON = 1e-5


def gelu(x):
    """GELU, tanh approximation (simple to reproduce exactly in numpy)."""
    return keras.activations.gelu(x, approximate=True)


@keras.saving.register_keras_serializable(package="poetry_transformer")
class PositionEmbedding(L.Layer):
    """Add a learned embedding for each position 0..T-1 to a (B, T, D) input; T <= context."""

    def __init__(self, context: int, d_model: int, **kwargs):
        super().__init__(**kwargs)
        self.context = context
        self.d_model = d_model

    def build(self, input_shape):
        self.embeddings = self.add_weight(
            shape=(self.context, self.d_model),
            initializer=keras.initializers.RandomNormal(stddev=0.02),
            name="embeddings",
        )

    def call(self, x):
        if x.shape[1] is not None and x.shape[1] > self.context:
            raise ValueError(
                f"Input length T={x.shape[1]} exceeds the model context of {self.context}"
            )
        steps = ops.shape(x)[1]
        return x + self.embeddings[None, :steps, :]

    def get_config(self):
        return {**super().get_config(), "context": self.context, "d_model": self.d_model}


@keras.saving.register_keras_serializable(package="poetry_transformer")
class AddPerSequence(L.Layer):
    """Add a (B, D) vector to every position of a (B, T, D) sequence."""

    def call(self, inputs):
        seq, vec = inputs
        return seq + vec[:, None, :]

    def compute_output_shape(self, input_shapes):
        return input_shapes[0]


@keras.saving.register_keras_serializable(package="poetry_transformer")
class CausalSelfAttention(L.Layer):
    """Multi-head causal self-attention with explicit q/k/v/o kernels (D, D) and biases (D,).

    Heads are contiguous slices of the D axis: head h uses columns h*dh:(h+1)*dh.
    """

    def __init__(self, d_model: int, heads: int, dropout: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        if d_model % heads:
            raise ValueError(f"d_model ({d_model}) must be divisible by heads ({heads})")
        self.d_model = d_model
        self.heads = heads
        self.dropout = dropout
        self.attn_dropout = L.Dropout(dropout)

    def build(self, input_shape):
        init = keras.initializers.RandomNormal(stddev=0.02)
        for p in "qkvo":
            setattr(self, f"{p}_kernel", self.add_weight(
                shape=(self.d_model, self.d_model), initializer=init, name=f"{p}_kernel"))
            setattr(self, f"{p}_bias", self.add_weight(
                shape=(self.d_model,), initializer="zeros", name=f"{p}_bias"))

    def _split(self, x, batch, steps):
        x = ops.reshape(x, (batch, steps, self.heads, self.d_model // self.heads))
        return ops.transpose(x, (0, 2, 1, 3))  # (B, H, T, dh)

    def call(self, x, training=None):
        batch, steps = ops.shape(x)[0], ops.shape(x)[1]
        q = self._split(ops.matmul(x, self.q_kernel) + self.q_bias, batch, steps)
        k = self._split(ops.matmul(x, self.k_kernel) + self.k_bias, batch, steps)
        v = self._split(ops.matmul(x, self.v_kernel) + self.v_bias, batch, steps)
        scale = 1.0 / float(self.d_model // self.heads) ** 0.5
        scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) * scale  # (B, H, T, T)
        causal = ops.tril(ops.ones((steps, steps), dtype="bool"))
        scores = ops.where(causal[None, None], scores, ops.cast(-1e9, scores.dtype))
        weights = self.attn_dropout(ops.softmax(scores, axis=-1), training=training)
        out = ops.transpose(ops.matmul(weights, v), (0, 2, 1, 3))
        out = ops.reshape(out, (batch, steps, self.d_model))
        return ops.matmul(out, self.o_kernel) + self.o_bias

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        return {**super().get_config(), "d_model": self.d_model, "heads": self.heads,
                "dropout": self.dropout}


@keras.saving.register_keras_serializable(package="poetry_transformer")
class TransformerBlock(L.Layer):
    """Pre-layer-norm block: x + attn(ln1(x)), then x + mlp_out(gelu(mlp_in(ln2(x))))."""

    def __init__(self, d_model: int, heads: int, dropout: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.heads = heads
        self.dropout = dropout
        self.ln1 = L.LayerNormalization(epsilon=LN_EPSILON, name="ln1")
        self.attn = CausalSelfAttention(d_model, heads, dropout, name="attn")
        self.ln2 = L.LayerNormalization(epsilon=LN_EPSILON, name="ln2")
        self.mlp_in = L.Dense(4 * d_model, name="mlp_in")
        self.mlp_out = L.Dense(d_model, name="mlp_out")
        self.attn_out_dropout = L.Dropout(dropout)
        self.mlp_out_dropout = L.Dropout(dropout)

    def build(self, input_shape):
        self.ln1.build(input_shape)
        self.attn.build(input_shape)
        self.ln2.build(input_shape)
        self.mlp_in.build(input_shape)
        self.mlp_out.build((*input_shape[:-1], 4 * self.d_model))

    def call(self, x, training=None):
        h = self.attn(self.ln1(x), training=training)
        x = x + self.attn_out_dropout(h, training=training)
        h = self.mlp_out(gelu(self.mlp_in(self.ln2(x))))
        return x + self.mlp_out_dropout(h, training=training)

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        return {**super().get_config(), "d_model": self.d_model, "heads": self.heads,
                "dropout": self.dropout}


def build_transformer(
    vocab_size: int,
    n_poets: int,
    *,
    d_model: int = 256,
    layers: int = 6,
    heads: int = 8,
    context: int = 512,
    dropout: float = 0.1,
    lr: float = 1e-3,
) -> keras.Model:
    """Logits over the next character; the poet embedding is added at every position."""
    chars = keras.Input(shape=(None,), dtype="int32", name="chars")
    poet = keras.Input(shape=(), dtype="int32", name="poet")
    init = keras.initializers.RandomNormal(stddev=0.02)
    x = L.Embedding(vocab_size, d_model, embeddings_initializer=init, name="char_embedding")(chars)
    poet_emb = L.Embedding(n_poets, d_model, embeddings_initializer=init, name="poet_embedding")(poet)
    x = PositionEmbedding(context, d_model, name="position_embedding")(x)
    x = AddPerSequence(name="add_poet")([x, poet_emb])
    x = L.Dropout(dropout, name="embedding_dropout")(x)
    for i in range(layers):
        x = TransformerBlock(d_model, heads, dropout, name=f"block_{i}")(x)
    x = L.LayerNormalization(epsilon=LN_EPSILON, name="final_ln")(x)
    logits = L.Dense(vocab_size, name="logits")(x)
    model = keras.Model([chars, poet], logits, name="poet_transformer")
    optimizer = keras.optimizers.AdamW(lr, weight_decay=0.01, clipnorm=1.0)
    # Decay only kernels: not LayerNorm gamma/beta, biases or embeddings.
    optimizer.exclude_from_weight_decay(var_names=["gamma", "beta", "bias", "embeddings"])
    model.compile(
        optimizer=optimizer,
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    return model
