"""
SignBridge-AI - CSLR models (TensorFlow / Keras 3).

Shared pipeline:  features (B,T,D) -> LayerNorm -> Dense -> temporal conv block (T/4)
                  -> sequence model -> Dense(num_classes) -> CTC

Sequence models:
  'bilstm'      : 2-layer bidirectional LSTM  (baseline; common CSLR design, cf. TLP/CorrNet+)
  'transformer' : N-layer Transformer encoder with sinusoidal positions (Exp. 5)
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def out_lengths(lengths, n_pools=2):
    for _ in range(n_pools):
        lengths = (lengths + 1) // 2      # MaxPool1D(2, padding='same') -> ceil(T/2)
    return lengths


class TemporalConv(layers.Layer):
    """Two [Conv1D(k=5) -> BN -> ReLU -> MaxPool(2)] blocks: local motion + T/4 downsampling."""

    def __init__(self, units, dropout, **kw):
        super().__init__(**kw)
        self.blocks = []
        for _ in range(2):
            self.blocks += [layers.Conv1D(units, 5, padding="same"), layers.BatchNormalization(),
                            layers.ReLU(), layers.MaxPool1D(2, padding="same"), layers.Dropout(dropout)]

    def call(self, x, training=False):
        for b in self.blocks:
            x = b(x, training=training) if isinstance(b, (layers.BatchNormalization, layers.Dropout)) else b(x)
        return x


def sinusoidal(length, dim):
    pos = np.arange(length)[:, None]
    i = np.arange(dim)[None, :]
    ang = pos / np.power(10000, (2 * (i // 2)) / dim)
    pe = np.where(i % 2 == 0, np.sin(ang), np.cos(ang))
    return tf.constant(pe, tf.float32)


class CSLRModel(keras.Model):
    def __init__(self, num_classes, hidden=256, seq_model="bilstm", layers_n=2, heads=4,
                 dropout=0.3, input_dropout=0.1, velocity=False, center=False, **kw):
        super().__init__(**kw)
        self.center = center              # subtract each video's mean feature (removes static appearance)
        self.velocity = velocity          # append frame-to-frame differences of the input
        self.seq_model = seq_model
        self.hidden = hidden
        self.in_norm = layers.LayerNormalization()
        self.in_drop = layers.Dropout(input_dropout)
        self.proj = layers.Dense(hidden, activation="relu")
        self.tconv = TemporalConv(hidden, dropout)
        if seq_model == "bilstm":
            self.seq = [layers.Bidirectional(layers.LSTM(hidden, return_sequences=True)) for _ in range(layers_n)]
            self.seq_drop = [layers.Dropout(dropout) for _ in range(layers_n)]
        elif seq_model == "transformer":
            self.pe = sinusoidal(4096, hidden)
            self.att = [layers.MultiHeadAttention(heads, hidden // heads, dropout=dropout) for _ in range(layers_n)]
            self.ffn = [keras.Sequential([layers.Dense(hidden * 4, activation="gelu"), layers.Dropout(dropout),
                                          layers.Dense(hidden)]) for _ in range(layers_n)]
            self.n1 = [layers.LayerNormalization() for _ in range(layers_n)]
            self.n2 = [layers.LayerNormalization() for _ in range(layers_n)]
            self.drop = [layers.Dropout(dropout) for _ in range(layers_n)]
        else:
            raise ValueError(seq_model)
        self.classifier = layers.Dense(num_classes)   # logits; class 0 = blank

    def call(self, x, lengths, training=False):
        if self.center:
            m = tf.sequence_mask(lengths, maxlen=tf.shape(x)[1], dtype=x.dtype)[..., None]
            mean = tf.reduce_sum(x * m, axis=1, keepdims=True) / tf.maximum(tf.reduce_sum(m, axis=1, keepdims=True), 1.0)
            x = (x - mean) * m
        if self.velocity:
            d = x[:, 1:] - x[:, :-1]
            d = tf.concat([tf.zeros_like(x[:, :1]), d], axis=1)
            valid = tf.sequence_mask(lengths, maxlen=tf.shape(x)[1], dtype=x.dtype)[..., None]
            x = tf.concat([x, d * valid], axis=-1)
        h = self.in_drop(self.in_norm(x), training=training)
        h = self.proj(h)
        h = self.tconv(h, training=training)
        t_len = out_lengths(lengths)
        mask = tf.sequence_mask(t_len, maxlen=tf.shape(h)[1])
        if self.seq_model == "bilstm":
            for lstm, dr in zip(self.seq, self.seq_drop):
                h = dr(lstm(h, mask=mask, training=training), training=training)
        else:
            h = h + self.pe[: tf.shape(h)[1]][None]
            t = tf.shape(h)[1]
            att_mask = tf.tile(mask[:, None, :], [1, t, 1])   # (B,T,T): every query ignores padded keys
            for att, ffn, n1, n2, dr in zip(self.att, self.ffn, self.n1, self.n2, self.drop):
                a = att(n1(h), n1(h), attention_mask=att_mask, training=training)
                h = h + dr(a, training=training)
                h = h + dr(ffn(n2(h), training=training), training=training)
        return self.classifier(h), t_len


def ctc_loss(logits, t_len, labels, label_len):
    """Mean CTC loss per sentence; infeasible samples (inf) are zeroed and counted."""
    loss = tf.nn.ctc_loss(labels=labels, logits=logits, label_length=label_len, logit_length=t_len,
                          logits_time_major=False, blank_index=0)
    finite = tf.math.is_finite(loss)
    loss = tf.where(finite, loss, tf.zeros_like(loss))
    return tf.reduce_mean(loss), tf.reduce_sum(tf.cast(~finite, tf.int32))


def greedy_decode(logits, t_len):
    """Best path: argmax per step, merge repeats, drop blanks (0). Returns list of id lists."""
    best = np.argmax(logits, axis=-1)
    out = []
    for seq, n in zip(best, t_len):
        prev, ids = -1, []
        for k in seq[: int(n)]:
            if k != prev and k != 0:
                ids.append(int(k))
            prev = k
        out.append(ids)
    return out
