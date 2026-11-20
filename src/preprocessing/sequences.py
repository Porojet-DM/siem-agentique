"""
Sequence construction for Agent 2 (RNN).

The UNSW-NB15 train/test CSV files contain one network flow per row.
An RNN needs sequences, so we use a sliding window: the sample for row i
is made of the window_size rows ending at row i (rows i-T+1 ... i), and its
label is the label of row i ("is the current event an attack, given what
happened just before it?").

The first window_size-1 rows are padded with zeros (= the mean row, since the
data is standardized), so every row gets exactly one window and the output
stays aligned row-by-row with agent1_results.csv.

Windows are built lazily, batch by batch, so memory stays small.
"""

import numpy as np
import keras
from numpy.lib.stride_tricks import sliding_window_view


def check_order(y, name="data"):
    """
    Diagnostic: does the row order of the file carry information?

    If labels come in runs (consecutive rows often share a label), the order
    is meaningful and sliding windows make sense. If the file was shuffled,
    the measured value is close to the random baseline and the RNN will have
    little temporal signal to learn from.
    """
    y = np.asarray(y)
    same = float(np.mean(y[1:] == y[:-1]))
    p = float(y.mean())
    baseline = p ** 2 + (1 - p) ** 2
    print(f"[{name}] consecutive rows with the same label: {same:.3f} "
          f"(random order would give ~{baseline:.3f})")
    return same, baseline


def pad_front(X, window_size):
    """Add window_size-1 zero rows at the top so every row gets a window."""
    pad = np.zeros((window_size - 1, X.shape[1]), dtype=X.dtype)
    return np.concatenate([pad, X], axis=0)


class WindowGenerator(keras.utils.Sequence):
    """Feeds (batch, window_size, n_features) arrays to Keras."""

    def __init__(self, X, y=None, window_size=10, batch_size=256,
                 shuffle=False, seed=42):
        super().__init__()
        self.window_size = window_size
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

        X = np.asarray(X, dtype=np.float32)
        self.n = len(X)
        padded = pad_front(X, window_size)
        # view of shape (n, n_features, window_size): no data is copied here
        self.windows = sliding_window_view(padded, window_size, axis=0)

        self.y = None if y is None else np.asarray(y, dtype=np.float32)
        self.indices = np.arange(self.n)
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(self.n / self.batch_size))

    def __getitem__(self, i):
        idx = self.indices[i * self.batch_size:(i + 1) * self.batch_size]
        batch = np.ascontiguousarray(np.moveaxis(self.windows[idx], 1, 2))
        if self.y is None:
            return batch
        return batch, self.y[idx]

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.indices)
