"""
Agent 2 - Behavioral Analysis Agent: recurrent model.

cell = "simple" -> plain RNN (baseline, struggles with longer sequences)
cell = "lstm"   -> LSTM
cell = "gru"    -> GRU (default: good accuracy, faster than LSTM)
"""

import keras
from keras import layers


def build_rnn(window_size, n_features, cell="gru", units=64,
              dropout=0.3, learning_rate=1e-3):
    recurrent = {
        "simple": layers.SimpleRNN,
        "lstm": layers.LSTM,
        "gru": layers.GRU,
    }[cell]

    model = keras.Sequential([
        layers.Input(shape=(window_size, n_features)),
        recurrent(units),
        layers.Dropout(dropout),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid"),   # probability of attack
    ], name=f"agent2_{cell}")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def predict_rnn(model, generator, threshold=0.5):
    """Return (labels, attack probabilities), same style as Agent 1."""
    probabilities = model.predict(generator, verbose=0).ravel()
    predictions = (probabilities >= threshold).astype(int)
    return predictions, probabilities
