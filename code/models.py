"""Neural network builders (Keras) and a scikit-learn stand-in used only for --dry-run testing."""
import numpy as np
from pipeline import WINDOW

NAMES = ["ANN", "CNN", "LSTM"]
DESC = {
    "ANN": "Fully connected network on the flattened 30-day window (Dense 64, Dropout 0.2, Dense 32, output).",
    "CNN": "1D convolutions that scan the window for short patterns (Conv 32, Pool, Conv 32, global average, Dense 32).",
    "LSTM": "Long Short-Term Memory layer (32 units) that reads the window day by day and keeps a memory of it.",
}


class KerasModel:
    def __init__(self, name, n_feat, seed=42):
        from tensorflow import keras
        self.keras = keras; keras.utils.set_random_seed(seed); L = keras.layers
        inp = keras.Input(shape=(WINDOW, n_feat))
        if name == "ANN":
            x = L.Flatten()(inp); x = L.Dense(64, activation="relu")(x); x = L.Dropout(0.2)(x); x = L.Dense(32, activation="relu")(x)
        elif name == "CNN":
            x = L.Conv1D(32, 3, activation="relu", padding="same")(inp); x = L.MaxPooling1D(2)(x)
            x = L.Conv1D(32, 3, activation="relu", padding="same")(x); x = L.GlobalAveragePooling1D()(x); x = L.Dense(32, activation="relu")(x)
        elif name == "LSTM":
            x = L.LSTM(32)(inp); x = L.Dropout(0.2)(x); x = L.Dense(16, activation="relu")(x)
        else:
            raise ValueError(name)
        self.m = keras.Model(inp, L.Dense(1)(x))
        self.m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")

    @property
    def n_params(self): return int(self.m.count_params())

    def fit(self, Xtr, ytr, Xva, yva, epochs=60):
        es = self.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
        h = self.m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=64, callbacks=[es], verbose=0, shuffle=True)
        return {k: [float(v) for v in vals] for k, vals in h.history.items()}

    def predict(self, X): return self.m.predict(X, verbose=0).ravel()

    def summary_text(self):
        lines = []; self.m.summary(print_fn=lines.append); return "\n".join(lines)


class SkModel:
    """DRY-RUN ONLY: sklearn MLP used to test the pipeline end to end where Keras is unavailable."""
    def __init__(self, name, n_feat, seed=42):
        from sklearn.neural_network import MLPRegressor
        size = {"ANN": (64, 32), "CNN": (32,), "LSTM": (16,)}[name]
        self.m = MLPRegressor(hidden_layer_sizes=size, max_iter=40, random_state=seed)
    @property
    def n_params(self): return int(sum(w.size for w in self.m.coefs_) + sum(b.size for b in self.m.intercepts_))
    def fit(self, Xtr, ytr, Xva, yva, epochs=60):
        import warnings; warnings.filterwarnings("ignore")
        self.m.fit(Xtr.reshape(len(Xtr), -1), ytr)
        lc = [float(v) for v in self.m.loss_curve_]; return {"loss": lc, "val_loss": lc}
    def predict(self, X): return self.m.predict(X.reshape(len(X), -1))
    def summary_text(self): return f"sklearn stand-in (dry run): {self.m}"
