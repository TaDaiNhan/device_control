from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

MODELS_DIR = Path(__file__).resolve().parent / "models"


class BoDieuKhienML:
    # Dự đoán trạng thái ON/OFF cho 4 thiết bị bằng RandomForest
    def __init__(self):
        self.path = MODELS_DIR / "ml_4devices.pkl"
        self.models = {}
        self._nap_hoac_train()

    def _nap_hoac_train(self):
        if self.path.exists():
            self.models = joblib.load(self.path)
            return

        rng = np.random.default_rng(42)
        n = 700
        temp = rng.uniform(18, 40, n)
        humid = rng.uniform(30, 95, n)
        light = rng.uniform(10, 1100, n)

        X = np.column_stack([
            temp + rng.normal(0, 0.3, n),
            humid + rng.normal(0, 1.0, n),
            light + rng.normal(0, 15.0, n),
        ])
        nhan = {
            "dev1": (light < 350).astype(int),                                      # Đèn
            "dev2": (temp >= 29.0).astype(int),                                     # Quạt
            "dev3": ((temp >= 32.0) | ((temp >= 30.5) & (humid >= 75))).astype(int),  # Máy lạnh
            "dev4": (humid < 55.0).astype(int),                                     # Máy bơm
        }
        for key, y in nhan.items():
            clf = RandomForestClassifier(n_estimators=50, max_depth=8, random_state=42)
            clf.fit(X, y)
            self.models[key] = clf

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.models, self.path)

    def du_doan(self, temp, humid, light):
        x = np.array([[float(temp), float(humid), float(light)]])
        return {key: bool(clf.predict(x)[0]) for key, clf in self.models.items()}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class _LSTMDon:
    # Mạng LSTM dự báo 1 chuỗi cảm biến
    def __init__(self, lo, hi, hidden=10, seq_len=8, seed=42):
        self.lo, self.hi, self.H, self.seq_len = float(lo), float(hi), hidden, seq_len
        rng = np.random.default_rng(seed)
        self.Wz = rng.normal(0, 1 / np.sqrt(1 + hidden), (4 * hidden, 1 + hidden))
        self.bz = np.zeros((4 * hidden, 1))
        self.bz[:hidden, 0] = 1.0
        self.Wy = rng.normal(0, 1 / np.sqrt(hidden), (1, hidden))
        self.by = np.zeros((1, 1))

    def _norm(self, a):
        return (a - self.lo) / max(1e-6, self.hi - self.lo)

    def _denorm(self, v):
        return float(np.clip(v * (self.hi - self.lo) + self.lo, self.lo, self.hi))

    def _forward(self, seq):
        H = self.H
        h, c, cache = np.zeros((H, 1)), np.zeros((H, 1)), []
        for val in seq:
            z = np.vstack([[[float(val)]], h])
            gates = self.Wz @ z + self.bz
            f = _sigmoid(gates[0:H])
            i = _sigmoid(gates[H:2 * H])
            g = np.tanh(gates[2 * H:3 * H])
            o = _sigmoid(gates[3 * H:4 * H])
            c_new = f * c + i * g
            tc = np.tanh(c_new)
            h_new = o * tc
            cache.append((z, c, f, i, g, o, tc, h_new))
            c, h = c_new, h_new
        return float((self.Wy @ h + self.by)[0, 0]), cache

    def fit(self, raw_series, epochs=45, lr=0.018):
        s = self._norm(raw_series.astype(float))
        xs = [s[t:t + self.seq_len] for t in range(len(s) - self.seq_len)]
        ys = [float(s[t + self.seq_len]) for t in range(len(s) - self.seq_len)]
        params = [self.Wz, self.bz, self.Wy, self.by]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step = 0

        for _ in range(epochs):
            for k in range(0, len(xs), 16):
                bx, by_batch = xs[k:k + 16], ys[k:k + 16]
                dWz, dbz = np.zeros_like(self.Wz), np.zeros_like(self.bz)
                dWy, dby = np.zeros_like(self.Wy), np.zeros_like(self.by)
                for seq, target in zip(bx, by_batch):
                    yhat, cache = self._forward(seq)
                    dy = 2.0 * (yhat - target)
                    dWy += dy * cache[-1][7].T
                    dby += dy
                    dh, dc = self.Wy.T * dy, np.zeros((self.H, 1))
                    for z, c_prev, f, i, g, o, tc, _ in reversed(cache):
                        do = dh * tc
                        dc_tot = dc + dh * o * (1 - tc * tc)
                        dg = np.vstack([
                            dc_tot * c_prev * f * (1 - f),
                            dc_tot * g * i * (1 - i),
                            dc_tot * i * (1 - g * g),
                            do * o * (1 - o),
                        ])
                        dWz += dg @ z.T
                        dbz += dg
                        dh = (self.Wz.T @ dg)[1:, :]
                        dc = dc_tot * f
                grads = [gr / len(bx) for gr in (dWz, dbz, dWy, dby)]
                norm = float(np.sqrt(sum(np.sum(gr * gr) for gr in grads)))
                if norm > 5.0:
                    grads = [gr * (5.0 / (norm + 1e-8)) for gr in grads]
                step += 1
                for idx, (p, gr) in enumerate(zip(params, grads)):
                    m[idx] = 0.9 * m[idx] + 0.1 * gr
                    v[idx] = 0.999 * v[idx] + 0.001 * (gr * gr)
                    p -= lr * (m[idx] / (1 - 0.9 ** step)) / (np.sqrt(v[idx] / (1 - 0.999 ** step)) + 1e-8)

    def forecast(self, history, steps=3):
        buf = list(self._norm(np.array(history[-self.seq_len:], dtype=float)))
        while len(buf) < self.seq_len:
            buf.insert(0, buf[0])
        out = []
        for _ in range(steps):
            nxt, _ = self._forward(np.array(buf[-self.seq_len:]))
            nxt = float(np.clip(nxt, 0.0, 1.0))
            out.append(self._denorm(nxt))
            buf.append(nxt)
        return out


class DuBaoLSTM:
    # Quản lý 3 model LSTM cho nhiệt độ, độ ẩm, ánh sáng
    GIOI_HAN = {"temp": (18, 40), "humid": (30, 95), "light": (20, 1200)}

    def __init__(self):
        self.path = MODELS_DIR / "lstm_weights.npz"
        self.models = {}
        self._nap_hoac_train()

    def _nap_hoac_train(self):
        if self.path.exists():
            d = np.load(self.path)
            for k, (lo, hi) in self.GIOI_HAN.items():
                m = _LSTMDon(lo, hi)
                m.Wz, m.bz, m.Wy, m.by = d[f"{k}_Wz"], d[f"{k}_bz"], d[f"{k}_Wy"], d[f"{k}_by"]
                self.models[k] = m
            return

        t = np.arange(160, dtype=float)
        ang = 2 * np.pi * (t / 24.0)
        rng = np.random.default_rng(7)
        mau = {
            "temp": np.clip(29.0 + 4.2 * np.sin(ang - 1.2) + rng.normal(0, 0.2, len(t)), 18, 40),
            "humid": np.clip(66.0 - 14.0 * np.sin(ang - 1.2) + rng.normal(0, 0.6, len(t)), 30, 95),
            "light": np.clip(40.0 + 850.0 * np.maximum(0, np.sin(ang - 0.8)) + rng.normal(0, 15, len(t)), 20, 1200),
        }
        luu = {}
        for idx, (k, (lo, hi)) in enumerate(self.GIOI_HAN.items()):
            m = _LSTMDon(lo, hi, seed=42 + idx)
            m.fit(mau[k])
            self.models[k] = m
            luu[f"{k}_Wz"], luu[f"{k}_bz"], luu[f"{k}_Wy"], luu[f"{k}_by"] = m.Wz, m.bz, m.Wy, m.by
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(self.path, **luu)

    def du_bao(self, data, buoc=3):
        ket_qua = {}
        for k, m in self.models.items():
            preds = m.forecast(data[k], steps=buoc)
            ket_qua[k] = [round(v) if k == "light" else round(v, 1) for v in preds]
        return ket_qua
