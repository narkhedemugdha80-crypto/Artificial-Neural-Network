"""
Flask app that serves the ANN.pkl model (Keras 3 Sequential, 10 inputs -> 1 sigmoid output).

How it loads the model
----------------------
ANN.pkl is a pickled Keras model. Instead of importing TensorFlow (huge, and it
often runs out of memory on Render's free tier), this app opens the .keras archive
that is embedded inside the pickle, reads the Dense-layer weights with h5py and runs
the forward pass in plain NumPy. Nothing in the pickle is executed.
If that ever fails, it falls back to a normal pickle.load() (needs tensorflow + keras).
"""
import io
import json
import os
import pickle
import zipfile

import numpy as np
from flask import Flask, jsonify, render_template_string, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "ANN.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")  # optional, see README notes below

# --------------------------------------------------------------------------- #
#  EDIT THIS SECTION so it matches the data your model was trained on.
#  The model expects exactly 10 numbers, in exactly this order.
#  I could not read the real column names from ANN.pkl, so these are placeholders.
# --------------------------------------------------------------------------- #
APP_TITLE = "ANN Predictor"
APP_SUBTITLE = "Enter the feature values and let the neural network make a prediction."
POSITIVE_LABEL = "Positive (Class 1)"
NEGATIVE_LABEL = "Negative (Class 0)"
THRESHOLD = 0.5

FEATURES = [
    # name (form key), label shown on the page, default value, step
    {"name": "f1",  "label": "Feature 1",  "default": 0, "step": "any"},
    {"name": "f2",  "label": "Feature 2",  "default": 0, "step": "any"},
    {"name": "f3",  "label": "Feature 3",  "default": 0, "step": "any"},
    {"name": "f4",  "label": "Feature 4",  "default": 0, "step": "any"},
    {"name": "f5",  "label": "Feature 5",  "default": 0, "step": "any"},
    {"name": "f6",  "label": "Feature 6",  "default": 0, "step": "any"},
    {"name": "f7",  "label": "Feature 7",  "default": 0, "step": "any"},
    {"name": "f8",  "label": "Feature 8",  "default": 0, "step": "any"},
    {"name": "f9",  "label": "Feature 9",  "default": 0, "step": "any"},
    {"name": "f10", "label": "Feature 10", "default": 0, "step": "any"},
]
# --------------------------------------------------------------------------- #

ACTIVATIONS = {
    "relu": lambda x: np.maximum(0.0, x),
    "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
    "tanh": np.tanh,
    "linear": lambda x: x,
    "softmax": lambda x: np.exp(x - x.max(axis=-1, keepdims=True))
    / np.exp(x - x.max(axis=-1, keepdims=True)).sum(axis=-1, keepdims=True),
}


class NumpyDenseModel:
    """Minimal forward-pass engine for a stack of Dense layers."""

    def __init__(self, layers):
        self.layers = layers  # list of (W, b, activation_name)

    def predict(self, x):
        for W, b, act in self.layers:
            x = ACTIVATIONS[act](x @ W + b)
        return x


def load_numpy_model(path):
    import h5py  # imported here so the fallback path works without it

    with open(path, "rb") as f:
        raw = f.read()
    start = raw.find(b"PK\x03\x04")  # the embedded .keras zip archive
    if start < 0:
        raise ValueError("No embedded .keras archive found in pickle")
    zf = zipfile.ZipFile(io.BytesIO(raw[start:]))
    cfg = json.loads(zf.read("config.json"))
    dense_cfgs = [l for l in cfg["config"]["layers"] if l["class_name"] == "Dense"]

    layers = []
    with h5py.File(io.BytesIO(zf.read("model.weights.h5")), "r") as h5:
        for lc in dense_cfgs:
            name = lc["config"]["name"]
            grp = h5["layers"][name]["vars"]
            W = np.array(grp["0"], dtype=np.float32)
            b = np.array(grp["1"], dtype=np.float32)
            layers.append((W, b, lc["config"].get("activation", "linear")))
    return NumpyDenseModel(layers)


def load_model():
    try:
        model = load_numpy_model(MODEL_PATH)
        print("Loaded model with NumPy engine:", [l[0].shape for l in model.layers])
        return model
    except Exception as exc:  # noqa: BLE001
        print("NumPy loader failed (%s). Falling back to pickle.load()" % exc)
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)  # requires tensorflow + keras installed


def load_scaler():
    if os.path.exists(SCALER_PATH):
        with open(SCALER_PATH, "rb") as f:
            return pickle.load(f)  # requires scikit-learn in requirements.txt
    return None


model = load_model()
scaler = load_scaler()

app = Flask(__name__)


@app.route("/")
def index():
    return render_template_string(
        PAGE,
        title=APP_TITLE,
        subtitle=APP_SUBTITLE,
        features=FEATURES,
    )


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or request.form.to_dict()
    try:
        values = [float(payload[f["name"]]) for f in FEATURES]
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Please fill in every field with a valid number."), 400

    x = np.array([values], dtype=np.float32)
    if scaler is not None:
        x = np.asarray(scaler.transform(x), dtype=np.float32)

    prob = float(np.asarray(model.predict(x)).reshape(-1)[0])
    is_positive = prob >= THRESHOLD
    return jsonify(
        probability=round(prob, 4),
        percent=round(prob * 100, 2),
        label=POSITIVE_LABEL if is_positive else NEGATIVE_LABEL,
        positive=is_positive,
    )


@app.route("/health")
def health():
    return jsonify(status="ok")


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root{
    --bg1:#0f172a; --bg2:#1e1b4b; --card:rgba(255,255,255,.07); --border:rgba(255,255,255,.14);
    --text:#e2e8f0; --muted:#94a3b8; --accent:#818cf8; --accent2:#22d3ee;
    --good:#34d399; --bad:#f87171;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{
    font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:var(--text);
    min-height:100vh;padding:32px 16px;
    background:radial-gradient(1200px 600px at 10% -10%,#4338ca55,transparent),
               radial-gradient(900px 500px at 100% 10%,#0891b255,transparent),
               linear-gradient(160deg,var(--bg1),var(--bg2));
    background-attachment:fixed;
  }
  .wrap{max-width:860px;margin:0 auto}
  header{text-align:center;margin-bottom:28px}
  .badge{display:inline-block;font-size:12px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;
    padding:6px 12px;border-radius:999px;background:rgba(129,140,248,.15);color:#c7d2fe;border:1px solid rgba(129,140,248,.35)}
  h1{font-size:clamp(28px,5vw,42px);font-weight:700;margin:14px 0 8px;
    background:linear-gradient(90deg,#c7d2fe,var(--accent2));-webkit-background-clip:text;background-clip:text;color:transparent}
  header p{color:var(--muted);max-width:520px;margin:0 auto;line-height:1.55}
  .card{background:var(--card);border:1px solid var(--border);border-radius:20px;padding:28px;
    backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);box-shadow:0 20px 50px rgba(0,0,0,.35)}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:18px}
  label{display:block;font-size:13px;font-weight:500;color:var(--muted);margin-bottom:6px}
  input{width:100%;padding:12px 14px;font:inherit;color:var(--text);background:rgba(15,23,42,.6);
    border:1px solid var(--border);border-radius:12px;outline:none;transition:border-color .15s,box-shadow .15s}
  input:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(129,140,248,.25)}
  .actions{display:flex;gap:12px;margin-top:26px;flex-wrap:wrap}
  button{font:inherit;font-weight:600;cursor:pointer;border:0;border-radius:12px;padding:13px 22px;transition:transform .12s,opacity .12s}
  button:active{transform:scale(.98)}
  .primary{flex:1;min-width:180px;color:#fff;background:linear-gradient(90deg,#6366f1,#06b6d4);box-shadow:0 8px 24px rgba(99,102,241,.35)}
  .primary:disabled{opacity:.6;cursor:wait}
  .ghost{color:var(--text);background:transparent;border:1px solid var(--border)}
  .ghost:hover{background:rgba(255,255,255,.06)}
  #result{display:none;margin-top:26px;padding:22px;border-radius:16px;border:1px solid var(--border);background:rgba(15,23,42,.55);text-align:center}
  #result.show{display:block;animation:rise .35s ease}
  @keyframes rise{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
  .pill{display:inline-block;padding:6px 14px;border-radius:999px;font-size:13px;font-weight:600;margin-bottom:12px}
  .pill.pos{background:rgba(52,211,153,.15);color:var(--good);border:1px solid rgba(52,211,153,.4)}
  .pill.neg{background:rgba(248,113,113,.15);color:var(--bad);border:1px solid rgba(248,113,113,.4)}
  .big{font-size:48px;font-weight:700;line-height:1}
  .sub{color:var(--muted);font-size:14px;margin:6px 0 16px}
  .bar{height:10px;border-radius:999px;background:rgba(255,255,255,.1);overflow:hidden}
  .bar>div{height:100%;width:0;border-radius:999px;background:linear-gradient(90deg,#6366f1,#22d3ee);transition:width .7s cubic-bezier(.2,.8,.2,1)}
  .err{color:var(--bad);font-weight:500}
  footer{text-align:center;color:var(--muted);font-size:12px;margin-top:22px}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <span class="badge">Neural Network</span>
    <h1>{{ title }}</h1>
    <p>{{ subtitle }}</p>
  </header>

  <div class="card">
    <form id="form" autocomplete="off">
      <div class="grid">
        {% for f in features %}
        <div>
          <label for="{{ f.name }}">{{ f.label }}</label>
          <input type="number" step="{{ f.step }}" id="{{ f.name }}" name="{{ f.name }}" value="{{ f.default }}" required>
        </div>
        {% endfor %}
      </div>
      <div class="actions">
        <button type="submit" class="primary" id="go">Predict</button>
        <button type="button" class="ghost" id="reset">Reset</button>
      </div>
    </form>

    <div id="result" aria-live="polite">
      <div id="pill" class="pill"></div>
      <div class="big" id="pct">0%</div>
      <div class="sub">Model confidence for the positive class</div>
      <div class="bar"><div id="fill"></div></div>
    </div>
  </div>
  <footer>Served with Flask · Deployed on Render</footer>
</div>

<script>
const form = document.getElementById('form');
const btn = document.getElementById('go');
const box = document.getElementById('result');

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  btn.disabled = true; btn.textContent = 'Predicting…';
  const data = Object.fromEntries(new FormData(form).entries());
  try {
    const res = await fetch('/predict', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)
    });
    const out = await res.json();
    box.classList.add('show');
    if (!res.ok) {
      box.innerHTML = '<p class="err">' + (out.error || 'Something went wrong.') + '</p>';
      return;
    }
    box.innerHTML = '<div id="pill" class="pill"></div><div class="big" id="pct"></div>' +
      '<div class="sub">Model confidence for the positive class</div><div class="bar"><div id="fill"></div></div>';
    const pill = document.getElementById('pill');
    pill.textContent = out.label;
    pill.className = 'pill ' + (out.positive ? 'pos' : 'neg');
    document.getElementById('pct').textContent = out.percent.toFixed(1) + '%';
    requestAnimationFrame(() => { document.getElementById('fill').style.width = out.percent + '%'; });
  } catch (err) {
    box.classList.add('show');
    box.innerHTML = '<p class="err">Could not reach the server. Please try again.</p>';
  } finally {
    btn.disabled = false; btn.textContent = 'Predict';
  }
});

document.getElementById('reset').addEventListener('click', () => {
  form.reset(); box.classList.remove('show');
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
