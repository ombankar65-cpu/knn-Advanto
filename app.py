"""
KNN Predictor - Flask app
Features expected by the model: cgpa, iq
Run locally:  python app.py
On Render:    gunicorn app:app
"""
import json
import os
import pickle

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "knn.pkl")

# ----- Edit these to match what your model's classes mean -----
APP_TITLE = "Placement Predictor"
CLASS_LABELS = {0: "Not placed", 1: "Placed"}
# ---------------------------------------------------------------

app = Flask(__name__)

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURES = list(getattr(model, "feature_names_in_", ["cgpa", "iq"]))

# Training points, used only to draw the chart
try:
    _X = np.asarray(model._fit_X)
    _y = np.asarray(model._y)
    TRAIN = [
        {"cgpa": float(x[0]), "iq": float(x[1]), "label": int(model.classes_[c])}
        for x, c in zip(_X, _y)
    ]
except Exception:
    TRAIN = []


def parse_inputs(data):
    try:
        cgpa = float(data.get("cgpa"))
        iq = float(data.get("iq"))
    except (TypeError, ValueError):
        raise ValueError("Enter numbers for both CGPA and IQ.")
    if not (0 <= cgpa <= 10):
        raise ValueError("CGPA must be between 0 and 10.")
    if not (0 <= iq <= 300):
        raise ValueError("IQ must be between 0 and 300.")
    return cgpa, iq


@app.route("/")
def index():
    config = {
        "title": APP_TITLE,
        "labels": {str(k): v for k, v in CLASS_LABELS.items()},
        "train": TRAIN,
        "k": int(model.n_neighbors),
    }
    return (
        PAGE.replace("__CONFIG__", json.dumps(config))
        .replace("__TITLE__", APP_TITLE)
        .replace("__K__", str(model.n_neighbors))
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        cgpa, iq = parse_inputs(request.get_json(silent=True) or request.form)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    X = pd.DataFrame([[cgpa, iq]], columns=FEATURES)
    pred = int(model.predict(X)[0])

    probs = {}
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)[0]
        probs = {str(int(c)): float(v) for c, v in zip(model.classes_, p)}

    _, idx = model.kneighbors(X)
    neighbors = [TRAIN[i] for i in idx[0]] if TRAIN else []

    return jsonify(
        {
            "prediction": pred,
            "label": CLASS_LABELS.get(pred, str(pred)),
            "probabilities": probs,
            "neighbors": neighbors,
        }
    )


@app.route("/health")
def health():
    return {"status": "ok"}


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Instrument+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #eef1f5;
    --surface: #ffffff;
    --ink: #172033;
    --muted: #5d6a82;
    --line: #dbe1ea;
    --yes: #0e8f6e;
    --yes-soft: #dff5ee;
    --no: #d2553d;
    --no-soft: #fbe6e1;
    --accent: #2f4bd8;
    --radius: 18px;
    color-scheme: light;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0f1522;
      --surface: #182033;
      --ink: #e8edf7;
      --muted: #9aa7c0;
      --line: #2a3550;
      --yes: #3fcfa4;
      --yes-soft: #12372f;
      --no: #ff8a72;
      --no-soft: #3d221d;
      --accent: #7c93ff;
      color-scheme: dark;
    }
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: "Instrument Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
    line-height: 1.5;
    min-height: 100vh;
  }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 40px 20px 56px; }
  header { margin-bottom: 28px; }
  h1 {
    font-family: "Bricolage Grotesque", "Instrument Sans", sans-serif;
    font-weight: 700;
    font-size: clamp(2rem, 4.5vw, 3.1rem);
    letter-spacing: -0.02em;
    line-height: 1.05;
    margin: 0 0 10px;
  }
  header p { margin: 0; color: var(--muted); max-width: 56ch; }

  .grid { display: grid; grid-template-columns: 380px 1fr; gap: 20px; align-items: start; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }

  .card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 26px;
  }
  .card h2 {
    font-family: "Bricolage Grotesque", sans-serif;
    font-size: 1.15rem;
    margin: 0 0 18px;
    font-weight: 700;
  }

  .field { margin-bottom: 22px; }
  .field-top { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
  label { font-weight: 600; font-size: .95rem; }
  .hint { color: var(--muted); font-size: .82rem; }
  .num {
    width: 92px; text-align: right;
    font: inherit; font-weight: 600; color: var(--ink);
    background: var(--bg); border: 1px solid var(--line);
    border-radius: 10px; padding: 6px 10px;
  }
  .num:focus-visible, input[type=range]:focus-visible, button:focus-visible {
    outline: 3px solid var(--accent); outline-offset: 2px;
  }
  input[type=range] {
    width: 100%; accent-color: var(--accent); height: 28px; cursor: pointer;
  }

  button.go {
    width: 100%; border: 0; cursor: pointer;
    background: var(--ink); color: var(--surface);
    font: inherit; font-weight: 600; font-size: 1rem;
    padding: 14px 18px; border-radius: 12px;
    transition: transform .12s ease, opacity .2s;
  }
  button.go:hover { transform: translateY(-1px); }
  button.go:active { transform: translateY(0); }
  button.go[disabled] { opacity: .6; cursor: wait; }

  .error { color: var(--no); font-size: .9rem; margin-top: 12px; min-height: 1.2em; }

  .verdict {
    border-radius: 14px; padding: 20px 22px; margin-bottom: 18px;
    background: var(--bg); border: 1px dashed var(--line);
    transition: background .3s, border-color .3s;
  }
  .verdict .small { color: var(--muted); font-size: .85rem; }
  .verdict .big {
    font-family: "Bricolage Grotesque", sans-serif;
    font-size: clamp(1.8rem, 4vw, 2.6rem);
    font-weight: 700; letter-spacing: -0.02em; line-height: 1.1;
  }
  .verdict.yes { background: var(--yes-soft); border: 1px solid var(--yes); }
  .verdict.yes .big { color: var(--yes); }
  .verdict.no { background: var(--no-soft); border: 1px solid var(--no); }
  .verdict.no .big { color: var(--no); }

  .bar { display: flex; height: 10px; border-radius: 99px; overflow: hidden; background: var(--line); margin: 6px 0 4px; }
  .bar span { display: block; height: 100%; transition: width .6s cubic-bezier(.2,.8,.2,1); }
  .bar .b-no { background: var(--no); }
  .bar .b-yes { background: var(--yes); }
  .bar-legend { display: flex; justify-content: space-between; font-size: .82rem; color: var(--muted); }

  .chart-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin: 22px 0 8px; }
  .chart-head h2 { margin: 0; }
  .legend { display: flex; gap: 14px; flex-wrap: wrap; font-size: .82rem; color: var(--muted); }
  .legend i { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: -1px; }
  svg { width: 100%; height: auto; display: block; }
  svg text { fill: var(--muted); font-size: 11px; font-family: inherit; }
  .axis { stroke: var(--line); stroke-width: 1; }
  .pt-yes { fill: var(--yes); opacity: .55; }
  .pt-no { fill: var(--no); opacity: .55; }
  .pt-nb { opacity: 1; stroke: var(--ink); stroke-width: 1.5; }
  .you { fill: var(--accent); stroke: var(--surface); stroke-width: 3; }
  .you-ring { fill: none; stroke: var(--accent); stroke-width: 2; opacity: .45; }
  .link { stroke: var(--accent); stroke-width: 1; stroke-dasharray: 3 3; opacity: .6; }
  .you-grow { animation: pop .5s cubic-bezier(.2,.9,.3,1.4); transform-box: fill-box; transform-origin: center; }
  @keyframes pop { from { transform: scale(0); } to { transform: scale(1); } }
  @media (prefers-reduced-motion: reduce) { .you-grow { animation: none; } .bar span { transition: none; } }

  footer { margin-top: 26px; color: var(--muted); font-size: .85rem; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>__TITLE__</h1>
    <p>Enter a CGPA and IQ score. The model compares them with the __K__ most similar students it was trained on and predicts the outcome.</p>
  </header>

  <div class="grid">
    <section class="card" aria-labelledby="in-h">
      <h2 id="in-h">Student details</h2>
      <form id="f" novalidate>
        <div class="field">
          <div class="field-top">
            <label for="cgpa-n">CGPA</label>
            <input class="num" id="cgpa-n" type="number" step="0.01" min="0" max="10" value="6.5" inputmode="decimal">
          </div>
          <input id="cgpa-r" type="range" min="0" max="10" step="0.05" value="6.5" aria-label="CGPA slider">
          <div class="hint">Scale of 0 to 10</div>
        </div>
        <div class="field">
          <div class="field-top">
            <label for="iq-n">IQ</label>
            <input class="num" id="iq-n" type="number" step="1" min="0" max="300" value="100" inputmode="numeric">
          </div>
          <input id="iq-r" type="range" min="0" max="300" step="1" value="100" aria-label="IQ slider">
          <div class="hint">Typical range 40 to 240</div>
        </div>
        <button class="go" id="btn" type="submit">Predict</button>
        <div class="error" id="err" role="alert"></div>
      </form>
    </section>

    <section class="card" aria-labelledby="out-h">
      <h2 id="out-h">Result</h2>
      <div class="verdict" id="verdict" aria-live="polite">
        <div class="small" id="v-small">Your prediction will appear here.</div>
        <div class="big" id="v-big">&nbsp;</div>
      </div>
      <div id="probs" hidden>
        <div class="bar" aria-hidden="true"><span class="b-no" id="p-no"></span><span class="b-yes" id="p-yes"></span></div>
        <div class="bar-legend"><span id="l-no"></span><span id="l-yes"></span></div>
      </div>

      <div class="chart-head">
        <h2>Where you sit among the training data</h2>
        <div class="legend">
          <span><i style="background:var(--no)"></i><span id="lg-0"></span></span>
          <span><i style="background:var(--yes)"></i><span id="lg-1"></span></span>
          <span><i style="background:var(--accent)"></i>You</span>
        </div>
      </div>
      <svg id="chart" viewBox="0 0 640 380" role="img" aria-label="Scatter plot of CGPA against IQ for the training data"></svg>
    </section>
  </div>
  <footer>Predictions come from a K-nearest-neighbours model and are statistical estimates, not guarantees.</footer>
</div>

<script>
const CFG = __CONFIG__;
const $ = id => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";

$("lg-0").textContent = CFG.labels["0"] || "Class 0";
$("lg-1").textContent = CFG.labels["1"] || "Class 1";

// keep sliders and number boxes in sync
function link(rangeId, numId) {
  const r = $(rangeId), n = $(numId);
  r.addEventListener("input", () => { n.value = r.value; });
  n.addEventListener("input", () => { if (n.value !== "") r.value = n.value; });
}
link("cgpa-r", "cgpa-n");
link("iq-r", "iq-n");

// ---------- chart ----------
const W = 640, H = 380, M = { l: 52, r: 16, t: 14, b: 44 };
const xs = CFG.train.map(p => p.cgpa), ys = CFG.train.map(p => p.iq);
const xMin = 0, xMax = 10;
const yMin = Math.min(30, ...ys) - 5, yMax = Math.max(240, ...ys) + 10;
const sx = v => M.l + (v - xMin) / (xMax - xMin) * (W - M.l - M.r);
const sy = v => H - M.b - (v - yMin) / (yMax - yMin) * (H - M.t - M.b);

function el(name, attrs, parent) {
  const e = document.createElementNS(NS, name);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  (parent || $("chart")).appendChild(e);
  return e;
}

function drawBase(neighbors, you) {
  const svg = $("chart");
  svg.innerHTML = "";
  // grid + ticks
  for (let x = 0; x <= 10; x += 2) {
    el("line", { class: "axis", x1: sx(x), x2: sx(x), y1: M.t, y2: H - M.b });
    el("text", { x: sx(x), y: H - M.b + 18, "text-anchor": "middle" }).textContent = x;
  }
  const yStep = 50;
  for (let y = Math.ceil(yMin / yStep) * yStep; y <= yMax; y += yStep) {
    el("line", { class: "axis", x1: M.l, x2: W - M.r, y1: sy(y), y2: sy(y) });
    el("text", { x: M.l - 8, y: sy(y) + 4, "text-anchor": "end" }).textContent = y;
  }
  el("text", { x: (W + M.l) / 2, y: H - 6, "text-anchor": "middle" }).textContent = "CGPA";
  const yl = el("text", { x: 14, y: H / 2, "text-anchor": "middle", transform: `rotate(-90 14 ${H / 2})` });
  yl.textContent = "IQ";

  const nbKeys = new Set((neighbors || []).map(n => n.cgpa + "|" + n.iq));
  CFG.train.forEach(p => {
    const isNb = nbKeys.has(p.cgpa + "|" + p.iq);
    el("circle", {
      cx: sx(p.cgpa), cy: sy(p.iq), r: isNb ? 6 : 4.5,
      class: (p.label === 1 ? "pt-yes" : "pt-no") + (isNb ? " pt-nb" : "")
    });
  });

  if (you) {
    (neighbors || []).forEach(n =>
      el("line", { class: "link", x1: sx(you.cgpa), y1: sy(you.iq), x2: sx(n.cgpa), y2: sy(n.iq) }));
    const g = el("g", { class: "you-grow" });
    el("circle", { class: "you-ring", cx: sx(you.cgpa), cy: sy(you.iq), r: 14 }, g);
    el("circle", { class: "you", cx: sx(you.cgpa), cy: sy(you.iq), r: 7 }, g);
  }
}
drawBase();

// ---------- predict ----------
$("f").addEventListener("submit", async e => {
  e.preventDefault();
  $("err").textContent = "";
  const cgpa = parseFloat($("cgpa-n").value), iq = parseFloat($("iq-n").value);
  if (isNaN(cgpa) || isNaN(iq)) { $("err").textContent = "Enter numbers for both CGPA and IQ."; return; }

  const btn = $("btn");
  btn.disabled = true; btn.textContent = "Predicting...";
  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cgpa, iq })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Something went wrong. Try again.");

    const v = $("verdict");
    v.className = "verdict " + (data.prediction === 1 ? "yes" : "no");
    $("v-small").textContent = `CGPA ${cgpa} and IQ ${iq} - predicted outcome`;
    $("v-big").textContent = data.label;

    const p0 = (data.probabilities["0"] ?? 0) * 100, p1 = (data.probabilities["1"] ?? 0) * 100;
    $("probs").hidden = false;
    $("p-no").style.width = p0 + "%";
    $("p-yes").style.width = p1 + "%";
    $("l-no").textContent = `${CFG.labels["0"]}: ${p0.toFixed(0)}% of ${CFG.k} neighbours`;
    $("l-yes").textContent = `${CFG.labels["1"]}: ${p1.toFixed(0)}% of ${CFG.k} neighbours`;

    drawBase(data.neighbors, { cgpa, iq });
  } catch (err) {
    $("err").textContent = err.message;
  } finally {
    btn.disabled = false; btn.textContent = "Predict";
  }
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
