/*
 * Network Intrusion Detection - model logic for the web page.
 * Everything runs in the visitor's browser: no data is sent anywhere.
 * model.json is created by export_web_model.py from the models trained in the notebook.
 */
(function (root) {
  "use strict";

  /** Parse the NSL-KDD CSV into record objects (numbers for numeric columns, text for the others). */
  function parseRecords(csvText, textColumns) {
    const lines = csvText.trim().split(/\r?\n/);
    const header = lines[0].split(",");
    const isText = new Set(textColumns);
    const records = new Array(lines.length - 1);
    for (let r = 1; r < lines.length; r++) {
      const cells = lines[r].split(",");
      const record = {};
      for (let c = 0; c < header.length; c++) {
        record[header[c]] = isText.has(header[c]) ? cells[c] : Number(cells[c]);
      }
      records[r - 1] = record;
    }
    return records;
  }

  /** Turn the exported weights into typed arrays for fast calculation. */
  function prepareLayers(layers) {
    return layers.map((L) => ({
      activation: L.activation,
      W: L.W.map((row) => Float64Array.from(row)),
      b: Float64Array.from(L.b),
    }));
  }

  /** Same preprocessing as the notebook: standardise numeric features, one-hot encode categorical ones. */
  function encode(record, inputs) {
    const x = new Float64Array(inputs.length);
    for (let i = 0; i < inputs.length; i++) {
      const spec = inputs[i];
      if (spec[0] === "num") x[i] = (Number(record[spec[1]]) - spec[2]) / spec[3];
      else x[i] = record[spec[1]] === spec[2] ? 1 : 0;   // unseen category -> all zeros, as in training
    }
    return x;
  }

  function activate(v, name) {
    if (name === "relu") return v.map((a) => (a > 0 ? a : 0));
    if (name === "sigmoid") return v.map((a) => 1 / (1 + Math.exp(-a)));
    if (name === "tanh") return v.map((a) => Math.tanh(a));
    if (name === "softmax") {
      let max = -Infinity;
      for (const a of v) if (a > max) max = a;
      const e = v.map((a) => Math.exp(a - max));
      let sum = 0;
      for (const a of e) sum += a;
      return e.map((a) => a / sum);
    }
    return v;   // linear
  }

  /** Same as activate(), but changes v itself (no new array). */
  function activateInPlace(v, name) {
    const n = v.length;
    if (name === "relu") { for (let i = 0; i < n; i++) if (v[i] < 0) v[i] = 0; }
    else if (name === "sigmoid") { for (let i = 0; i < n; i++) v[i] = 1 / (1 + Math.exp(-v[i])); }
    else if (name === "tanh") { for (let i = 0; i < n; i++) v[i] = Math.tanh(v[i]); }
    else if (name === "softmax") {
      let max = -Infinity, sum = 0;
      for (let i = 0; i < n; i++) if (v[i] > max) max = v[i];
      for (let i = 0; i < n; i++) { v[i] = Math.exp(v[i] - max); sum += v[i]; }
      for (let i = 0; i < n; i++) v[i] /= sum;
    }
  }

  /** Dense layer before its activation: h · W + b. */
  function dense(L, h) {
    const out = Float64Array.from(L.b);
    for (let i = 0; i < h.length; i++) {
      const xi = h[i];
      if (xi === 0) continue;               // most one-hot inputs are 0, skip them
      const row = L.W[i];
      for (let j = 0; j < out.length; j++) out[j] += xi * row[j];
    }
    return out;
  }

  /** Run the classifier (encoder layers + classification head) on one encoded record. */
  function predict(layers, x) {
    let h = x;
    for (const L of layers) h = activate(dense(L, h), L.activation);
    return h;   // class probabilities, in the order of model.classes
  }

  // ---------------- SHAP (Kernel SHAP, as shap.KernelExplainer in the notebook) ----------------

  /** Small seeded random generator (mulberry32): the same record always gets the same explanation. */
  function seededRandom(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), a | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function binomial(n, k) {
    let r = 1;
    for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
    return r;
  }

  function forEachCombination(n, k, fn) {
    const idx = Array.from({ length: k }, (_, i) => i);
    for (;;) {
      fn(idx);
      let i = k - 1;
      while (i >= 0 && idx[i] === n - k + i) i--;
      if (i < 0) return;
      idx[i]++;
      for (let j = i + 1; j < k; j++) idx[j] = idx[j - 1] + 1;
    }
  }

  const normalise = (v) => { const s = v.reduce((a, b) => a + b, 0); return v.map((a) => a / s); };
  const complement = (m) => m.map((v) => 1 - v);

  /**
   * Coalitions of features to evaluate, with their Shapley kernel weights. Same scheme as shap's
   * KernelExplainer: small subset sizes are enumerated completely while the sample budget allows,
   * the remaining sizes are sampled at random, each sample together with its complement.
   */
  function sampleCoalitions(M, nsamples, random) {
    const masks = [], weights = [];
    nsamples = Math.min(nsamples, M <= 30 ? 2 ** M - 2 : 2 ** 30);
    const numSizes = Math.ceil((M - 1) / 2), numPaired = Math.floor((M - 1) / 2);
    const weightVector = normalise(Array.from({ length: numSizes }, (_, i) =>
      ((M - 1) / ((i + 1) * (M - i - 1))) * (i < numPaired ? 2 : 1)));

    let numFull = 0, left = nsamples, remaining = weightVector.slice();
    for (let s = 1; s <= numSizes; s++) {
      const nsubsets = binomial(M, s) * (s <= numPaired ? 2 : 1);
      if ((left * remaining[s - 1]) / nsubsets < 1 - 1e-8) break;
      numFull++;
      left -= nsubsets;
      if (remaining[s - 1] < 1) remaining = remaining.map((w) => w / (1 - remaining[s - 1]));
      const w = weightVector[s - 1] / binomial(M, s) / (s <= numPaired ? 2 : 1);
      forEachCombination(M, s, (idx) => {
        const m = new Uint8Array(M);
        for (const i of idx) m[i] = 1;
        masks.push(m); weights.push(w);
        if (s <= numPaired) { masks.push(complement(m)); weights.push(w); }
      });
    }

    const numFixed = masks.length;
    let samplesLeft = nsamples - numFixed;
    if (numFull !== numSizes && samplesLeft > 0) {
      const halved = weightVector.map((w, i) => (i < numPaired ? w / 2 : w));   // two samples per draw
      const p = normalise(halved.slice(numFull));
      const used = new Map();
      for (let draw = 0; samplesLeft > 0 && draw < 4 * (nsamples - numFixed); draw++) {
        let u = random(), ind = 0;
        while (ind < p.length - 1 && u >= p[ind]) { u -= p[ind]; ind++; }
        const size = ind + numFull + 1;
        const order = Array.from({ length: M }, (_, i) => i);
        for (let i = M - 1; i > 0; i--) {
          const j = Math.floor(random() * (i + 1));
          [order[i], order[j]] = [order[j], order[i]];
        }
        const m = new Uint8Array(M);
        for (let i = 0; i < size; i++) m[order[i]] = 1;
        const key = m.join("");
        let pos = used.get(key);
        const isNew = pos === undefined;
        if (isNew) {
          pos = masks.length;
          used.set(key, pos);
          samplesLeft--;
          masks.push(m); weights.push(1);
        } else weights[pos] += 1;
        if (samplesLeft > 0 && size <= numPaired) {
          if (isNew) { samplesLeft--; masks.push(complement(m)); weights.push(1); }
          else if (pos + 1 < weights.length) weights[pos + 1] += 1;
        }
      }
      const weightLeft = weightVector.slice(numFull).reduce((a, b) => a + b, 0);
      let total = 0;
      for (let k = numFixed; k < weights.length; k++) total += weights[k];
      for (let k = numFixed; k < weights.length; k++) weights[k] *= weightLeft / total;
    }
    return { masks, weights };
  }

  /** Solve A · x = b (A square) by Gaussian elimination with partial pivoting. */
  function solveLinear(A, b) {
    const n = b.length, M = A.map((row, i) => [...row, b[i]]);
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      if (Math.abs(M[c][c]) < 1e-300) continue;
      for (let r = c + 1; r < n; r++) {
        const f = M[r][c] / M[c][c];
        if (f !== 0) for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    const x = new Float64Array(n);
    for (let r = n - 1; r >= 0; r--) {
      let s = M[r][n];
      for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
      x[r] = Math.abs(M[r][r]) < 1e-300 ? 0 : s / M[r][r];
    }
    return x;
  }

  /**
   * Least angle regression from the Gram matrix G = XᵀX and c = Xᵀy: the first `count` features
   * to enter, as sklearn's lars_path(X, y, max_iter=count) returns them.
   */
  function larsSelect(G, c, count) {
    const p = c.length, cov = Float64Array.from(c), active = [], signs = [];
    const inactive = new Set(Array.from({ length: p }, (_, i) => i));
    while (active.length < Math.min(count, p)) {
      let j = -1;
      for (const k of inactive) if (j < 0 || Math.abs(cov[k]) > Math.abs(cov[j])) j = k;
      const C = Math.abs(cov[j]);
      active.push(j); signs.push(cov[j] < 0 ? -1 : 1); inactive.delete(j);
      if (active.length >= Math.min(count, p) || C === 0) break;
      // equiangular direction of the active features
      const GA = active.map((a, i) => active.map((b, k) => signs[i] * signs[k] * G[a][b]));
      const q = solveLinear(GA, new Float64Array(active.length).fill(1));
      const AA = 1 / Math.sqrt(q.reduce((s, v) => s + v, 0));
      const d = active.map((a, i) => signs[i] * AA * q[i]);
      let gamma = C / AA;
      const corr = new Float64Array(p);
      for (const k of inactive) {
        for (let i = 0; i < active.length; i++) corr[k] += G[k][active[i]] * d[i];
        for (const g of [(C - cov[k]) / (AA - corr[k]), (C + cov[k]) / (AA + corr[k])]) {
          if (g > 1e-12 && g < gamma) gamma = g;
        }
      }
      for (const k of inactive) cov[k] -= gamma * corr[k];
    }
    return active;
  }

  /**
   * Kernel SHAP for one record. `output` is the class whose probability is explained.
   * Returns { step(n), result() }: call step() until it returns 1 (it evaluates n coalitions at a
   * time, so the page stays responsive), then result() gives the SHAP value of every model input.
   */
  function createKernelShap(layers, x, background, opts) {
    const { output = 0, nsamples = 2000, numFeatures = 10, seed = 42 } = opts || {};
    const f = (v) => predict(layers, v)[output];
    const R = background.length, P = x.length;
    const fx = f(x);
    let fnull = 0;
    for (const b of background) fnull += f(b);
    fnull /= R;
    const total = fx - fnull;

    // Only inputs that differ from at least one background record can change the prediction
    const close = (a, b) => Math.abs(a - b) <= 1e-8 + 1e-5 * Math.abs(b);
    const varying = [];
    for (let j = 0; j < P; j++) if (background.some((b) => !close(x[j], b[j]))) varying.push(j);
    const M = varying.length;
    const phi = new Float64Array(P);
    const summary = () => ({ phi, fx, base: fnull, varying: M });
    if (M <= 1) {
      if (M === 1) phi[varying[0]] = total;
      return { total: 0, step: () => 1, result: summary };
    }

    const { masks, weights } = sampleCoalitions(M, nsamples, seededRandom(seed));
    // First layer done incrementally: start from each background record's h·W + b and add
    // (x - background) · W for the inputs switched on in the coalition
    const [first, ...rest] = layers;
    const start = background.map((b) => dense(first, b));
    const diffs = background.map((b) => {
      const k = [], d = [];
      varying.forEach((j, i) => { if (x[j] !== b[j]) { k.push(i); d.push(x[j] - b[j]); } });
      return { k: Int32Array.from(k), d: Float64Array.from(d) };
    });
    // The other layers as flat arrays with reusable buffers (this loop runs nsamples × R times)
    const H = first.b.length, h = new Float64Array(H);
    const flat = rest.map((L) => {
      const n = L.b.length, W = new Float64Array(L.W.length * n);
      L.W.forEach((row, i) => W.set(row, i * n));
      return { W, b: L.b, n, activation: L.activation, out: new Float64Array(n) };
    });
    const ey = new Float64Array(masks.length);
    let next = 0;

    function step(count) {
      const end = Math.min(masks.length, next + count);
      for (; next < end; next++) {
        const m = masks[next];
        let sum = 0;
        for (let r = 0; r < R; r++) {
          h.set(start[r]);
          const { k, d } = diffs[r];
          for (let t = 0; t < k.length; t++) {
            if (!m[k[t]]) continue;
            const row = first.W[varying[k[t]]], dt = d[t];
            for (let q = 0; q < H; q++) h[q] += dt * row[q];
          }
          activateInPlace(h, first.activation);
          let cur = h;
          for (const L of flat) {
            const out = L.out, n = L.n, W = L.W;
            out.set(L.b);
            for (let i = 0; i < cur.length; i++) {
              const v = cur[i];
              if (v === 0) continue;
              const base = i * n;
              for (let j = 0; j < n; j++) out[j] += v * W[base + j];
            }
            activateInPlace(out, L.activation);
            cur = out;
          }
          sum += cur[output];
        }
        ey[next] = sum / R;
      }
      return masks.length ? next / masks.length : 1;
    }

    function result() {
      // 1) keep the `numFeatures` most important inputs (shap's default l1_reg="num_features(10)"),
      //    using the same augmented regression shap passes to lars_path
      const G = Array.from({ length: M }, () => new Float64Array(M)), c = new Float64Array(M);
      masks.forEach((m, n) => {
        let s = 0;
        for (let i = 0; i < M; i++) s += m[i];
        const y = ey[n] - fnull;
        const w1 = weights[n] * (M - s), w2 = weights[n] * s;
        for (let a = 0; a < M; a++) {
          const a1 = m[a], a2 = m[a] - 1;
          c[a] += w1 * a1 * y + w2 * a2 * (y - total);
          for (let b = 0; b < M; b++) G[a][b] += w1 * a1 * m[b] + w2 * a2 * (m[b] - 1);
        }
      });
      const chosen = larsSelect(G, c, numFeatures);
      // 2) weighted least squares on the chosen inputs, with the SHAP values adding up to fx - base
      const last = chosen[chosen.length - 1], others = chosen.slice(0, -1);
      const n = others.length;
      const A = Array.from({ length: n }, () => new Float64Array(n)), rhs = new Float64Array(n);
      masks.forEach((m, k) => {
        const y = ey[k] - fnull - m[last] * total, w = weights[k];
        const e = others.map((i) => m[i] - m[last]);
        for (let a = 0; a < n; a++) {
          if (e[a] === 0) continue;
          rhs[a] += w * e[a] * y;
          for (let b = 0; b < n; b++) A[a][b] += w * e[a] * e[b];
        }
      });
      const coef = n ? solveLinear(A, rhs) : new Float64Array(0);
      let used = 0;
      others.forEach((i, a) => { phi[varying[i]] = coef[a]; used += coef[a]; });
      phi[varying[last]] = total - used;
      return summary();
    }

    return { total: masks.length, step, result, debug: { masks, weights, ey, varying } };
  }

  /** Kernel SHAP in one call (used for testing outside the browser). */
  function kernelShap(layers, x, background, opts) {
    const k = createKernelShap(layers, x, background, opts);
    while (k.step(1e9) < 1);
    return Object.assign(k.result(), { debug: k.debug });
  }

  const NIDS = { parseRecords, prepareLayers, encode, predict, createKernelShap, kernelShap };
  root.NIDS = NIDS;
  if (typeof module !== "undefined" && module.exports) module.exports = NIDS;
})(typeof window !== "undefined" ? window : globalThis);
