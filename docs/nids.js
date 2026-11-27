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

  /** Run the classifier (encoder layers + classification head) on one encoded record. */
  function predict(layers, x) {
    let h = x;
    for (const L of layers) {
      const out = Float64Array.from(L.b);
      for (let i = 0; i < h.length; i++) {
        const xi = h[i];
        if (xi === 0) continue;               // most one-hot inputs are 0, skip them
        const row = L.W[i];
        for (let j = 0; j < out.length; j++) out[j] += xi * row[j];
      }
      h = activate(out, L.activation);
    }
    return h;   // class probabilities, in the order of model.classes
  }

  const NIDS = { parseRecords, prepareLayers, encode, predict };
  root.NIDS = NIDS;
  if (typeof module !== "undefined" && module.exports) module.exports = NIDS;
})(typeof window !== "undefined" ? window : globalThis);
