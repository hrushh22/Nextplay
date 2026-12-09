/* The demo's recommender logic, independent of the page and of the ONNX runtime (both are passed in), so it can be
   tested in node. It mirrors reference_recommend in scripts/export_demo.py. Item indices are positions in the bundle. */
(function (root) {
  "use strict";

  var halfTable = null;
  function decodeF16(u16) {
    if (!halfTable) {
      halfTable = new Float32Array(65536);
      for (var h = 0; h < 65536; h++) {
        var s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
        halfTable[h] = e === 0 ? s * Math.pow(2, -14) * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + f / 1024);
      }
    }
    var out = new Float32Array(u16.length);
    for (var i = 0; i < u16.length; i++) out[i] = halfTable[u16[i]];
    return out;
  }

  /* raw: {name: ArrayBuffer} for the .f16/.i32/.u16 files; manifest as written by export_demo.py. */
  function arrays(manifest, raw) {
    var b = { m: manifest };
    b.vectors = decodeF16(new Uint16Array(raw["vectors.f16"]));
    b.hist = decodeF16(new Uint16Array(raw["hist.f16"]));
    b.stats = decodeF16(new Uint16Array(raw["stats.f16"]));
    b.text = decodeF16(new Uint16Array(raw["text.f16"]));
    b.codes = new Int32Array(raw["codes.i32"]);
    b.covisIdx = new Uint16Array(raw["covis_idx.u16"]);
    b.covisVal = decodeF16(new Uint16Array(raw["covis_val.f16"]));
    b.col = {};
    manifest.feature_names.forEach(function (n, i) { b.col[n] = i; });
    return b;
  }

  function dot(a, ao, b, bo, n) { var s = 0; for (var i = 0; i < n; i++) s += a[ao + i] * b[bo + i]; return s; }
  function normalize(v, n, off) { var s = 0; for (var i = 0; i < n; i++) s += v[off + i] * v[off + i]; return Math.sqrt(s) || 1e-12; }

  /* Candidates (best retrieval score first) and their ranker inputs for one history (oldest first). */
  function featureBlock(b, history, query) {
    var m = b.m, N = m.items, D = m.dim, T = m.text_dim, F = m.feature_names.length, c = b.col;
    var seen = new Uint8Array(N); history.forEach(function (i) { seen[i] = 1; });
    var score = new Float32Array(N);
    for (var i = 0; i < N; i++) score[i] = seen[i] ? -Infinity : dot(b.vectors, i * D, query, 0, D);
    var n = Math.min(m.candidates, N - history.length);
    var order = Array.prototype.slice.call(new Int32Array(N).map(function (_, k) { return k; }));
    order.sort(function (p, q) { return score[q] - score[p] || p - q; });
    var items = Int32Array.from(order.slice(0, n));
    var x = new Float32Array(n * F);
    var last = history[history.length - 1], recent = history.slice(-20);
    var mean = new Float32Array(T);
    recent.forEach(function (r) { for (var t = 0; t < T; t++) mean[t] += b.text[r * T + t] / recent.length; });
    var mn = normalize(mean, T, 0); for (var t = 0; t < T; t++) mean[t] /= Math.max(mn, 1e-12);
    var tail = history.slice(-5);
    var accRecent = new Float32Array(N), accNewest = new Float32Array(N), K = m.neighbours;
    tail.forEach(function (it, k) {
      var wr = Math.pow(0.8, tail.length - 1 - k), wn = k === tail.length - 1 ? 1 : 0;
      for (var j = 0; j < K; j++) {
        var v = b.covisVal[it * K + j]; if (v === 0) continue;
        var to = b.covisIdx[it * K + j]; accRecent[to] += wr * v; accNewest[to] += wn * v;
      }
    });
    var storeLast = b.codes[last * 2], catLast = b.codes[last * 2 + 1];
    for (var r = 0; r < n; r++) {
      var it = items[r], o = r * F, st = it * 4;
      x[o + c.score] = score[it]; x[o + c.log_rank] = Math.log1p(r);
      x[o + c.log_count] = b.stats[st]; x[o + c.log_count_30d] = b.stats[st + 1]; x[o + c.log_count_7d] = b.stats[st + 2];
      x[o + c.log_age_days] = b.stats[st + 3]; x[o + c.unseen] = b.stats[st] === 0 ? 1 : 0;
      x[o + c.covis_recent] = accRecent[it]; x[o + c.covis_newest] = accNewest[it];
      x[o + c.text_newest] = dot(b.text, it * T, b.text, last * T, T);
      x[o + c.text_history] = dot(b.text, it * T, mean, 0, T);
      var store = b.codes[it * 2], cat = b.codes[it * 2 + 1];
      x[o + c.store_newest] = store >= 0 && store === storeLast ? 1 : 0;
      var share = 0; recent.forEach(function (h) { if (store >= 0 && b.codes[h * 2] === store) share++; });
      x[o + c.store_share] = share / recent.length;
      x[o + c.category_newest] = cat >= 0 && cat === catLast ? 1 : 0;
      x[o + c.log_history] = Math.log1p(history.length); x[o + c.log_days_since] = 0;
    }
    return { items: items, x: x, n: n, F: F };
  }

  function interp(x, xs, ys) {
    if (x <= xs[0]) return ys[0]; if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
    var lo = 0, hi = xs.length - 1;
    while (hi - lo > 1) { var mid = (lo + hi) >> 1; if (xs[mid] <= x) lo = mid; else hi = mid; }
    return ys[lo] + (ys[hi] - ys[lo]) * (x - xs[lo]) / (xs[hi] - xs[lo]);
  }

  /* runTower(Float32Array rows*hidden, rows) -> Promise<Float32Array dim>; runRanker(Float32Array rows*F, rows) -> Promise<Float32Array>. */
  function recommend(b, history, runTower, runRanker, k) {
    var m = b.m, H = m.hidden, hist = history.slice(-m.history);
    var rows = new Float32Array(hist.length * H);
    hist.forEach(function (it, i) { rows.set(b.hist.subarray(it * H, (it + 1) * H), i * H); });
    return runTower(rows, hist.length).then(function (query) {
      var blk = featureBlock(b, history, query), groups = Object.keys(m.groups);
      var F = blk.F, order = null, logits = null;
      return runRanker(blk.x, blk.n).then(function (l) {
        logits = l;
        order = Array.prototype.slice.call(new Int32Array(blk.n).map(function (_, i) { return i; }));
        order.sort(function (p, q) { return logits[q] - logits[p] || p - q; });
        order = order.slice(0, k);
        var z = new Float32Array(groups.length * order.length * F);
        groups.forEach(function (g, gi) {
          order.forEach(function (ci, oi) {
            var o = (gi * order.length + oi) * F;
            z.set(blk.x.subarray(ci * F, (ci + 1) * F), o);
            m.groups[g].forEach(function (name) { z[o + b.col[name]] = 0; });
          });
        });
        return runRanker(z, groups.length * order.length);
      }).then(function (zl) {
        var recent = history.slice(-20), D = m.dim;
        var picks = order.map(function (ci, oi) {
          var item = blk.items[ci], best = -Infinity, bi = recent[0];
          recent.forEach(function (h) { var s = dot(b.vectors, h * D, b.vectors, item * D, D); if (s > best) { best = s; bi = h; } });
          var drops = groups.map(function (g, gi) { return { group: g, drop: logits[ci] - zl[gi * order.length + oi] }; });
          drops.sort(function (p, q) { return q.drop - p.drop; });
          var p = 1 / (1 + Math.exp(-logits[ci]));
          return { index: item, retrievalRank: ci, logit: logits[ci], probability: interp(p, m.calibrator.x, m.calibrator.y),
            why: { nearest: bi, similarity: best, groups: drops.slice(0, 3) } };
        });
        var retrieval = Array.prototype.slice.call(blk.items.subarray(0, k));
        return { ranked: picks, retrieval: retrieval };
      });
    });
  }

  var api = { decodeF16: decodeF16, arrays: arrays, featureBlock: featureBlock, recommend: recommend, interp: interp };
  root.NPRec = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
