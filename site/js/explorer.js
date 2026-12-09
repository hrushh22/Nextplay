/* Sortable tables over every summary_*.json (and summaries_test.json) and differences_*.json in site/data/. */
(function () {
  "use strict";
  var metricRows = [], diffRows = [];
  var state = { metrics: { key: "system", dir: 1 }, diffs: { key: "pair", dir: 1 } };

  function windowName(summary, file) {
    if (file.indexOf("/holdout/") >= 0) return "holdout";
    if (file.indexOf("/test/") >= 0 || /summaries_test/.test(file)) return "test";
    return NP.WINDOWS[summary.window] || "window " + summary.window;
  }
  function addSummary(s, file, name) {
    var folder = file.replace(/\/[^/]*$/, "");
    Object.keys(s.slices || {}).forEach(function (part) {
      var sl = s.slices[part];
      Object.keys(sl.metrics).forEach(function (m) {
        var x = sl.metrics[m];
        metricRows.push({ system: name || s.system, folder: folder, window: windowName(s, file), slice: part, metric: m, mean: x.mean, lo: x.lo, hi: x.hi, users: sl.users, events: sl.events });
      });
    });
  }
  function addDiffs(d, file) {
    var folder = file.replace(/\/[^/]*$/, "");
    Object.keys(d).forEach(function (pair) {
      Object.keys(d[pair]).forEach(function (part) {
        Object.keys(d[pair][part]).forEach(function (m) {
          var x = d[pair][part][m];
          diffRows.push({ pair: pair, folder: folder, window: windowName({ window: 1 }, file), slice: part, metric: m, diff: x.diff, lo: x.lo, hi: x.hi, p: x.p });
        });
      });
    });
  }

  function fillSelect(id, values) {
    var sel = document.getElementById(id);
    sel.appendChild(NP.el("option", { value: "", text: "all" }));
    values.forEach(function (v) { sel.appendChild(NP.el("option", { value: v, text: v })); });
    sel.addEventListener("change", render);
  }
  var uniq = function (rows, k) { var u = {}; rows.forEach(function (r) { u[r[k]] = 1; }); return Object.keys(u); };

  function build(host, rows, cols, st, countId) {
    var q = document.getElementById("f-text").value.toLowerCase();
    var f = { window: document.getElementById("f-window").value, slice: document.getElementById("f-slice").value, metric: document.getElementById("f-metric").value };
    var shown = rows.filter(function (r) {
      return (!f.window || r.window === f.window) && (!f.slice || r.slice === f.slice) && (!f.metric || r.metric === f.metric) &&
        (!q || ((r.system || r.pair) + " " + r.folder).toLowerCase().indexOf(q) >= 0);
    });
    shown.sort(function (a, b) {
      var x = a[st.key], y = b[st.key];
      return (typeof x === "number" ? x - y : String(x).localeCompare(String(y))) * st.dir;
    });
    document.getElementById(countId).textContent = shown.length + " of " + rows.length + " rows shown.";
    var t = NP.el("table"), head = NP.el("tr");
    cols.forEach(function (c) {
      var th = NP.el("th", { text: c[1], "data-sort": c[0], tabindex: 0, role: "columnheader" });
      if (st.key === c[0]) th.setAttribute("aria-sort", st.dir > 0 ? "ascending" : "descending");
      var go = function () { st.dir = st.key === c[0] ? -st.dir : 1; st.key = c[0]; render(); };
      th.addEventListener("click", go);
      th.addEventListener("keydown", function (e) { if (e.key === "Enter") go(); });
      head.appendChild(th);
    });
    t.appendChild(NP.el("thead", {}, [head]));
    var body = NP.el("tbody");
    shown.slice(0, 1500).forEach(function (r) {
      var tr = NP.el("tr");
      cols.forEach(function (c) { var v = r[c[0]]; tr.appendChild(NP.el("td", { text: typeof v === "number" ? (c[0] === "users" || c[0] === "events" ? NP.fmt(v, "int") : NP.fmt(v, "f4")) : v })); });
      body.appendChild(tr);
    });
    t.appendChild(body);
    host.textContent = "";
    var wrap = NP.el("div", { "class": "scroll" }); wrap.appendChild(t); host.appendChild(wrap);
    if (shown.length > 1500) host.appendChild(NP.el("p", { "class": "note", text: "Only the first 1500 rows are drawn; narrow the filters." }));
  }

  function render() {
    build(document.getElementById("t-metrics"), metricRows,
      [["system", "System"], ["window", "Window"], ["slice", "Slice"], ["metric", "Metric"], ["mean", "Mean"], ["lo", "95% low"], ["hi", "95% high"], ["users", "Users"], ["events", "Events"], ["folder", "Folder"]], state.metrics, "count-metrics");
    build(document.getElementById("t-diffs"), diffRows,
      [["pair", "Comparison"], ["window", "Window"], ["slice", "Slice"], ["metric", "Metric"], ["diff", "Difference"], ["lo", "95% low"], ["hi", "95% high"], ["p", "p"], ["folder", "Folder"]], state.diffs, "count-diffs");
  }

  document.addEventListener("DOMContentLoaded", function () {
    NP.index().then(function (idx) {
      var files = idx.files.filter(function (f) { return /(^|\/)(summary_[^/]*|summaries_test|differences[^/]*|[^/]*differences)\.json$/.test(f); });
      return Promise.all(files.map(function (f) { return NP.data(f).then(function (j) { return [f, j]; }); }));
    }).then(function (all) {
      all.forEach(function (pair) {
        var f = pair[0], j = pair[1];
        if (/summaries_test\.json$/.test(f)) Object.keys(j).forEach(function (k) { addSummary(j[k], f, k); });
        else if (/summary_/.test(f)) addSummary(j, f);
        else addDiffs(j, f);
      });
      fillSelect("f-window", uniq(metricRows.concat(diffRows), "window"));
      fillSelect("f-slice", uniq(metricRows, "slice"));
      fillSelect("f-metric", uniq(metricRows, "metric"));
      document.getElementById("f-text").addEventListener("input", render);
      render();
    }).catch(function (e) { document.getElementById("t-metrics").textContent = "Could not load results: " + e.message + ". Run python scripts/build_site.py first."; });
  });
})();
