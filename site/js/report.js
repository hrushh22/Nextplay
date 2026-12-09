/* The report page: charts and tables from site/data/. Nothing here contains a result typed by hand. */
(function () {
  "use strict";
  var VG = "video_games/";
  var FILES = {
    popularity: VG + "val/summary_popularity.json", covisitation: VG + "val/summary_covisitation.json",
    bpr: VG + "val/summary_bpr.json", twotower: VG + "twotower/summary_twotower.json",
    sasrec: VG + "sasrec/summary_sasrec.json", two_stage: VG + "ranker/summary_two_stage.json",
  };
  var color = function (k) { return "var(--c-" + k + ")"; };
  var metric = function (s, part, m) { return s.slices[part].metrics[m]; };
  var load = function (map) {
    var keys = Object.keys(map);
    return Promise.all(keys.map(function (k) { return NP.data(map[k]); })).then(function (v) {
      var out = {}; keys.forEach(function (k, i) { out[k] = v[i]; }); return out;
    });
  };
  var host = function (id) { return document.getElementById(id); };
  var f4 = function (v) { return NP.fmt(v, "f4"); };
  var ci = function (m) { return f4(m.mean) + " [" + f4(m.lo) + ", " + f4(m.hi) + "]"; };

  function main() {
    return load(FILES).then(function (s) {
      var order = Object.keys(s).sort(function (a, b) { return metric(s[b], "all", "ndcg@10").mean - metric(s[a], "all", "ndcg@10").mean; });
      Charts.dotPlot(host("chart-main"), { id: "main", title: "NDCG@10 on the validation window, all events, with 95% bootstrap intervals",
        xLabel: "NDCG@10", rows: order.map(function (k) { var m = metric(s[k], "all", "ndcg@10"); return { label: NP.SYSTEMS[k], value: m.mean, lo: m.lo, hi: m.hi, color: color(k) }; }) });
      var rows = order.map(function (k) {
        var x = s[k];
        return [NP.SYSTEMS[k], ci(metric(x, "all", "ndcg@10")), ci(metric(x, "all", "recall@50")), ci(metric(x, "all", "recall@100")),
          ci(metric(x, "cold", "recall@50")), NP.fmt(x["coverage@10"], "pct2"), x["seed_std_ndcg@10"] === undefined ? "n/a" : f4(x["seed_std_ndcg@10"])];
      });
      host("table-main").appendChild(NP.table(["System", "NDCG@10", "Recall@50", "Recall@100", "Cold-item Recall@50", "Coverage@10", "Seed std NDCG@10"], rows));
      var slice = [];
      ["all", "light", "heavy", "cold"].forEach(function (part) {
        order.forEach(function (k) { var m = metric(s[k], part, "ndcg@10"); slice.push({ label: NP.SYSTEMS[k].split(":")[0] + ", " + part, value: m.mean, lo: m.lo, hi: m.hi, color: color(k) }); });
      });
      Charts.dotPlot(host("chart-slices"), { id: "slices", title: "NDCG@10 by user and item slice, validation window", xLabel: "NDCG@10", rows: slice, left: 330,
        desc: "Dots with 95% intervals for every system on the all, light-user, heavy-user and cold-item slices." });
      return NP.data(VG + "comparisons/two_stage-sasrec_val.json");
    }).then(function (c) {
      var d = c.differences, rows = [];
      ["all", "light", "heavy", "cold"].forEach(function (part) {
        ["ndcg@10", "recall@100"].forEach(function (m) { var x = d[part][m]; rows.push({ label: part + ", " + m, value: x.diff, lo: x.lo, hi: x.hi, color: color("two_stage") }); });
      });
      Charts.dotPlot(host("chart-q1"), { id: "q1", title: "Validation: two-stage minus SASRec, paired over users, 95% intervals (above zero favours two-stage)", xLabel: "difference", zero: true, rows: rows });
    });
  }

  function ablations() {
    var tt = { twotower: "twotower/summary_twotower.json", no_text: "twotower/summary_no_text.json", no_logq: "twotower/summary_no_logq.json", no_id_dropout: "twotower/summary_no_id_dropout.json" };
    var names = { twotower: "Full two-tower", no_text: "No text embedding", no_logq: "No logQ correction", no_id_dropout: "No ID dropout" };
    var map = {}; Object.keys(tt).forEach(function (k) { map[k] = VG + tt[k]; });
    var p = load(map).then(function (s) {
      [["all", "ndcg@10", "a-tt1"], ["all", "recall@100", "a-tt2"], ["cold", "recall@50", "a-tt3"]].forEach(function (c) {
        Charts.dotPlot(host(c[2]), { id: c[2], title: "Two-tower ablations, validation, " + c[0] + " events: " + c[1], xLabel: c[1], rows: Object.keys(tt).map(function (k) { var m = metric(s[k], c[0], c[1]); return { label: names[k], value: m.mean, lo: m.lo, hi: m.hi, color: color("twotower") }; }) });
      });
    });
    var rk = { two_stage: "ranker/summary_two_stage.json", no_retrieval: "ranker/summary_no_retrieval.json", no_popularity: "ranker/summary_no_popularity.json",
      no_covisitation: "ranker/summary_no_covisitation.json", no_content: "ranker/summary_no_content.json", no_user: "ranker/summary_no_user.json", retrieval_only: "ranker/summary_retrieval_only.json" };
    var rnames = { two_stage: "Full ranker", no_retrieval: "Without retrieval features", no_popularity: "Without popularity features", no_covisitation: "Without co-visitation features", no_content: "Without content features", no_user: "Without user features", retrieval_only: "Retrieval order only (no ranker)" };
    var map2 = {}; Object.keys(rk).forEach(function (k) { map2[k] = VG + rk[k]; });
    var q = load(map2).then(function (s) {
      Charts.dotPlot(host("a-rk1"), { id: "ark1", title: "Ranker feature-group ablations, validation, NDCG@10", xLabel: "NDCG@10", left: 270,
        rows: Object.keys(rk).map(function (k) { var m = metric(s[k], "all", "ndcg@10"); return { label: rnames[k], value: m.mean, lo: m.lo, hi: m.hi, color: color("two_stage") }; }) });
      return NP.data(VG + "ranker/differences_two_stage.json");
    }).then(function (d) {
      var rows = ["no_retrieval", "no_popularity", "no_covisitation", "no_content", "no_user", "retrieval_only"].map(function (k) {
        var x = d["two_stage - " + k].all["ndcg@10"]; return { label: "Full minus " + rnames[k].toLowerCase(), value: x.diff, lo: x.lo, hi: x.hi, color: color("two_stage") };
      });
      Charts.dotPlot(host("a-rk2"), { id: "ark2", title: "Paired NDCG@10 drop from removing each feature group (above zero: the group helps), 95% intervals", xLabel: "difference in NDCG@10", zero: true, left: 330, rows: rows });
    });
    return Promise.all([p, q]);
  }

  function calibration() {
    return NP.data(VG + "ranker/ranker.json").then(function (r) {
      var series = [], rows = [];
      r.seeds.forEach(function (s) {
        [["before", "Before calibration", "var(--c-sasrec)"], ["after", "After isotonic calibration", "var(--c-two_stage)"]].forEach(function (c) {
          series.push({ label: c[1] + ", seed " + s.seed, legend: c[1], color: c[2], line: true, opacity: 0.85,
            points: s[c[0]].reliability.map(function (b) { return { x: b.predicted, y: b.observed }; }) });
        });
        rows.push(["seed " + s.seed, NP.fmt(s.before.brier, "f5"), NP.fmt(s.after.brier, "f5"), NP.fmt(s.before.ece, "f5"), NP.fmt(s.after.ece, "f5"),
          NP.fmt(s.target_in_candidates, "pct1"), f4(s.group_auc), f4(s.retrieval_group_auc)]);
      });
      Charts.xyPlot(host("chart-cal"), { id: "cal", title: "Reliability: observed frequency against predicted probability, equal-count bins, log scales, dashed line is perfect calibration",
        xLabel: "mean predicted probability", yLabel: "observed frequency", xLog: true, yLog: true, diagonal: true, series: series });
      host("table-cal").appendChild(NP.table(["Seed", "Brier before", "Brier after", "ECE before", "ECE after", "Targets in the 200 candidates", "Ranker group AUC", "Retrieval-score group AUC"], rows));
    });
  }

  function ann() {
    return NP.data(VG + "twotower/ann.json").then(function (a) {
      var groups = {}, colors = { flat: "var(--c-popularity)", hnsw32: "var(--c-two_stage)", ivf_flat: "var(--c-sasrec)", ivfpq: "var(--c-tiger)" };
      a.points.forEach(function (p) {
        (groups[p.index] = groups[p.index] || []).push({ x: p.p50_ms, y: p["recall@100"], note: p.efSearch !== undefined ? "efSearch " + p.efSearch : p.nprobe !== undefined ? "nprobe " + p.nprobe : "" });
      });
      Charts.xyPlot(host("chart-ann"), { id: "ann", title: "Index trade-off for the item vectors: Recall@100 against median search time (log scale)", xLabel: "median search time per query, ms", yLabel: "Recall@100 against exact search", xLog: true,
        series: Object.keys(groups).map(function (k) { return { label: k, color: colors[k] || "var(--c-other)", line: true, points: groups[k].sort(function (u, v) { return u.x - v.x; }) }; }) });
      host("ann-note").textContent = "Measured on " + NP.fmt(a.items, "int") + " item vectors of dimension " + a.dim + ", " + NP.fmt(a.queries, "int") + " queries.";
    });
  }

  function checks() {
    return NP.data(VG + "data_checks.json").then(function (c) {
      host("checks").appendChild(NP.table(["Check", "Passed"], Object.keys(c).map(function (k) { return [k.replace(/_/g, " "), c[k].passed ? "yes" : "NO"]; })));
    });
  }

  function slots() {
    NP.slot("test_verdicts", NP.verdictCards);
    ["test_results", "holdout_results", "ab_replay", "drift", "tiger", "llm_reranker", "scale_track", "serving_latency"].forEach(function (id) { NP.slot(id, NP.renderRaw); });
  }

  document.addEventListener("DOMContentLoaded", function () {
    NP.fillNumbers();
    [main, ablations, calibration, ann, checks].forEach(function (f) { f().catch(function (e) { console.error(e); }); });
    slots();
  });
})();
