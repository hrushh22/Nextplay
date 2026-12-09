/* Shared helpers: data loading, number formatting, theme, and a generic renderer for result files. */
(function (root) {
  "use strict";
  var cache = {};
  var SYSTEMS = {
    popularity: "Popularity", covisitation: "Co-visitation", bpr: "BPR matrix factorisation",
    twotower: "Two-tower (retrieval only)", sasrec: "SASRec", two_stage: "Two-stage: two-tower + DCN-v2",
    tiger: "TIGER", llm: "LLM reranker",
  };
  var WINDOWS = { 1: "validation", 2: "test", 3: "holdout" };

  function getJSON(path) {
    if (!cache[path]) {
      cache[path] = fetch(path).then(function (r) {
        if (!r.ok) throw new Error(path + ": HTTP " + r.status);
        return r.json();
      });
    }
    return cache[path];
  }
  var data = function (rel) { return getJSON("data/" + rel); };

  function walk(node, path) {
    var keys = path.split(".");
    for (var i = 0; i < keys.length; i++) {
      if (node === undefined || node === null) return undefined;
      node = node[keys[i]];
    }
    return node;
  }

  function fmt(v, kind) {
    if (typeof v !== "number" || !isFinite(v)) return String(v);
    switch (kind) {
      case "int": return Math.round(v).toLocaleString("en-US");
      case "f2": return v.toFixed(2);
      case "f3": return v.toFixed(3);
      case "f4": return v.toFixed(4);
      case "f5": return v.toFixed(5);
      case "pct1": return (v * 100).toFixed(1) + "%";
      case "pct2": return (v * 100).toFixed(2) + "%";
      case "ms1": return v.toFixed(1) + " ms";
      case "ms2": return v.toFixed(2) + " ms";
      default: return String(v);
    }
  }

  /* Fill every [data-n="file:key.key"] element from site/data/. */
  function fillNumbers() {
    var nodes = document.querySelectorAll("[data-n]");
    return Promise.all(Array.prototype.map.call(nodes, function (el) {
      var ref = el.getAttribute("data-n"), at = ref.indexOf(":");
      return data(ref.slice(0, at)).then(function (json) {
        var v = walk(json, ref.slice(at + 1));
        el.textContent = fmt(v, el.getAttribute("data-fmt"));
      }).catch(function () { el.textContent = "n/a"; });
    }));
  }

  function el(tag, attrs, children) {
    var ns = ["svg", "g", "line", "rect", "circle", "path", "text", "title", "desc", "polyline"].indexOf(tag) >= 0 && root.__svg;
    var node = ns ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === "text") node.textContent = attrs[k]; else node.setAttribute(k, attrs[k]);
    });
    (children || []).forEach(function (c) { node.appendChild(c); });
    return node;
  }
  function svgEl(tag, attrs, children) { root.__svg = true; var n = el(tag, attrs, children); root.__svg = false; return n; }

  function table(columns, rows) {
    var t = el("table");
    var head = el("tr");
    columns.forEach(function (c) { head.appendChild(el("th", { text: c })); });
    t.appendChild(el("thead", {}, [head]));
    var body = el("tbody");
    rows.forEach(function (r) {
      var tr = el("tr");
      r.forEach(function (cell) { tr.appendChild(el("td", { text: String(cell) })); });
      body.appendChild(tr);
    });
    t.appendChild(body);
    var wrap = el("div", { "class": "scroll" });
    wrap.appendChild(t);
    return wrap;
  }

  function index() { return data("index.json"); }

  /* A pending notice, or the renderer's output, for one section id from index.json. */
  function slot(id, render) {
    var host = document.querySelector('[data-slot="' + id + '"]');
    if (!host) return Promise.resolve();
    return index().then(function (idx) {
      var s = idx.sections[id];
      if (!s || s.status !== "ready") { host.hidden = false; return; }
      host.querySelectorAll(".pending").forEach(function (n) { n.remove(); });
      var out = el("div");
      host.appendChild(out);
      return render(out, s.files);
    }).catch(function (e) { host.appendChild(el("p", { "class": "note", text: "Could not load results: " + e.message })); });
  }

  /* Raw view of any result file: every number and string leaf as a row. No assumptions about the schema. */
  function flatten(node, path, out) {
    if (node !== null && typeof node === "object") {
      Object.keys(node).forEach(function (k) { flatten(node[k], path ? path + "." + k : k, out); });
    } else out.push([path, typeof node === "number" ? (Math.abs(node) < 1e-3 && node !== 0 ? node.toExponential(3) : +node.toFixed(5)) : node]);
    return out;
  }
  function renderRaw(host, files) {
    return Promise.all(files.map(function (f) {
      return data(f).then(function (j) {
        var rows = flatten(j, "", []);
        var shown = rows.slice(0, 600);
        var d = el("details");
        d.appendChild(el("summary", { text: f + " (" + rows.length + " values)" }));
        d.appendChild(table(["key", "value"], shown));
        if (rows.length > shown.length) d.appendChild(el("p", { "class": "note", text: "First " + shown.length + " values shown." }));
        host.appendChild(d);
      });
    }));
  }

  function verdictCards(host, files) {
    return Promise.all(files.map(function (f) { return data(f); })).then(function (all) {
      all.forEach(function (v, i) {
        var box = el("div", { "class": "cards" });
        ["Q1", "Q2"].forEach(function (q) {
          var r = v.verdicts && v.verdicts[q];
          if (!r) return;
          var c = el("div", { "class": "card" });
          c.appendChild(el("div", { "class": "verdict", text: q + ": " + r.verdict }));
          c.appendChild(el("div", { text: r.a + " vs " + r.b + ", " + r.metric + " on " + r.slice }));
          c.appendChild(el("div", { text: "difference " + fmt(r.diff, "f4") + ", 95% CI [" + fmt(r.ci95[0], "f4") + ", " + fmt(r.ci95[1], "f4") + "], p " + fmt(r.p, "f4") + ", Holm " + (r.holm_rejected ? "rejects" : "does not reject") }));
          box.appendChild(c);
        });
        if (v.verdicts && v.verdicts.complete === false) box.appendChild(el("p", { "class": "note", text: "Incomplete: missing " + v.verdicts.missing.join(", ") + "." }));
        host.appendChild(el("h4", { text: files[i] }));
        host.appendChild(box);
      });
      return renderRaw(host, files);
    });
  }

  function theme() {
    var b = document.getElementById("theme");
    if (!b) return;
    var saved = localStorage.getItem("theme");
    if (saved) document.documentElement.setAttribute("data-theme", saved);
    b.addEventListener("click", function () {
      var dark = getComputedStyle(document.documentElement).colorScheme === "dark";
      var next = dark ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("theme", next);
    });
  }

  root.NP = { SYSTEMS: SYSTEMS, WINDOWS: WINDOWS, getJSON: getJSON, data: data, index: index, fmt: fmt, walk: walk,
    fillNumbers: fillNumbers, el: el, svgEl: svgEl, table: table, slot: slot, renderRaw: renderRaw, verdictCards: verdictCards, theme: theme };
  document.addEventListener("DOMContentLoaded", theme);
})(typeof window !== "undefined" ? window : globalThis);
