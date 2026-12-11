(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  var B = null, titles = [], history = [], towerSession = null, rankerSession = null, busy = false, again = false;
  var GROUPS = { retrieval: "retrieval score", popularity: "popularity", covisitation: "co-visitation", content: "content similarity", user: "your history length" };

  function bytes(name) { return fetch("demo/" + name).then(function (r) { if (!r.ok) throw new Error(name + ": HTTP " + r.status); return r.arrayBuffer(); }); }
  function json(name) { return fetch("demo/" + name).then(function (r) { if (!r.ok) throw new Error(name + ": HTTP " + r.status); return r.json(); }); }

  function load() {
    if (typeof ort === "undefined") throw new Error("onnxruntime-web is not on this site (site/vendor/ort is built in CI by scripts/build_site.py --vendor-ort)");
    ort.env.wasm.wasmPaths = new URL("vendor/ort/", document.baseURI).href;
    ort.env.wasm.numThreads = 1;
    return json("manifest.json").then(function (m) {
      var names = Object.keys(m.files);
      return Promise.all([json("items.json"), Promise.all(names.map(bytes)),
        ort.InferenceSession.create("demo/tower.onnx", { executionProviders: ["wasm"] }),
        ort.InferenceSession.create("demo/ranker.onnx", { executionProviders: ["wasm"] }),
        json("examples.json").catch(function () { return { examples: [] }; })]).then(function (r) {
        var raw = {}; names.forEach(function (n, i) { raw[n] = r[1][i]; });
        B = NPRec.arrays(m, raw); titles = r[0].titles; towerSession = r[2]; rankerSession = r[3];
        return r[4];
      });
    });
  }

  function runTower(rows, n) {
    return towerSession.run({ x: new ort.Tensor("float32", rows, [n, B.m.hidden]) }).then(function (o) { return o.query.data; });
  }
  function runRanker(x, n) {
    return rankerSession.run({ features: new ort.Tensor("float32", x, [n, B.m.feature_names.length]) }).then(function (o) { return o.logits.data; });
  }

  function chip(i) {
    var c = document.createElement("span"); c.className = "chip"; c.appendChild(document.createTextNode(titles[i]));
    var x = document.createElement("button"); x.type = "button"; x.textContent = "×"; x.setAttribute("aria-label", "Remove " + titles[i]);
    x.onclick = function () { history.splice(history.indexOf(i), 1); update(); };
    c.appendChild(x); return c;
  }
  function renderHistory() {
    var h = $("history"); h.textContent = "";
    if (!history.length) h.textContent = "Nothing yet.";
    history.forEach(function (i) { h.appendChild(chip(i)); });
  }
  function search() {
    var q = $("q").value.trim().toLowerCase(), box = $("hits"); box.textContent = "";
    if (q.length < 2) return;
    var n = 0;
    for (var i = 0; i < titles.length && n < 8; i++) {
      if (history.indexOf(i) >= 0 || titles[i].toLowerCase().indexOf(q) < 0) continue;
      n++;
      (function (idx) {
        var b = document.createElement("button"); b.type = "button"; b.textContent = titles[idx];
        b.onclick = function () { history.push(idx); $("q").value = ""; box.textContent = ""; update(); };
        box.appendChild(b);
      })(i);
    }
    if (!n) box.textContent = "No match in the demo list.";
  }

  function li(text, why) {
    var l = document.createElement("li"); l.appendChild(document.createTextNode(text));
    if (why) { var d = document.createElement("div"); d.className = "why"; d.textContent = why; l.appendChild(d); }
    return l;
  }
  function render(res, ms) {
    var recs = $("recs"), ret = $("retrieval"); recs.textContent = ""; ret.textContent = "";
    res.ranked.forEach(function (r, pos) {
      var move = r.retrievalRank - pos, arrow = r.retrievalRank < 10 ? "retrieval rank " + (r.retrievalRank + 1) : "retrieval rank " + (r.retrievalRank + 1) + ", lifted by the ranker";
      var why = "Closest game in your history: " + titles[r.why.nearest] + " (similarity " + r.why.similarity.toFixed(2) + "). Top feature groups: " +
        r.why.groups.map(function (g) { return GROUPS[g.group] + " (" + (g.drop >= 0 ? "+" : "") + g.drop.toFixed(2) + ")"; }).join(", ") + ". " + arrow + ".";
      var l = li(titles[r.index] + "  — " + (r.probability * 100).toFixed(2) + "% estimated chance of being next, among the 200 candidates", why);
      recs.appendChild(l);
    });
    res.retrieval.forEach(function (i) { ret.appendChild(li(titles[i])); });
    $("status").textContent = "Computed in " + ms.toFixed(0) + " ms on this device.";
  }

  function update() {
    renderHistory(); search();
    if (!B) return;
    if (!history.length) { $("recs").textContent = ""; $("retrieval").textContent = ""; $("status").textContent = "Add at least one game."; return; }
    if (busy) { again = true; return; }
    busy = true; var t0 = performance.now();
    NPRec.recommend(B, history.slice(), runTower, runRanker, 10).then(function (r) { render(r, performance.now() - t0); })
      .catch(function (e) { $("status").textContent = "Error: " + e.message; })
      .then(function () { busy = false; if (again) { again = false; update(); } });
  }

  function examples(list) {
    var box = $("examples");
    list.forEach(function (e) {
      var picks = [];
      if (e.titles) e.titles.forEach(function (t) { var i = titles.indexOf(t); if (i >= 0) picks.push(i); });
      else for (var i = 0; i < titles.length && picks.length < (e.take || 4); i++) if (titles[i].indexOf(e.contains) >= 0) picks.push(i);
      if (!picks.length) return;
      var b = document.createElement("button"); b.type = "button"; b.textContent = e.name; b.style.marginRight = ".4rem";
      b.onclick = function () { history = picks.slice(); update(); };
      box.appendChild(b);
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    $("q").addEventListener("input", search);
    $("clear").onclick = function () { history = []; update(); };
    renderHistory();
    var p;
    try { p = load(); } catch (e) { $("status").textContent = e.message; return; }
    p.then(function (ex) {
      var m = B.m;
      if (m.synthetic) { var d = document.createElement("div"); d.className = "synthetic"; d.setAttribute("role", "note"); d.textContent = m.label || "SYNTHETIC bundle: recommendations are meaningless."; $("banner").appendChild(d); }
      $("limits").textContent = "Limits: only the " + m.items.toLocaleString("en-US") + " most popular games are in this demo. " + m.approximations.join(" ");
      examples(ex.examples || []); $("status").textContent = "Ready."; update();
    }).catch(function (e) { $("status").textContent = "Could not load the demo: " + e.message; });
  });
})();
