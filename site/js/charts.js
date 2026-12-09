/* Small SVG chart functions. Colours come from CSS variables, so light and dark need no redraw.
   Every chart has a title and description for screen readers and a data table behind a <details>. */
(function (root) {
  "use strict";
  var S = function (tag, attrs, kids) { return NP.svgEl(tag, attrs, kids); };

  function niceTicks(lo, hi, n) {
    var span = hi - lo || 1, step = Math.pow(10, Math.floor(Math.log10(span / n)));
    [1, 2, 5, 10].some(function (m) { if (span / (step * m) <= n) { step *= m; return true; } return false; });
    var out = [];
    for (var t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) out.push(+t.toFixed(12));
    return out;
  }
  function tick(v) { var a = Math.abs(v); return a !== 0 && (a < 0.001 || a >= 1e5) ? v.toExponential(0) : String(+v.toPrecision(4)); }

  function frame(host, o, w, h) {
    var fig = NP.el("figure");
    var svg = S("svg", { viewBox: "0 0 " + w + " " + h, role: "img", "aria-labelledby": "t" + o.id + " d" + o.id });
    svg.appendChild(S("title", { id: "t" + o.id, text: o.title }));
    svg.appendChild(S("desc", { id: "d" + o.id, text: o.desc || o.title }));
    fig.appendChild(svg);
    fig.appendChild(NP.el("figcaption", { text: o.title }));
    host.appendChild(fig);
    return { fig: fig, svg: svg };
  }
  function addTable(fig, columns, rows) {
    var d = NP.el("details");
    d.appendChild(NP.el("summary", { text: "Show the data as a table" }));
    d.appendChild(NP.table(columns, rows));
    fig.appendChild(d);
  }
  function legend(svg, items, x, y) {
    items.forEach(function (it, i) {
      var g = S("g", { transform: "translate(" + (x + i * 190) + "," + y + ")" });
      g.appendChild(S("rect", { x: 0, y: -9, width: 12, height: 12, rx: 2, style: "fill:" + it.color }));
      g.appendChild(S("text", { x: 18, y: 1, "font-size": 12, text: it.label }));
      svg.appendChild(g);
    });
  }

  /* Horizontal dots with 95% CI whiskers. rows: {label, value, lo, hi, color, note?}. */
  function dotPlot(host, o) {
    var rows = o.rows, left = o.left || 250, rowH = 26, top = 30, w = 760, h = top + rows.length * rowH + 52;
    var f = frame(host, o, w, h), svg = f.svg;
    var lo = Math.min.apply(null, rows.map(function (r) { return Math.min(r.lo, r.value); }).concat(o.zero ? [0] : []));
    var hi = Math.max.apply(null, rows.map(function (r) { return Math.max(r.hi, r.value); }).concat(o.zero ? [0] : []));
    var pad = (hi - lo) * 0.05; if (!o.zero) lo = Math.max(0, lo - pad); hi += pad;
    var x = function (v) { return left + (v - lo) / (hi - lo) * (w - left - 20); };
    niceTicks(lo, hi, 6).forEach(function (t) {
      svg.appendChild(S("line", { "class": "grid", x1: x(t), x2: x(t), y1: top - 6, y2: top + rows.length * rowH }));
      svg.appendChild(S("text", { "class": "muted", x: x(t), y: top + rows.length * rowH + 16, "text-anchor": "middle", "font-size": 11, text: tick(t) }));
    });
    if (o.zero) svg.appendChild(S("line", { "class": "axis", x1: x(0), x2: x(0), y1: top - 6, y2: top + rows.length * rowH }));
    svg.appendChild(S("text", { "class": "muted", x: left + (w - left - 20) / 2, y: h - 8, "text-anchor": "middle", "font-size": 12, text: o.xLabel }));
    rows.forEach(function (r, i) {
      var y = top + i * rowH + rowH / 2;
      svg.appendChild(S("text", { x: left - 10, y: y + 4, "text-anchor": "end", "font-size": 12, text: r.label }));
      var g = S("g");
      g.appendChild(S("title", { text: r.label + ": " + tick(r.value) + " [" + tick(r.lo) + ", " + tick(r.hi) + "]" }));
      g.appendChild(S("line", { x1: x(r.lo), x2: x(r.hi), y1: y, y2: y, style: "stroke:" + r.color, "stroke-width": 2 }));
      [r.lo, r.hi].forEach(function (e) { g.appendChild(S("line", { x1: x(e), x2: x(e), y1: y - 5, y2: y + 5, style: "stroke:" + r.color, "stroke-width": 2 })); });
      g.appendChild(S("circle", { cx: x(r.value), cy: y, r: 5, style: "fill:" + r.color + ";stroke:var(--bg);stroke-width:2" }));
      svg.appendChild(g);
    });
    addTable(f.fig, ["", o.xLabel, "95% CI low", "95% CI high"], rows.map(function (r) { return [r.label, tick(r.value), tick(r.lo), tick(r.hi)]; }));
  }

  /* Lines and points. series: {label, color, dash?, points:[{x,y}], line?:bool}. opts: xLog, yLog, diagonal. */
  function xyPlot(host, o) {
    var w = 760, h = 420, L = 70, R = 20, T = 30, B = 60, f = frame(host, o, w, h), svg = f.svg;
    var pts = [].concat.apply([], o.series.map(function (s) { return s.points; }));
    var tx = function (v) { return o.xLog ? Math.log10(v) : v; }, ty = function (v) { return o.yLog ? Math.log10(v) : v; };
    var xs = pts.map(function (p) { return tx(p.x); }), ys = pts.map(function (p) { return ty(p.y); });
    var x0 = o.xMin !== undefined ? tx(o.xMin) : Math.min.apply(null, xs), x1 = Math.max.apply(null, xs);
    var y0 = o.yMin !== undefined ? ty(o.yMin) : Math.min.apply(null, ys), y1 = Math.max.apply(null, ys);
    if (o.diagonal) { x0 = y0 = Math.min(x0, y0); x1 = y1 = Math.max(x1, y1); }
    if (x1 === x0) x1 += 1; if (y1 === y0) y1 += 1;
    var X = function (v) { return L + (tx(v) - x0) / (x1 - x0) * (w - L - R); }, Y = function (v) { return h - B - (ty(v) - y0) / (y1 - y0) * (h - B - T); };
    function ticks(a, b, log) {
      if (!log) return niceTicks(a, b, 6);
      var out = []; for (var e = Math.ceil(a); e <= Math.floor(b); e++) out.push(Math.pow(10, e)); return out;
    }
    ticks(x0, x1, o.xLog).forEach(function (t) {
      var px = L + (tx(t) - x0) / (x1 - x0) * (w - L - R);
      svg.appendChild(S("line", { "class": "grid", x1: px, x2: px, y1: T, y2: h - B }));
      svg.appendChild(S("text", { "class": "muted", x: px, y: h - B + 16, "text-anchor": "middle", "font-size": 11, text: tick(t) }));
    });
    ticks(y0, y1, o.yLog).forEach(function (t) {
      var py = h - B - (ty(t) - y0) / (y1 - y0) * (h - B - T);
      svg.appendChild(S("line", { "class": "grid", x1: L, x2: w - R, y1: py, y2: py }));
      svg.appendChild(S("text", { "class": "muted", x: L - 8, y: py + 4, "text-anchor": "end", "font-size": 11, text: tick(t) }));
    });
    svg.appendChild(S("line", { "class": "axis", x1: L, x2: w - R, y1: h - B, y2: h - B }));
    svg.appendChild(S("line", { "class": "axis", x1: L, x2: L, y1: T, y2: h - B }));
    svg.appendChild(S("text", { "class": "muted", x: L + (w - L - R) / 2, y: h - 28, "text-anchor": "middle", "font-size": 12, text: o.xLabel }));
    svg.appendChild(S("text", { "class": "muted", transform: "translate(16," + (T + (h - B - T) / 2) + ") rotate(-90)", "text-anchor": "middle", "font-size": 12, text: o.yLabel }));
    if (o.diagonal) {
      var d = Math.pow(10, x0), e = Math.pow(10, x1);
      svg.appendChild(S("line", { x1: X(o.xLog ? d : x0), y1: Y(o.yLog ? d : y0), x2: X(o.xLog ? e : x1), y2: Y(o.yLog ? e : y1), style: "stroke:var(--muted)", "stroke-dasharray": "4 4" }));
    }
    o.series.forEach(function (s) {
      var g = S("g");
      if (s.line) g.appendChild(S("polyline", { fill: "none", points: s.points.map(function (p) { return X(p.x) + "," + Y(p.y); }).join(" "), style: "stroke:" + s.color, "stroke-width": 2, "stroke-dasharray": s.dash || "none", "stroke-opacity": s.opacity || 1 }));
      s.points.forEach(function (p) {
        var c = S("circle", { cx: X(p.x), cy: Y(p.y), r: s.line && s.points.length > 20 ? 2.5 : 4.5, style: "fill:" + s.color + ";stroke:var(--bg);stroke-width:1.5", "fill-opacity": s.opacity || 1 });
        c.appendChild(S("title", { text: s.label + " (" + tick(p.x) + ", " + tick(p.y) + ")" + (p.note ? " " + p.note : "") }));
        g.appendChild(c);
      });
      svg.appendChild(g);
    });
    var seen = {}, items = [];
    o.series.forEach(function (s) { if (!seen[s.legend || s.label]) { seen[s.legend || s.label] = 1; items.push({ label: s.legend || s.label, color: s.color }); } });
    legend(svg, items, L, 14);
    addTable(f.fig, ["series", o.xLabel, o.yLabel], [].concat.apply([], o.series.map(function (s) { return s.points.map(function (p) { return [s.label + (p.note ? " " + p.note : ""), tick(p.x), tick(p.y)]; }); })));
  }

  root.Charts = { dotPlot: dotPlot, xyPlot: xyPlot };
})(window);
