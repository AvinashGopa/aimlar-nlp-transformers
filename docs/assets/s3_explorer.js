/* Case studies (s3) · Part C: interactive explorers (no Python needed).
   window.S3_DATA (docs/assets/s3_data.js) holds the real predictions, map coordinates and RAG answers exported from the executed notebooks. */
(function () {
  "use strict";
  const CFG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] };
  const BASE = { margin: { l: 60, r: 20, t: 40, b: 50 }, font: { family: "Segoe UI, system-ui, sans-serif", size: 12 },
    paper_bgcolor: "#fff", plot_bgcolor: "#fff", hovermode: "closest" };
  const C = { navy: "#0F1D26", lime: "#8DB32A", blue: "#1F5C8B", rust: "#C0632B", teal: "#1F7A6E", grey: "#8a979e", red: "#B03A2E", purple: "#6A4C93", gold: "#D4A017" };
  const PAL = [C.navy, C.teal, C.rust, C.lime, C.blue, C.grey, C.purple, C.gold];
  const $ = id => document.getElementById(id);
  const D = () => window.S3_DATA || {};
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const fails = [];

  // ---------------------------------------------------------------- C1 triage: models and threshold
  function c1init() {
    const d = D().cs1; if (!d || !$("c1-model")) return;
    const sel = $("c1-model");
    d.models.forEach((m, i) => { const o = document.createElement("option"); o.value = i; o.textContent = m.name; sel.appendChild(o); });
    $("c1-tau").value = d.tau;
    sel.addEventListener("change", c1); $("c1-tau").addEventListener("input", c1);
    c1();
    // confusion matrix of the best system
    const cm = d.cm, rowSum = cm.map(r => r.reduce((a, b) => a + b, 0));
    Plotly.newPlot("c1c", [{ z: cm.map((r, i) => r.map(v => v / rowSum[i])).reverse(), x: d.desks, y: d.desks.slice().reverse(), type: "heatmap",
      colorscale: [[0, "#ffffff"], [1, C.blue]], showscale: false, text: cm.slice().reverse().map(r => r.map(String)), texttemplate: "%{text}",
      hovertemplate: "true %{y} → predicted %{x}: %{text} messages<extra></extra>" }],
      Object.assign({}, BASE, { title: { text: "Best system: confusion matrix (rows = true desk, counts)", font: { size: 13 } }, height: 360,
        xaxis: { title: "predicted desk" }, yaxis: { title: "true desk", automargin: true }, margin: { l: 90, r: 20, t: 40, b: 60 } }), CFG);
  }
  function curve(m) {
    const idx = m.conf.map((c, i) => i).sort((a, b) => m.conf[b] - m.conf[a]);
    const cov = [], acc = []; let ok = 0;
    idx.forEach((i, r) => { ok += m.ok[i]; cov.push(100 * (r + 1) / idx.length); acc.push(100 * ok / (r + 1)); });
    return { cov, acc };
  }
  function atTau(m, tau) {
    let n = 0, ok = 0;
    m.conf.forEach((c, i) => { if (c >= tau) { n++; ok += m.ok[i]; } });
    return { n, ok, cov: 100 * n / m.conf.length, acc: n ? 100 * ok / n : NaN };
  }
  function c1() {
    const d = D().cs1, mi = +$("c1-model").value, m = d.models[mi], tau = +$("c1-tau").value;
    $("c1-tau-val").textContent = tau.toFixed(2);
    Plotly.react("c1a", [
      { y: d.models.map(x => x.name).reverse(), x: d.models.map(x => x.f1).reverse(), type: "bar", orientation: "h", name: "macro-F1",
        marker: { color: d.models.map((x, i) => i === mi ? C.teal : "#c9d2d6").reverse() }, text: d.models.map(x => x.f1.toFixed(2)).reverse(), textposition: "outside",
        hovertemplate: "%{y}<br>macro-F1 %{x:.3f}<extra></extra>" }],
      Object.assign({}, BASE, { title: { text: `Macro-F1 on ${d.n_test} messages with unseen phrasing`, font: { size: 13 } }, height: 340,
        xaxis: { range: [0, 1], title: "macro-F1" }, yaxis: { automargin: true }, margin: { l: 10, r: 30, t: 40, b: 50 },
        shapes: [{ type: "line", x0: 1 / 7, x1: 1 / 7, yref: "paper", y0: 0, y1: 1, line: { color: C.rust, dash: "dash", width: 1 } }],
        annotations: [{ x: 1 / 7, y: -0.13, yref: "paper", text: "guessing", showarrow: false, font: { size: 10, color: C.rust } }] }), CFG);
    const cv = curve(m), here = atTau(m, tau), best = d.models.find(x => x.name === d.best), bt = atTau(best, d.tau);
    const traces = [{ x: cv.cov, y: cv.acc, mode: "lines", name: m.name, line: { color: C.teal, width: 2.5 },
      hovertemplate: "coverage %{x:.0f} %<br>accuracy of routed %{y:.1f} %<extra></extra>" }];
    if (here.n) traces.push({ x: [here.cov], y: [here.acc], mode: "markers", name: "your τ", marker: { color: C.navy, size: 11 } });
    traces.push({ x: [bt.cov, bt.cov], y: [0, 100], mode: "lines", name: `best system, τ = ${d.tau} (chosen on training data)`, line: { color: C.rust, dash: "dash", width: 1.2 } });
    Plotly.react("c1b", traces, Object.assign({}, BASE, { title: { text: "Coverage vs accuracy (most confident first)", font: { size: 13 } }, height: 340,
      xaxis: { title: "% of messages routed automatically", range: [0, 100] }, yaxis: { title: "accuracy of routed messages (%)", range: [0, 102] },
      legend: { orientation: "h", y: -0.28, font: { size: 10 } }, margin: { l: 60, r: 20, t: 40, b: 95 } }), CFG);
    const auto_ok = Math.round(1000 * here.ok / m.conf.length), auto_bad = Math.round(1000 * (here.n - here.ok) / m.conf.length), staff = 1000 - auto_ok - auto_bad;
    $("c1-stats").innerHTML = here.n
      ? `<b>${esc(m.name)}</b> at τ = ${tau.toFixed(2)}: ${here.n} of ${m.conf.length} messages (<b>${here.cov.toFixed(0)} %</b>) routed automatically, `
        + `<b>${here.acc.toFixed(1)} %</b> of them to the right desk; ${m.conf.length - here.n} go to a person. Per 1,000 similar messages: about `
        + `<b>${auto_ok}</b> routed correctly, <b>${auto_bad}</b> routed to the wrong desk, <b>${staff}</b> read by staff.`
      : `No message reaches τ = ${tau.toFixed(2)} for this system: everything goes to a person.`;
  }

  // ---------------------------------------------------------------- C2 map of 960 abstracts
  let c2ready = false;
  function c2init() {
    const d = D().cs2; if (!d || !$("c2")) return;
    const f = $("c2-filter");
    [["all", "all clusters"]].concat(Object.keys(d.labels).map(c => [c, `cluster ${c}: ${d.labels[c]}`]))
      .forEach(([v, t]) => { const o = document.createElement("option"); o.value = v; o.textContent = t; f.appendChild(o); });
    ["c2-color", "c2-filter"].forEach(id => $(id).addEventListener("change", c2));
    $("c2-find").addEventListener("input", c2);
    c2();
    $("c2").on("plotly_click", ev => {
      const p = ev.points[0]; if (!p || p.customdata === undefined) return;
      const r = d.pts[p.customdata];
      $("c2-info").innerHTML = `<b>${esc(r[5])}</b> (${r[4]}) · ${esc(r[7])} · search topic: ${esc(r[3])} · cluster ${r[2]} (${esc(d.labels[r[2]])})<br>`
        + `<a href="${esc(r[6])}" target="_blank" rel="noopener">${esc(r[6])}</a>`;
    });
    c2ready = true;
  }
  function c2() {
    const d = D().cs2, by = $("c2-color").value, flt = $("c2-filter").value, find = $("c2-find").value.trim().toLowerCase();
    const keep = d.pts.map((p, i) => i).filter(i => flt === "all" || String(d.pts[i][2]) === flt);
    const groups = by === "cluster" ? Object.keys(d.labels).map(Number) : [...new Set(d.pts.map(p => p[3]))].sort();
    const traces = groups.map((g, gi) => {
      const ids = keep.filter(i => (by === "cluster" ? d.pts[i][2] === g : d.pts[i][3] === g));
      return { x: ids.map(i => d.pts[i][0]), y: ids.map(i => d.pts[i][1]), customdata: ids, mode: "markers", type: "scattergl",
        name: by === "cluster" ? `${g}: ${d.labels[g].split(", ").slice(0, 3).join(", ")}` : g,
        marker: { color: PAL[gi % PAL.length], size: 6, opacity: find ? 0.15 : 0.75 },
        text: ids.map(i => `${esc(d.pts[i][5])}<br>${d.pts[i][4]} · ${esc(d.pts[i][3])} · cluster ${d.pts[i][2]}`),
        hovertemplate: "%{text}<extra></extra>" };
    });
    let nfound = 0;
    if (find) {
      const ids = keep.filter(i => d.pts[i][5].toLowerCase().includes(find));
      nfound = ids.length;
      traces.push({ x: ids.map(i => d.pts[i][0]), y: ids.map(i => d.pts[i][1]), customdata: ids, mode: "markers", type: "scattergl",
        name: `title contains "${find}"`, marker: { color: C.red, size: 10, line: { color: "#fff", width: 1 } },
        text: ids.map(i => `${esc(d.pts[i][5])}<br>${d.pts[i][4]}`), hovertemplate: "%{text}<extra></extra>" });
    }
    $("c2-count").textContent = find ? `${nfound} title(s) match` : `${keep.length} abstracts shown`;
    Plotly.react("c2", traces, Object.assign({}, BASE, { height: 520, title: { text: `${d.map_method} map of 960 abstracts (bge embeddings)`, font: { size: 13 } },
      xaxis: { title: `${d.map_method} 1`, zeroline: false, showticklabels: false }, yaxis: { title: `${d.map_method} 2`, zeroline: false, showticklabels: false },
      legend: { font: { size: 10.5 }, itemsizing: "constant" }, margin: { l: 40, r: 10, t: 40, b: 40 } }), CFG);
  }

  // ---------------------------------------------------------------- C3 RAG viewer
  const FLAGCLS = { "supported": "f-supported", "weak support": "f-weak", "no citation": "f-none", "cites a source that does not exist": "f-none" };
  function answerHTML(text, faith) {
    if (!faith || !faith.length) return `<div class="ans">${esc(text).replace(/\n/g, "<br>")}</div>`;
    const parts = faith.map(f => `<span class="sent ${FLAGCLS[f.flag] || ""}" title="${esc(f.flag)} · support ${f.support}">`
      + esc(f.sentence).replace(/\[(\d+)\]/g, '<span class="cite">[$1]</span>') + "</span>");
    return `<div class="ans">${parts.join("<br>")}</div>`;
  }
  function flagTable(faith) {
    if (!faith || !faith.length) return "";
    const rows = faith.map((f, i) => `<tr><td>${i + 1}</td><td>${esc(f.flag)}</td><td>${f.cited.length ? f.cited.map(n => "[" + n + "]").join(" ") : "none"}</td>`
      + `<td>${f.support.toFixed(2)}</td><td>[${f.best_matching_source}]</td></tr>`).join("");
    return `<table class="plain"><thead><tr><th>sentence</th><th>flag</th><th>cited</th><th>word support</th><th>best-matching source</th></tr></thead><tbody>${rows}</tbody></table>`;
  }
  const LEGEND = '<div class="legend-row"><span class="f-supported">supported</span><span class="f-weak">weak support</span>'
    + '<span class="f-none">no citation / missing source</span> (hover a sentence for its flag)</div>';
  function c3init() {
    const d = D().cs3; if (!d || !$("c3-q")) return;
    d.questions.forEach((q, i) => { const o = document.createElement("option"); o.value = i; o.textContent = `${i + 1}. ${q.question}`; $("c3-q").appendChild(o); });
    $("c3-q").addEventListener("change", c3); c3();
  }
  function c3() {
    const d = D().cs3, q = d.questions[+$("c3-q").value];
    const best = q.sources[0].score, ok = best >= d.threshold;
    const src = q.sources.map(s => `<tr><td>[${s.n}]</td><td class="nowrap"><span class="scorebar" style="width:${Math.max(4, Math.round(160 * (s.score - 0.4) / 0.5))}px"></span>${s.score.toFixed(3)}</td>`
      + `<td><a href="${esc(s.doi)}" target="_blank" rel="noopener">${esc(s.title)}</a></td><td>${s.year}</td></tr>`).join("");
    let html = `<h3>Retrieved sources (bge cosine similarity)</h3><table class="plain wide"><thead><tr><th>#</th><th>score</th><th>title (DOI link)</th><th>year</th></tr></thead><tbody>${src}</tbody></table>`
      + `<p>Best score <b>${best.toFixed(3)}</b> vs threshold ${d.threshold.toFixed(2)}: <span class="verdict ${ok ? "ok" : "no"}">${ok ? "ANSWER" : "REFUSE"}</span></p>`;
    if (ok) {
      html += `<div class="grid2"><div><h3>RAG answer (${esc(d.model)}, greedy)</h3>${LEGEND}${answerHTML(q.answer, q.faith)}${flagTable(q.faith)}</div>`
        + `<div><h3>Same model, no retrieval</h3>${LEGEND}${answerHTML(q.closed, q.closed_faith)}${flagTable(q.closed_faith)}</div></div>`;
      if (d.kannada && d.kannada.length && +$("c3-q").value === 1) {
        html += `<h3>The RAG answer in Kannada (NLLB-200, not checked by a Kannada speaker)</h3><table class="plain wide"><thead><tr><th>English sentence</th><th>Kannada (machine translation)</th></tr></thead><tbody>`
          + d.kannada.map(([en, kn]) => `<tr><td>${esc(en)}</td><td class="kn">${esc(kn)}</td></tr>`).join("") + "</tbody></table>";
      }
    } else {
      html += `<div class="grid2"><div><h3>System reply (refusal rule)</h3><div class="ans">${esc(q.answer)}</div>`
        + `<h3>Same model, no retrieval</h3><div class="ans">${esc(q.closed)}</div></div>`
        + `<div><h3>If the refusal rule were switched off</h3>${LEGEND}${answerHTML(q.forced, q.forced_faith)}${flagTable(q.forced_faith)}`
        + `<div class="box warn"><div class="box-title">Why refuse</div>The sources share words with the question (tomato, market) but none gives a price for Kolar today. `
        + `Whatever the model writes from them is beside the point or invented.</div></div></div>`;
    }
    $("c3-body").innerHTML = html;
  }

  // ---------------------------------------------------------------- self-test for common/test_page.py
  window.PAGE_SELFTEST = function () {
    const out = fails.slice(), d = D();
    if (!d.cs1 || !d.cs2 || !d.cs3) out.push("S3_DATA incomplete");
    else {
      const best = d.cs1.models.find(m => m.name === d.cs1.best), t = atTau(best, d.cs1.tau);
      const k = d.k1;
      if (Math.abs(t.cov - k.cov_best) > 0.6) out.push(`C1 coverage ${t.cov} differs from notebook ${k.cov_best}`);
      if (Math.abs(t.acc - k.acc_routed) > 0.06) out.push(`C1 accuracy ${t.acc} differs from notebook ${k.acc_routed}`);
      if (d.cs2.pts.length !== 960) out.push("C2 needs 960 points");
      if (!$("c3-body") || !$("c3-body").querySelector(".ans")) out.push("C3 did not render");
    }
    return out;
  };

  document.addEventListener("DOMContentLoaded", () => {
    if (!window.Plotly) return;
    for (const f of [c1init, c2init, c3init]) {
      try { f(); } catch (e) { fails.push(`${f.name}: ${e.message}`); console.error(e); }
    }
    void c2ready;
  });
})();
