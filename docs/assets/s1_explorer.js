/* Session 1 · Part C: interactive explorers for text mining (no Python needed), plus the two data charts in Part A.
   window.S1_DATA (docs/assets/s1_data.js) is written by scripts/s1_make_data.py from the course data and the executed notebook. */
(function () {
  "use strict";
  const CFG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] };
  const BASE = { margin: { l: 60, r: 20, t: 40, b: 50 }, font: { family: "Segoe UI, system-ui, sans-serif", size: 12 },
    paper_bgcolor: "#fff", plot_bgcolor: "#fff", hovermode: "closest" };
  const C = { navy: "#0F1D26", lime: "#8DB32A", blue: "#1F5C8B", rust: "#C0632B", teal: "#1F7A6E", grey: "#8a979e", red: "#B03A2E", purple: "#6A4C93", gold: "#D4A017" };
  const LINE_COLS = [C.blue, C.rust, C.teal, C.purple, C.gold, C.navy, C.red, C.lime, C.grey, "#5D6D75"];
  const $ = id => document.getElementById(id);
  const D = () => window.S1_DATA || {};
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const NEG = new Set(["not", "no", "nor", "never", "without", "cannot", "none", "neither"]);
  let STOP = null;
  const stopSet = () => STOP || (STOP = new Set(D().stop || []));

  // ---------------------------------------------------------------- shared text helpers
  /* SIMPLIFIED suffix stemmer for teaching (NOT the Porter stemmer used in the notebook): a few ordered rules,
     applied once, only if at least 3 letters remain. It produces non-words too, which is the point. */
  const STEM_RULES = [["ational", "ate"], ["ization", "ize"], ["ation", "ate"], ["ments", ""], ["ment", ""], ["ness", ""],
    ["ing", ""], ["edly", ""], ["ed", ""], ["ies", "y"], ["sses", "ss"], ["s", ""]];
  function simpleStem(w) {
    if (!/^[a-z]+$/.test(w)) return w;                   // leave numbers and other scripts alone
    for (const [suf, rep] of STEM_RULES) {
      if (!w.endsWith(suf)) continue;
      const base = w.slice(0, w.length - suf.length);
      if (base.length < 3) return w;
      if ((suf === "ing" || suf === "ed" || suf === "edly") && !/[aeiouy]/.test(base)) return w;
      if (suf === "s" && /(ss|us|is)$/.test(w)) return w;
      return base + rep;
    }
    return w;
  }
  // tokens as in scikit-learn's default (runs of 2+ word characters), but Unicode-aware: vowel signs count as letters
  const tokens2 = s => (s.toLowerCase().match(/[\p{L}\p{M}\p{N}_]{2,}/gu) || []);

  // ---------------------------------------------------------------- C1 cleaning ladder
  const CL_STEPS = [["cl-lower", "lower-case"], ["cl-punct", "remove punctuation"], ["cl-num", "remove numbers"],
    ["cl-stop", "remove stop words"], ["cl-stem", "stem (simplified)"]];
  function ladder(text, opt) {
    const steps = [];
    let s = text;
    if (opt.nfc) s = s.normalize("NFC");
    if (opt.ascii) s = s.replace(/[^a-zA-Z0-9\s]/g, "");
    let t = s.split(/\s+/).filter(Boolean);
    steps.push(["split on spaces" + (opt.ascii ? " (after ASCII-only filter)" : ""), t]);
    if (opt.lower) { t = t.map(x => x.toLowerCase()); steps.push(["lower-case", t]); }
    if (opt.punct) { t = t.join(" ").replace(/\p{P}/gu, " ").split(/\s+/).filter(Boolean); steps.push(["remove punctuation", t]); }
    if (opt.num) { t = t.filter(x => !/^\p{Nd}+$/u.test(x)); steps.push(["remove numbers", t]); }
    if (opt.stop) { const S = stopSet(); t = t.filter(x => !S.has(x) || (opt.keepneg && NEG.has(x))); steps.push(["remove stop words" + (opt.keepneg ? " (negations kept)" : ""), t]); }
    if (opt.stem) { t = t.map(simpleStem); steps.push(["stem (simplified)", t]); }
    return steps;
  }
  function clOpts() {
    return { nfc: $("cl-nfc").checked, ascii: $("cl-ascii").checked, lower: $("cl-lower").checked, punct: $("cl-punct").checked,
      num: $("cl-num").checked, stop: $("cl-stop").checked, keepneg: $("cl-keepneg").checked, stem: $("cl-stem").checked };
  }
  function vocabStats(opt) {      // vocabulary and tokens over all 704 messages, after every enabled step
    const qs = (D().queries || []).map(r => r[0]);
    let out = null;
    qs.forEach(q => {
      const st = ladder(q, opt);
      if (!out) out = st.map(s => ({ name: s[0], vocab: new Set(), tokens: 0 }));
      st.forEach((s, i) => { s[1].forEach(w => out[i].vocab.add(w)); out[i].tokens += s[1].length; });
    });
    return (out || []).map(o => ({ name: o.name, vocab: o.vocab.size, tokens: o.tokens }));
  }
  function c1() {
    const opt = clOpts();
    const text = $("cl-text").value;
    const st = ladder(text, opt);
    const fmt = t => t.length ? t.map(w => NEG.has(w) ? `<b class="neg">${esc(w)}</b>` : esc(w)).join(" <span class=\"sep\">|</span> ") : "<i>(nothing left)</i>";
    let html = '<table class="plain wide s1-ladder"><thead><tr><th>step</th><th>tokens of this message</th><th>n</th></tr></thead><tbody>';
    st.forEach(([name, t]) => { html += `<tr><td>${esc(name)}</td><td class="toks">${fmt(t)}</td><td>${t.length}</td></tr>`; });
    html += "</tbody></table>";
    $("cl-out").innerHTML = html;
    const vs = vocabStats(opt);
    let v = '<table class="plain s1-vocab"><thead><tr><th>after step</th><th>vocabulary (distinct words)</th><th>tokens</th></tr></thead><tbody>';
    vs.forEach(r => { v += `<tr><td>${esc(r.name)}</td><td>${r.vocab.toLocaleString("en")}</td><td>${r.tokens.toLocaleString("en")}</td></tr>`; });
    v += "</tbody></table>";
    $("cl-vocab").innerHTML = v;
    const words = text.toLowerCase().split(/[^\p{L}\p{M}]+/u);
    const negIn = words.filter(w => NEG.has(w));
    const last = st[st.length - 1][1];
    const notes = [];
    if (negIn.length && !negIn.some(w => last.includes(w))) notes.push(`<b>Negation lost:</b> "${esc(negIn.join(", "))}" was removed, so the meaning may have flipped. Tick "keep negations".`);
    if (/[ಀ-೿]/.test(text) && last.length === 0) notes.push("<b>Kannada destroyed:</b> the ASCII-only filter deleted every Kannada letter. Untick it.");
    if (/[ಀ-೿]/.test(text) && last.length > 0) {
      const nfd = text.normalize("NFD"), nfc = text.normalize("NFC");
      notes.push(`Kannada kept. Stored decomposed (NFD) this text has ${nfd.length} code points, composed (NFC) ${nfc.length}: the same-looking word can be two different strings unless you normalise.`);
    }
    if (/\d+:\d+:\d+/.test(text) && opt.num && opt.punct) notes.push("<b>Fertilizer grade lost:</b> 19:19:19 became three numbers, then nothing.");
    $("cl-notes").innerHTML = notes.length ? notes.map(n => `<div>${n}</div>`).join("") : "Change the steps or edit the message: the table and the vocabulary counter update at once.";
  }
  function c1init() {
    const sel = $("cl-pick");
    (D().samples || []).forEach((s, i) => { const o = document.createElement("option"); o.value = i; o.textContent = s; sel.appendChild(o); });
    sel.addEventListener("change", () => { $("cl-text").value = D().samples[+sel.value]; c1(); });
    $("cl-text").value = (D().samples || [""])[0];
    ["cl-nfc", "cl-ascii", "cl-keepneg"].concat(CL_STEPS.map(s => s[0])).forEach(id => $(id).addEventListener("change", c1));
    $("cl-text").addEventListener("input", c1);
    c1();
  }

  // ---------------------------------------------------------------- C2 bag of words / TF-IDF matrix builder
  function bow(docs, mode) {
    const toks = docs.map(tokens2);
    const vocab = [...new Set(toks.flat())].sort();
    const idx = new Map(vocab.map((w, i) => [w, i]));
    const counts = toks.map(t => { const r = new Array(vocab.length).fill(0); t.forEach(w => r[idx.get(w)]++); return r; });
    const n = docs.length;
    const df = vocab.map((_, j) => counts.filter(r => r[j] > 0).length);
    const idf = df.map(d => Math.log((1 + n) / (1 + d)) + 1);
    let M;
    if (mode === "binary") M = counts.map(r => r.map(c => (c > 0 ? 1 : 0)));
    else if (mode === "count") M = counts;
    else if (mode === "tf") M = counts.map(r => { const s = r.reduce((a, b) => a + b, 0) || 1; return r.map(c => c / s); });
    else M = counts.map(r => { const w = r.map((c, j) => c * idf[j]); const nrm = Math.sqrt(w.reduce((a, b) => a + b * b, 0)) || 1; return w.map(x => x / nrm); });
    return { vocab, counts, df, idf, M };
  }
  function c2docs() { return [1, 2, 3, 4, 5].map(i => $("tf-" + i).value.trim()).filter(Boolean); }
  function c2() {
    const mode = document.querySelector('input[name="tf-mode"]:checked').value;
    const docs = c2docs();
    if (!docs.length) { $("tf-out").innerHTML = "<p>Type at least one sentence.</p>"; return; }
    const r = bow(docs, mode);
    const mx = Math.max(1e-9, ...r.M.flat());
    const f = v => (mode === "binary" || mode === "count") ? String(v) : v.toFixed(3);
    let h = '<div class="table-wrap"><table class="s1-mat"><thead><tr><th></th>' + r.vocab.map(w => `<th>${esc(w)}</th>`).join("") + "</tr></thead><tbody>";
    r.M.forEach((row, i) => {
      h += `<tr><th>d${i + 1}</th>` + row.map(v => `<td style="background:rgba(31,122,110,${(0.38 * v / mx).toFixed(3)})">${v ? f(v) : "·"}</td>`).join("") + "</tr>";
    });
    h += '<tr class="aux"><th>df</th>' + r.df.map(d => `<td>${d}</td>`).join("") + "</tr>";
    if (mode === "tfidf") h += '<tr class="aux"><th>idf</th>' + r.idf.map(d => `<td>${d.toFixed(3)}</td>`).join("") + "</tr>";
    h += "</tbody></table></div>";
    if (mode === "tfidf" && docs.length > 1) {
      h += '<p class="small"><b>Cosine similarity between the sentences</b> (rows have length 1, so cosine = dot product):</p><div class="table-wrap"><table class="s1-mat"><thead><tr><th></th>' +
        docs.map((_, i) => `<th>d${i + 1}</th>`).join("") + "</tr></thead><tbody>";
      r.M.forEach((a, i) => { h += `<tr><th>d${i + 1}</th>` + r.M.map(b => `<td>${a.reduce((s, x, k) => s + x * b[k], 0).toFixed(3)}</td>`).join("") + "</tr>"; });
      h += "</tbody></table></div>";
    }
    $("tf-out").innerHTML = h;
    const expl = { binary: "1 if the word occurs in the sentence, else 0.", count: "How many times the word occurs (the bag of words).",
      tf: "Count divided by the number of words in the sentence (term frequency).",
      tfidf: "count × idf, with idf = ln((1 + n)/(1 + df)) + 1, then each row divided by its length: scikit-learn's TfidfVectorizer defaults." };
    $("tf-stats").innerHTML = `${docs.length} sentences, ${r.vocab.length} distinct terms. <b>${mode === "tfidf" ? "TF-IDF" : mode}</b>: ${expl[mode]}`;
  }
  function c2init() {
    const docs = (D().tiny || {}).docs || [];
    [1, 2, 3, 4, 5].forEach(i => { $("tf-" + i).value = docs[i - 1] || ""; $("tf-" + i).addEventListener("input", c2); });
    document.querySelectorAll('input[name="tf-mode"]').forEach(x => x.addEventListener("change", c2));
    $("tf-reset").addEventListener("click", () => { [1, 2, 3, 4, 5].forEach(i => { $("tf-" + i).value = docs[i - 1] || ""; }); c2(); });
    c2();
  }

  // ---------------------------------------------------------------- C3 n-gram slider
  function ngrams(t, n) { const out = []; for (let i = 0; i + n <= t.length; i++) out.push(t.slice(i, i + n).join(" ")); return out; }
  function c3() {
    const n = +$("ng-n").value; $("ng-n-val").textContent = n;
    const drop = $("ng-stop").checked, S = stopSet();
    const prep = s => { const t = tokens2(s); return drop ? t.filter(w => !S.has(w)) : t; };
    const t = prep($("ng-text").value);
    const g = ngrams(t, n);
    $("ng-out").innerHTML = g.length ? g.map(x => x.split(" ").some(w => NEG.has(w)) ? `<span class="ng neg">${esc(x)}</span>` : `<span class="ng">${esc(x)}</span>`).join("")
      : "<i>(no n-grams: the sentence has fewer than n tokens)</i>";
    const all = new Map();
    (D().queries || []).forEach(r => ngrams(prep(r[0]), n).forEach(x => all.set(x, (all.get(x) || 0) + 1)));
    const once = [...all.values()].filter(v => v === 1).length;
    $("ng-stats").innerHTML = `This sentence: ${t.length} tokens → ${g.length} ${n}-grams (${t.length} − ${n} + 1). ` +
      `Over all 704 farmer messages: <b>${all.size.toLocaleString("en")}</b> distinct ${n}-grams, ${(100 * once / Math.max(1, all.size)).toFixed(1)} % of them seen only once. ` +
      (drop ? "Stop words were removed <i>before</i> forming n-grams (as scikit-learn does): 'not' is gone and new, never-adjacent pairs appear." : "");
  }
  function c3init() {
    $("ng-n").addEventListener("input", c3); $("ng-stop").addEventListener("change", c3); $("ng-text").addEventListener("input", c3);
    c3();
  }

  // ---------------------------------------------------------------- C4 topic terms and keyword trends
  function c4a() {
    const tt = D().topterms || {}, tp = $("tt-topic").value, rows = (tt[tp] || []).slice().reverse();
    Plotly.react("c4a", [{ type: "bar", orientation: "h", x: rows.map(r => r[1]), y: rows.map(r => r[0]), marker: { color: C.blue },
      hovertemplate: "%{y}: mean TF-IDF %{x:.4f}<extra></extra>" }],
      Object.assign({}, BASE, { title: { text: `Top TF-IDF terms: abstracts found by "${tp}"`, font: { size: 14 } },
        margin: { l: 150, r: 20, t: 40, b: 50 }, xaxis: { title: { text: "mean TF-IDF weight in this topic" }, gridcolor: "#eee" }, yaxis: { automargin: true } }), CFG);
  }
  function c4b() {
    const tr = D().trend || {}, yrs = tr.years || [];
    const chosen = [...document.querySelectorAll('#tt-kw input:checked')].map(x => x.value);
    const traces = [{ type: "bar", x: yrs, y: tr.n, yaxis: "y", name: "abstracts per year", marker: { color: "#e3e7df" }, opacity: 0.8,
      hovertemplate: "%{x}: %{y} abstracts<extra></extra>" }];
    chosen.forEach((w, i) => traces.push({ x: yrs, y: tr.kw[w], mode: "lines+markers", name: `"${w}"`, line: { color: LINE_COLS[i % LINE_COLS.length], width: 2.5 },
      marker: { size: 6 }, yaxis: "y2", hovertemplate: `"${w}" %{x}: %{y:.1f} % of abstracts<extra></extra>` }));
    Plotly.react("c4b", traces, Object.assign({}, BASE, { title: { text: "Share of abstracts (title + abstract) mentioning a term", font: { size: 14 } },
      xaxis: { title: { text: "publication year" }, dtick: 1, gridcolor: "#eee" }, yaxis: { title: { text: "abstracts per year (grey bars)" }, side: "right", showgrid: false, rangemode: "tozero" },
      yaxis2: { title: { text: "% of that year's abstracts" }, overlaying: "y", side: "left", rangemode: "tozero", gridcolor: "#eee" },
      legend: { orientation: "h", y: -0.25 }, margin: { l: 60, r: 60, t: 40, b: 90 } }), CFG);
  }
  function c4init() {
    const tt = D().topterms || {}, sel = $("tt-topic");
    Object.keys(tt).forEach(tp => { const o = document.createElement("option"); o.value = o.textContent = tp; sel.appendChild(o); });
    sel.addEventListener("change", c4a);
    const kw = Object.keys((D().trend || {}).kw || {}), box = $("tt-kw");
    kw.forEach((w, i) => {
      const l = document.createElement("label");
      l.innerHTML = `<input type="checkbox" value="${esc(w)}" ${i < 2 ? "checked" : ""}> ${esc(w === "sustainab" ? "sustainab(le, ility)" : w)}`;
      box.appendChild(l);
    });
    box.addEventListener("change", c4b);
    const nmf = D().nmf || {};
    $("tt-nmf").innerHTML = Object.keys(nmf).map(k => `<tr><td>NMF topic ${k}</td><td>${nmf[k].map(esc).join(", ")}</td></tr>`).join("");
    c4a(); c4b();
  }

  // ---------------------------------------------------------------- Part A charts: Zipf and coverage-accuracy
  function theoryCharts() {
    const z = D().zipf;
    if (z && $("th-zipf")) {
      const k = D().k || {};
      Plotly.react("th-zipf", [{ x: z.rank, y: z.freq, mode: "markers", name: "words (every ~1 in 100 ranks shown)", marker: { color: C.blue, size: 5 },
        hovertemplate: "rank %{x}: %{y} occurrences<extra></extra>" },
      { x: [1, z.rank[z.rank.length - 1]], y: [z.freq[0], z.freq[0] / z.rank[z.rank.length - 1]], mode: "lines", name: "slope −1 (Zipf)", line: { color: C.rust, dash: "dot" } }],
      Object.assign({}, BASE, { title: { text: `Zipf's law in 960 abstracts (fitted slope ${k.zipf_slope})`, font: { size: 14 } },
        xaxis: { type: "log", title: { text: "rank of the word (log scale)" }, gridcolor: "#eee" }, yaxis: { type: "log", title: { text: "occurrences (log scale)" }, gridcolor: "#eee" },
        legend: { x: 0.55, y: 0.95 } }), CFG);
    }
    const cv = D().cov;
    if (cv && $("th-cov")) {
      const tr = (a, name, col, lab) => ({ x: a.map(r => r[1]), y: a.map(r => r[2]), customdata: a.map(r => r[0]),
        text: a.map(r => [0, 0.3, 0.4, 0.7].includes(r[0]) ? "τ = " + r[0] : ""), mode: lab ? "lines+markers+text" : "lines+markers",
        textposition: "top right", textfont: { size: 10, color: col }, name, line: { color: col, width: 2.5 }, marker: { size: 7 },
        hovertemplate: "τ = %{customdata}: %{x:.1f} % answered automatically, %{y:.1f} % of them right<extra></extra>" });
      Plotly.react("th-cov", [tr(cv.rnd, "A random split (leaky): all τ from 0 to 0.7 sit in the top-right corner", C.rust, false), tr(cv.tpl, "B unseen phrasing (honest)", C.blue, true)],
        Object.assign({}, BASE, { title: { text: "Answer automatically only above a confidence τ", font: { size: 14 } },
          xaxis: { title: { text: "messages answered automatically (%)" }, range: [-5, 108], gridcolor: "#eee" },
          yaxis: { title: { text: "accuracy of those answers (%)" }, range: [35, 104], gridcolor: "#eee" }, legend: { orientation: "h", y: -0.3 },
          margin: { l: 60, r: 20, t: 40, b: 100 } }), CFG);
    }
  }

  // ---------------------------------------------------------------- self-test (common/test_page.py calls it)
  window.PAGE_SELFTEST = function () {
    const fails = [], d = D();
    if (!d.tiny) return ["S1_DATA missing"];
    for (const mode of ["binary", "count", "tf", "tfidf"]) {
      const r = bow(d.tiny.docs, mode);
      if (r.vocab.join("|") !== d.tiny.terms.join("|")) fails.push("explorer C2 vocabulary differs from scikit-learn");
      let diff = 0; r.M.forEach((row, i) => row.forEach((v, j) => { diff = Math.max(diff, Math.abs(v - d.tiny[mode][i][j])); }));
      if (diff > 1e-9) fails.push(`explorer C2 ${mode} differs from scikit-learn by ${diff}`);
    }
    if (d.tiny.idf.some((v, j) => Math.abs(v - bow(d.tiny.docs, "tfidf").idf[j]) > 1e-9)) fails.push("explorer C2 idf differs from scikit-learn");
    if (d.ladder) {       // cleaning-ladder vocabulary (Python steps 0-4) must equal the notebook's
      const opt = { nfc: false, ascii: false, lower: true, punct: true, num: true, stop: true, keepneg: false, stem: false };
      const js = vocabStats(opt).map(r => r.vocab), py = d.ladder.slice(0, 5).map(r => r.vocabulary);
      if (js.join(",") !== py.join(",")) fails.push(`explorer C1 vocabulary ${js} differs from the notebook ${py}`);
    }
    return fails;
  };

  document.addEventListener("DOMContentLoaded", () => {
    if (!window.S1_DATA) return;
    if ($("cl-text")) c1init();
    if ($("tf-1")) c2init();
    if ($("ng-text")) c3init();
    if ($("c4a")) c4init();
    theoryCharts();
  });
})();
