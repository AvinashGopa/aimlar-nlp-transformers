/* Story page widgets ("From a farmer's question to a Transformer").
   All numbers come from window.STORY_DATA (written by scripts/story_precompute.py). Plain SVG, no libraries. */
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const OK = {};                       // widget name -> true when rendered
  const C = { navy: "#0F1D26", teal: "#1F7A6E", blue: "#1F5C8B", rust: "#C0632B", grey: "#5D6D75", line: "#DDE3D6", lime: "#C6E84B", cream: "#F3F5EF" };

  function el(tag, attrs, parent, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function svg(host, w, h, cls) {
    host.innerHTML = "";
    return el("svg", { viewBox: `0 0 ${w} ${h}`, class: cls || "sw-svg", role: "img" }, host);
  }
  const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const show = s => esc(s).replace(/ /g, "&#9251;").replace(/\n/g, "&#8629;");   // visible space / newline
  function mix(a, b, t) {               // hex colours a -> b
    const pa = [1, 3, 5].map(i => parseInt(a.slice(i, i + 2), 16)), pb = [1, 3, 5].map(i => parseInt(b.slice(i, i + 2), 16));
    return "rgb(" + pa.map((v, i) => Math.round(v + (pb[i] - v) * t)).join(",") + ")";
  }
  const seq = (t, to) => mix("#FFFFFF", to || C.blue, Math.max(0, Math.min(1, t)));
  const div = (v, m) => v >= 0 ? mix("#FFFFFF", C.rust, Math.min(1, v / m)) : mix("#FFFFFF", C.blue, Math.min(1, -v / m));
  const fmt = (v, d) => Number(v).toFixed(d === undefined ? 3 : d);
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => [...(r || document).querySelectorAll(s)];
  // chart width in SVG units: narrower on phones so that text stays readable
  const CW = w => Math.round(Math.min(w, Math.max(360, (window.innerWidth || w) - 30)));

  let SD, K;

  /* ------------------------------------------------------------ lens tabs */
  function lenses() {
    $$(".station").forEach(st => {
      const tabs = $$(".lens-tabs button", st);
      tabs.forEach(b => b.addEventListener("click", () => setLens(st, b.dataset.lens)));
    });
    $$("[data-all-lens]").forEach(b => b.addEventListener("click", () => {
      $$(".station").forEach(st => setLens(st, b.dataset.allLens));
      $$("[data-all-lens]").forEach(x => x.classList.toggle("on", x === b));
    }));
    OK.lenses = $$(".station").length === 10 && $$(".station .lens").length === 30;
  }
  function setLens(st, lens) {
    $$(".lens-tabs button", st).forEach(x => { x.classList.toggle("on", x.dataset.lens === lens); x.setAttribute("aria-selected", x.dataset.lens === lens); });
    $$(".lens", st).forEach(x => { x.hidden = !(lens === "all" || x.dataset.lens === lens); });
  }

  /* ------------------------------------------------------------ era timeline */
  function timeline() {
    const host = $("#timeline"); if (!host) return;
    const btns = $$(".tl-era", host), panels = $$(".tl-panel", host);
    function pick(i) {
      btns.forEach((b, j) => { b.classList.toggle("on", i === j); b.setAttribute("aria-selected", i === j); });
      panels.forEach((p, j) => { p.hidden = i !== j; });
      $(".tl-count", host).textContent = `Era ${i + 1} of ${btns.length}`;
    }
    btns.forEach((b, i) => b.addEventListener("click", () => pick(i)));
    $(".tl-prev", host).addEventListener("click", () => pick(Math.max(0, btns.findIndex(b => b.classList.contains("on")) - 1)));
    $(".tl-next", host).addEventListener("click", () => pick(Math.min(btns.length - 1, btns.findIndex(b => b.classList.contains("on")) + 1)));
    pick(0);
    OK.timeline = btns.length >= 8 && btns.length === panels.length;
  }

  /* ------------------------------------------------------------ station 1: token views + live tokenizer */
  function tokens() {
    const host = $("#tok-views"); if (!host) return;
    const radios = $$("input[name=tokview]", host);
    const views = $$(".tokview", host);
    function pick(v) { views.forEach(x => { x.hidden = x.dataset.view !== v; }); }
    radios.forEach(r => r.addEventListener("change", () => pick(r.value)));
    pick("db-en");
    OK.tokens = views.length === 4 && $$(".tokview .tk", host).length > 30;
    const go = $("#live-tok-go"), inp = $("#live-tok-in"), out = $("#live-tok-out");
    if (!go) return;
    let tokz = null;
    async function run() {
      out.innerHTML = '<span class="muted">Loading the DistilBERT tokenizer from the internet (first time only, about 0.7 MB)…</span>';
      try {
        if (!tokz) {
          const mod = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2");
          mod.env.allowLocalModels = false;
          tokz = await mod.AutoTokenizer.from_pretrained("Xenova/distilbert-base-uncased");
        }
        const text = inp.value.trim() || inp.placeholder;
        const ids = Array.from(tokz.encode(text)).map(Number);
        const pieces = ids.map(i => tokz.decode([i], { skip_special_tokens: false }));
        const raw = tokz.model && tokz.model.convert_ids_to_tokens ? tokz.model.convert_ids_to_tokens(ids) : pieces;
        out.innerHTML = `<div class="tkrow">${ids.map((id, i) => `<span class="tk${raw[i] === "[UNK]" ? " unk" : ""}">${esc(raw[i])}<small>${id}</small></span>`).join("")}</div>
          <p class="small">${ids.length} tokens (including [CLS] and [SEP]); ${raw.filter(t => String(t).startsWith("##")).length} are word pieces starting with ##; ${raw.filter(t => t === "[UNK]").length} unknown ([UNK]).</p>`;
        window.__liveTok = { ok: true, n: ids.length, tokens: raw };
      } catch (e) {
        out.innerHTML = '<span class="muted">The live tokenizer could not be loaded (it needs an internet connection). The precomputed examples above show the real outputs.</span>';
        window.__liveTok = { ok: false, err: String(e) };
      }
    }
    go.addEventListener("click", run);
    inp.addEventListener("keydown", e => { if (e.key === "Enter") run(); });
  }

  /* ------------------------------------------------------------ station 2: embedding strip + cosine matrix */
  function strip() {
    const host = $("#emb-strip"); if (!host) return;
    const S = SD.strip, n = S.rows.length, d = S.dims, cw = 19, ch = 19, L = 70, T = 26;
    const W = L + d * cw + 10, H = T + n * ch + 34;
    const s = svg(host, W, H);
    let m = 0; S.rows.forEach(r => r.forEach(v => { m = Math.max(m, Math.abs(v)); }));
    for (let j = 0; j < d; j += 4) el("text", { x: L + j * cw + cw / 2, y: T - 8, class: "sw-ax", "text-anchor": "middle" }, s, j + 1);
    S.rows.forEach((row, i) => {
      el("text", { x: L - 6, y: T + i * ch + ch * 0.7, class: "sw-tok", "text-anchor": "end" }, s, S.tokens[i]);
      row.forEach((v, j) => {
        const r = el("rect", { x: L + j * cw, y: T + i * ch, width: cw - 1, height: ch - 1, fill: div(v, m), class: "cell" }, s);
        el("title", {}, r, `${S.tokens[i]} · dimension ${j + 1}: ${fmt(v, 3)}`);
      });
    });
    const ly = T + n * ch + 14;
    el("text", { x: L, y: ly + 10, class: "sw-ax" }, s, `blue = negative · white = 0 · rust = positive (largest |value| shown: ${fmt(m, 3)}) · dimensions 1–${d} of 768`);
    OK.strip = $$("rect.cell", host).length === n * d;
  }
  function cosine() {
    const host = $("#emb-cos"); if (!host) return;
    const Cd = SD.cosine, n = Cd.words.length, c = 46, L = 72, T = 72;
    const s = svg(host, L + n * c + 10, T + n * c + 10);
    Cd.words.forEach((w, i) => {
      el("text", { x: L - 6, y: T + i * c + c * 0.6, class: "sw-tok", "text-anchor": "end" }, s, w);
      const t = el("text", { x: L + i * c + c * 0.55, y: T - 6, class: "sw-tok", transform: `rotate(-45 ${L + i * c + c * 0.55} ${T - 6})` }, s, w);
      t.setAttribute("text-anchor", "start");
    });
    Cd.m.forEach((row, i) => row.forEach((v, j) => {
      const g = el("g", { class: "cell" }, s);
      el("rect", { x: L + j * c, y: T + i * c, width: c - 1, height: c - 1, fill: i === j ? "#eef0ea" : seq((v - 0.15) / 0.55, C.teal) }, g);
      el("text", { x: L + j * c + c / 2, y: T + i * c + c * 0.62, "text-anchor": "middle", class: "sw-num", fill: v > 0.5 && i !== j ? "#fff" : C.navy }, g, i === j ? "1" : fmt(v, 2));
      el("title", {}, g, `cos(${Cd.words[i]}, ${Cd.words[j]}) = ${fmt(v, 3)}`);
    }));
    OK.cosine = $$("g.cell", host).length === n * n;
  }

  /* ------------------------------------------------------------ station 3: clock hands */
  function clocks() {
    const host = $("#pe-clocks"); if (!host) return;
    const d = 8, npos = 50, sl = $("#pe-pos"), out = $("#pe-val"), tbl = $("#pe-table");
    const freq = i => 1 / Math.pow(10000, (2 * i) / d);
    const W = 720, H = 210, R = 62;
    const s = svg(host, W, H);
    const hands = [];
    for (let i = 0; i < d / 2; i++) {
      const cx = 95 + i * 175, cy = 92;
      el("circle", { cx, cy, r: R, fill: "#fff", stroke: C.navy, "stroke-width": 1.5 }, s);
      for (let k = 0; k < 12; k++) {
        const a = k * Math.PI / 6;
        el("line", { x1: cx + Math.sin(a) * (R - 6), y1: cy - Math.cos(a) * (R - 6), x2: cx + Math.sin(a) * R, y2: cy - Math.cos(a) * R, stroke: C.grey, "stroke-width": 1 }, s);
      }
      const h = el("line", { x1: cx, y1: cy, x2: cx, y2: cy - R + 10, stroke: [C.rust, C.teal, C.blue, C.navy][i], "stroke-width": 4, "stroke-linecap": "round", class: "hand" }, s);
      el("circle", { cx, cy, r: 4, fill: C.navy }, s);
      el("text", { x: cx, y: cy + R + 20, "text-anchor": "middle", class: "sw-tok" }, s, `hand ${i + 1}: dims ${2 * i + 1}–${2 * i + 2}`);
      el("text", { x: cx, y: cy + R + 36, "text-anchor": "middle", class: "sw-ax" }, s, `turns ${fmt(freq(i), i ? 4 : 0)} rad per position`);
      hands.push({ h, cx, cy });
    }
    // heatmap of PE values for positions 0..49
    const hm = $("#pe-heat"), cw = 13, chh = 18, L = 64, T = 8;
    const s2 = svg(hm, L + npos * cw + 10, T + d * chh + 30);
    const pe = (p, j) => { const i = Math.floor(j / 2), a = p * freq(i); return j % 2 ? Math.cos(a) : Math.sin(a); };
    for (let j = 0; j < d; j++) {
      el("text", { x: L - 6, y: T + j * chh + chh * 0.7, class: "sw-ax", "text-anchor": "end" }, s2, `dim ${j + 1} ${j % 2 ? "cos" : "sin"}`);
      for (let p = 0; p < npos; p++) el("rect", { x: L + p * cw, y: T + j * chh, width: cw - 1, height: chh - 1, fill: div(pe(p, j), 1), class: "cell" }, s2);
    }
    for (let p = 0; p < npos; p += 10) el("text", { x: L + p * cw + cw / 2, y: T + d * chh + 14, class: "sw-ax", "text-anchor": "middle" }, s2, p);
    el("text", { x: L + npos * cw / 2, y: T + d * chh + 28, class: "sw-ax", "text-anchor": "middle" }, s2, "position in the sentence →");
    const mark = el("rect", { x: L, y: T - 2, width: cw - 1, height: d * chh + 2, fill: "none", stroke: C.navy, "stroke-width": 2 }, s2);
    function upd() {
      const p = +sl.value;
      out.textContent = p;
      hands.forEach(({ h, cx, cy }, i) => {
        const a = p * freq(i);           // angle in radians
        h.setAttribute("x2", cx + Math.sin(a) * (R - 10)); h.setAttribute("y2", cy - Math.cos(a) * (R - 10));
      });
      mark.setAttribute("x", L + p * cw);
      tbl.innerHTML = "<tr><th>dimension</th>" + [...Array(d).keys()].map(j => `<th>${j + 1}</th>`).join("") + "</tr><tr><th>PE(" + p + ")</th>" +
        [...Array(d).keys()].map(j => `<td>${fmt(pe(p, j), 3)}</td>`).join("") + "</tr>";
    }
    sl.addEventListener("input", upd); upd();
    OK.clocks = $$("line.hand", host).length === 4 && $$("rect.cell", hm).length === d * npos;
  }

  /* ------------------------------------------------------------ station 4: real attention */
  function attention() {
    const host = $("#att-heat"); if (!host) return;
    const A = SD.att, toks = A.tokens, n = toks.length, Ls = $("#att-layer"), Hs = $("#att-head"), info = $("#att-info");
    for (let l = 1; l <= A.w.length; l++) Ls.add(new Option(`layer ${l}`, l));
    Hs.add(new Option("average of the 12 heads", 0));
    for (let h = 1; h <= A.w[0].length; h++) Hs.add(new Option(`head ${h}`, h));
    const dflt = (host.dataset.default || "1,1").split(",");
    Ls.value = dflt[0]; Hs.value = dflt[1];
    let focus = toks.indexOf("spray");
    function mat() {
      const l = +Ls.value - 1, h = +Hs.value;
      if (h > 0) return A.w[l][h - 1];
      const heads = A.w[l], M = heads[0].map(r => r.map(() => 0));
      heads.forEach(H => H.forEach((r, i) => r.forEach((v, j) => { M[i][j] += v / heads.length; })));
      return M;
    }
    function draw() {
      const M = mat(), c = 30, L = 64, T = 64;
      const s = svg(host, L + n * c + 10, T + n * c + 12);
      toks.forEach((t, i) => {
        el("text", { x: L - 6, y: T + i * c + c * 0.65, class: "sw-tok" + (i === focus ? " foc" : ""), "text-anchor": "end" }, s, t);
        el("text", { x: L + i * c + c * 0.6, y: T - 6, class: "sw-tok", transform: `rotate(-50 ${L + i * c + c * 0.6} ${T - 6})` }, s, t);
      });
      M.forEach((row, i) => row.forEach((v, j) => {
        const r = el("rect", { x: L + j * c, y: T + i * c, width: c - 1, height: c - 1, fill: seq(v), class: "cell" }, s);
        el("title", {}, r, `${toks[i]} → ${toks[j]}: ${fmt(v, 3)}`);
        r.addEventListener("click", () => { focus = i; draw(); });
      }));
      el("rect", { x: L - 2, y: T + focus * c - 1, width: n * c + 2, height: c + 1, fill: "none", stroke: C.rust, "stroke-width": 2 }, s);
      arcs(M);
      const l = +Ls.value, h = +Hs.value;
      const row = M[focus].map((v, j) => [v, toks[j]]).sort((a, b) => b[0] - a[0]).slice(0, 3);
      let msg = `<b>${esc(toks[focus])}</b> looks most at: ${row.map(([v, t]) => `<b>${esc(t)}</b> ${fmt(v, 2)}`).join(" · ")}. `;
      if (h > 0) {
        const hd = SD.heads.find(x => x.layer === l && x.head === h);
        msg += `<br>Layer ${l}, head ${h}, averaged over all ${n} rows: to [SEP] ${fmt(hd.sep, 2)} · to [CLS] ${fmt(hd.cls, 2)} · to the previous token ${fmt(hd.prev, 2)} · to the next token ${fmt(hd.next, 2)} · to itself ${fmt(hd.self, 2)}. ` +
          `Label used on this page: <b>${hd.kind === "spread out" ? "spread out (no single pattern above 0.5)" : "mostly " + esc(hd.kind)}</b>.`;
      } else msg += `<br>Average of the 12 heads of layer ${l}.`;
      info.innerHTML = msg;
    }
    function arcs(M) {
      const ah = $("#att-arcs"), gap = 46, W = n * gap + 20, H = 170, base = 132;
      const s = svg(ah, W, H);
      const x = i => 10 + gap / 2 + i * gap;
      M[focus].forEach((v, j) => {
        if (v < 0.03) return;
        if (j === focus) { el("circle", { cx: x(j), cy: base - 22, r: 4 + 14 * v, fill: "none", stroke: C.rust, "stroke-width": 1 + 6 * v, opacity: 0.9 }, s); return; }
        const x1 = x(focus), x2 = x(j), hgt = Math.min(118, 18 + Math.abs(x2 - x1) * 0.42);
        el("path", { d: `M${x1},${base - 14} C${x1},${base - 14 - hgt} ${x2},${base - 14 - hgt} ${x2},${base - 14}`, fill: "none", stroke: C.rust, "stroke-width": 0.6 + 9 * v, opacity: 0.25 + 0.75 * v, class: "arc" }, s);
      });
      toks.forEach((t, i) => {
        const tx = el("text", { x: x(i), y: base + 6, "text-anchor": "middle", class: "sw-tok arc-tok" + (i === focus ? " foc" : "") }, s, t);
        tx.addEventListener("click", () => { focus = i; draw(); });
        el("text", { x: x(i), y: base + 24, "text-anchor": "middle", class: "sw-ax" }, s, fmt(M[focus][i], 2));
      });
      if (ah.scrollWidth > ah.clientWidth + 4) ah.scrollLeft = Math.max(0, x(focus) / W * ah.scrollWidth - ah.clientWidth / 2);
    }
    Ls.addEventListener("change", draw); Hs.addEventListener("change", draw);
    $$("[data-att-preset]").forEach(b => b.addEventListener("click", () => {
      const [l, h] = b.dataset.attPreset.split(",").map(Number); Ls.value = l; Hs.value = h; draw();
    }));
    draw();
    OK.attention = $$("#att-heat rect.cell").length === n * n && $$("#att-arcs text.arc-tok").length === n;
  }

  /* ------------------------------------------------------------ station 5: toy Q K V */
  function toy() {
    const host = $("#toy-steps"); if (!host) return;
    const T = SD.toy, w = T.words, sl = $("#toy-step"), body = $("#toy-body"), cap = $("#toy-cap");
    const mt = (M, rows, cols, title, opt) => {
      opt = opt || {};
      let h = `<table class="mtx"><caption>${title}</caption><tr><th></th>${cols.map(c => `<th>${esc(c)}</th>`).join("")}${opt.sum ? "<th>row sum</th>" : ""}</tr>`;
      M.forEach((r, i) => {
        h += `<tr><th>${esc(rows[i])}</th>${r.map((v, j) => `<td class="${opt.hi && opt.hi(i, j) ? "hi" : ""}" style="${opt.heat ? `background:${seq(v)};color:${v > 0.55 ? "#fff" : "inherit"}` : ""}">${Number.isInteger(v) ? v : fmt(v, opt.d || 3)}</td>`).join("")}${opt.sum ? `<td>${fmt(r.reduce((a, b) => a + b, 0), 3)}</td>` : ""}</tr>`;
      });
      return h + "</table>";
    };
    const dims = ["d1", "d2", "d3"];
    const steps = [
      () => [mt(T.X, w, dims, "X: 4 words × 3 numbers") + mt(T.WQ, dims, dims, "W<sub>Q</sub>") + mt(T.WK, dims, dims, "W<sub>K</sub>") + mt(T.WV, dims, dims, "W<sub>V</sub>"),
        "Start: each word is a row of 3 numbers (a tiny embedding). Three weight matrices, learned in training, turn every word into a query, a key and a value."],
      () => [mt(T.Q, w, dims, "Q = X W<sub>Q</sub>") + mt(T.K, w, dims, "K = X W<sub>K</sub>") + mt(T.V, w, dims, "V = X W<sub>V</sub>"),
        `Multiply. Row 1 of Q is the question that <b>${w[0]}</b> asks; row 3 of K is the label on <b>${w[2]}</b>'s card. Every value row is non-zero, so every word has something to give.`],
      () => [mt(T.S, w, w, "Scores S = Q Kᵀ (4 × 4)", { hi: (i, j) => i === 0 && j === 2 }),
        `Compare every query with every key by a dot product. ${w[0]} · ${w[2]} = ${T.S[0][2]}: the largest score in the first row.`],
      () => [mt(T.Ss, w, w, "Scaled scores S / √3", { hi: (i, j) => i === 0 && j === 2 }),
        `Divide by √d<sub>k</sub> = √3 = ${fmt(Math.sqrt(3), 3)} so that the scores do not grow with the number of dimensions. ${T.S[0][2]} becomes ${fmt(T.Ss[0][2], 3)}.`],
      () => [mt(T.A, w, w, "Attention weights A = softmax(row by row)", { sum: true, heat: true }),
        `Softmax turns each row into weights that are positive and sum to 1. Row ${w[0]}: ${T.A[0].map(v => fmt(v, 3)).join(", ")}. Every word gets some weight: a soft lookup, not a hard choice.`],
      () => [mt(T.A, w, w, "A", { heat: true }) + mt(T.V, w, dims, "V") + mt(T.Z, w, dims, "Z = A V (new vectors)", { hi: i => i === 0 }),
        `Each output row is a weighted mix of the value rows. New vector for ${w[0]} = ${T.A[0].map((a, j) => `${fmt(a, 3)}×V<sub>${w[j]}</sub>`).join(" + ")} = (${T.Z[0].map(v => fmt(v, 3)).join(", ")}).`],
    ];
    function upd() {
      const [h, t] = steps[+sl.value]();
      body.innerHTML = h; cap.innerHTML = `<span class="fw-step">Step ${+sl.value + 1} of ${steps.length}</span> ${t}`;
      $$(".toy-dot").forEach((d, i) => d.classList.toggle("on", i === +sl.value));
    }
    sl.max = steps.length - 1;
    sl.addEventListener("input", upd);
    $$(".toy-dot").forEach((d, i) => d.addEventListener("click", () => { sl.value = i; upd(); }));
    upd();
    OK.toy = $$("table.mtx", body).length >= 1;
  }

  /* ------------------------------------------------------------ station 6: clickable block */
  function block() {
    const host = $("#block-svg"); if (!host) return;
    const parts = $$("[data-part]", host), panel = $("#block-panel");
    parts.forEach(p => p.addEventListener("click", () => {
      parts.forEach(q => q.classList.toggle("on", q === p));
      panel.innerHTML = $(`#part-${p.dataset.part}`).innerHTML;
    }));
    const first = $('[data-part="mha"]', host) || parts[0];
    if (first) first.dispatchEvent(new Event("click"));
    OK.block = parts.length >= 5;
  }

  /* ------------------------------------------------------------ station 7: contextual vectors across layers */
  function ctx() {
    const host = $("#ctx-chart"); if (!host) return;
    const sel = $("#ctx-word"), note = $("#ctx-sent");
    function draw() {
      const c = SD.ctx[sel.value], W = CW(700), H = 330, L = 60, R = 20, T = 20, B = 50;
      const s = svg(host, W, H);
      const all = c.same_cos.concat(c.other_cos), lo = Math.floor(Math.min(...all) * 10) / 10, hi = 1.0;
      const X = l => L + l * (W - L - R) / 6, Y = v => T + (hi - v) / (hi - lo) * (H - T - B);
      for (let v = lo; v <= hi + 1e-9; v += 0.05) {
        el("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: C.line }, s);
        el("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end", class: "sw-ax" }, s, fmt(v, 2));
      }
      for (let l = 0; l <= 6; l++) el("text", { x: X(l), y: H - B + 18, "text-anchor": "middle", class: "sw-ax" }, s, l === 0 ? "0 (input)" : l);
      el("text", { x: (L + W - R) / 2, y: H - 10, "text-anchor": "middle", class: "sw-ax" }, s, "layer of DistilBERT");
      el("text", { x: 14, y: (T + H - B) / 2, "text-anchor": "middle", class: "sw-ax", transform: `rotate(-90 14 ${(T + H - B) / 2})` }, s, "cosine similarity");
      [["same_cos", C.teal, "same sense"], ["other_cos", C.rust, "other sense"]].forEach(([k, col, lab], q) => {
        el("path", { d: c[k].map((v, l) => (l ? "L" : "M") + X(l) + "," + Y(v)).join(" "), fill: "none", stroke: col, "stroke-width": 3, class: "ctx-line", "stroke-dasharray": q ? "7 5" : "none" }, s);
        c[k].forEach((v, l) => { const p = el("circle", { cx: X(l), cy: Y(v), r: 4.5, fill: col }, s); el("title", {}, p, `layer ${l}: ${fmt(v, 3)}`); });
        el("line", { x1: W - R - 190, x2: W - R - 160, y1: T + 12 + q * 20, y2: T + 12 + q * 20, stroke: col, "stroke-width": 3, "stroke-dasharray": q ? "7 5" : "none" }, s);
        el("text", { x: W - R - 152, y: T + 16 + q * 20, class: "sw-tok", fill: col }, s, `${lab} (layer 6: ${fmt(c[k][6], 3)})`);
      });
      note.innerHTML = `<b>A</b> ${esc(c.base)}<br><b>B (same sense)</b> ${esc(c.same)}<br><b>C (other sense)</b> ${esc(c.other)}<br>` +
        `<span class="small">Teal: cos(“${c.word}” in A, “${c.word}” in B). Rust dashed: cos(“${c.word}” in A, “${c.word}” in C).</span>`;
    }
    sel.addEventListener("change", draw); draw();
    OK.ctx = $$("#ctx-chart path.ctx-line").length === 2;
  }

  /* ------------------------------------------------------------ station 8a: fill-mask */
  function fillmask() {
    const host = $("#fm-bars"); if (!host) return;
    const sel = $("#fm-sent");
    SD.fillmask.forEach((f, i) => sel.add(new Option(f.text, i)));
    function draw() {
      const f = SD.fillmask[+sel.value], W = CW(640), rowh = 34, L = 120, H = f.top.length * rowh + 16;
      const s = svg(host, W, H);
      const mx = f.top[0][1];
      f.top.forEach(([t, p], i) => {
        el("text", { x: L - 8, y: 8 + i * rowh + 21, "text-anchor": "end", class: "sw-tok" }, s, t);
        el("rect", { x: L, y: 8 + i * rowh + 6, width: Math.max(2, (W - L - 90) * p / mx), height: rowh - 12, fill: i ? C.blue : C.teal, class: "bar" }, s);
        el("text", { x: L + (W - L - 90) * p / mx + 8, y: 8 + i * rowh + 21, class: "sw-num" }, s, fmt(p, 4));
      });
    }
    sel.addEventListener("change", draw); draw();
    OK.fillmask = $$("#fm-bars rect.bar").length === 5;
  }

  /* ------------------------------------------------------------ station 8b: search toggle */
  function search() {
    const radios = $$("input[name=bgeq]");
    radios.forEach(r => r.addEventListener("change", () => $$(".bge-res").forEach(x => { x.hidden = x.dataset.q !== r.value; })));
    OK.search = $$(".bge-res").length === 2;
  }

  /* ------------------------------------------------------------ station 8c: GPT temperature / top-p */
  function gpt() {
    const host = $("#gpt-bars"); if (!host) return;
    const G = SD.gpt, bin = atob(G.logits_b64), n = G.n;
    const buf = new ArrayBuffer(n * 4), u8 = new Uint8Array(buf);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    const dv = new DataView(buf), logit = new Float64Array(n);
    for (let i = 0; i < n; i++) logit[i] = dv.getFloat32(4 * i, true);
    const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => logit[b] - logit[a]);
    const strOf = {}; G.top_ids.forEach((id, k) => { strOf[id] = G.top_str[k]; });
    const Ts = $("#gpt-T"), Ps = $("#gpt-p"), Tv = $("#gpt-Tv"), Pv = $("#gpt-pv"), info = $("#gpt-info"), samp = $("#gpt-samples");
    let probs = null, keep = 0;
    function compute() {
      const T = +Ts.value, P = +Ps.value;
      Tv.textContent = T.toFixed(2); Pv.textContent = P.toFixed(2);
      const m = logit[order[0]] / T; let Z = 0;
      probs = new Float64Array(n);
      for (let i = 0; i < n; i++) { probs[i] = Math.exp(logit[i] / T - m); Z += probs[i]; }
      for (let i = 0; i < n; i++) probs[i] /= Z;
      let cum = 0; keep = 0;
      if (P >= 0.999) { keep = n; cum = 1; }
      else { while (keep < n && cum < P) { cum += probs[order[keep]]; keep++; } }
      keep = Math.max(1, keep);
      draw(T, P, cum);
    }
    function draw(T, P, cum) {
      const W = CW(680), rowh = 25, L = 120, top = 15, H = top * rowh + 14;
      const s = svg(host, W, H);
      const mx = probs[order[0]];
      for (let k = 0; k < top; k++) {
        const id = order[k], p = probs[id], inN = k < keep;
        el("text", { x: L - 8, y: 6 + k * rowh + 17, "text-anchor": "end", class: "sw-tok mono" }, s, JSON.stringify(strOf[id]).slice(1, -1).replace(/ /g, "␣"));
        el("rect", { x: L, y: 6 + k * rowh + 4, width: Math.max(1.5, (W - L - 80) * p / mx), height: rowh - 8, fill: inN ? C.blue : "#c9d1d5", class: "bar" }, s);
        el("text", { x: L + (W - L - 80) * p / mx + 6, y: 6 + k * rowh + 17, class: "sw-num" }, s, p < 0.0001 ? p.toExponential(1) : fmt(p, 4));
      }
      const top15 = order.slice(0, 15).reduce((a, i) => a + probs[i], 0);
      info.innerHTML = `Temperature <b>${T.toFixed(2)}</b>: the most likely token gets ${fmt(100 * probs[order[0]], 1)} %; the 15 shown cover ${fmt(100 * top15, 1)} % of the probability. ` +
        `Top-p <b>${P.toFixed(2)}</b> keeps the <b>${keep.toLocaleString()}</b> most likely tokens (blue; together ${fmt(100 * cum, 1)} %) out of ${n.toLocaleString()} and samples only from them.`;
    }
    function sample() {
      let tot = 0; for (let k = 0; k < keep; k++) tot += probs[order[k]];
      const out = [];
      for (let t = 0; t < 5; t++) {
        let u = Math.random() * tot, k = 0;
        for (; k < keep - 1; k++) { u -= probs[order[k]]; if (u <= 0) break; }
        const id = order[k];
        out.push(strOf[id] !== undefined ? `<code>${show(strOf[id])}</code>` : `<code>token #${id}</code> (rare)`);
      }
      samp.innerHTML = "Five draws: " + out.join(" · ") + ' <span class="small">(random: press again for different draws)</span>';
    }
    Ts.addEventListener("input", compute); Ps.addEventListener("input", compute);
    $("#gpt-sample").addEventListener("click", sample);
    $("#gpt-reset").addEventListener("click", () => { Ts.value = 1; Ps.value = 1; compute(); samp.innerHTML = ""; });
    compute();
    // self-check: at T = 1 the browser must reproduce the Python probability of the top token
    const pTop = probs[order[0]];
    OK.gpt = $$("#gpt-bars rect.bar").length === 15 && Math.abs(pTop - K.gpt_top1_p) < 0.002;
    window.__gptTop = pTop;
  }

  /* ------------------------------------------------------------ station 9: loss curve */
  function loss() {
    const host = $("#loss-chart"); if (!host) return;
    const sl = $("#loss-p"), out = $("#loss-out");
    const W = CW(640), H = 270, L = 56, R = 20, T = 16, B = 44, pmin = 0.001;
    const X = p => L + (Math.log10(p) - Math.log10(pmin)) / (0 - Math.log10(pmin)) * (W - L - R), Y = v => T + (1 - v / 7.5) * (H - T - B);
    const s = svg(host, W, H);
    [0.001, 0.01, 0.1, 1].forEach(p => { el("line", { x1: X(p), x2: X(p), y1: T, y2: H - B, stroke: C.line }, s); el("text", { x: X(p), y: H - B + 16, "text-anchor": "middle", class: "sw-ax" }, s, p); });
    [0, 2, 4, 6].forEach(v => { el("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: C.line }, s); el("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end", class: "sw-ax" }, s, v); });
    el("text", { x: (L + W - R) / 2, y: H - 8, "text-anchor": "middle", class: "sw-ax" }, s, "probability the model gave to the correct token (log scale)");
    el("text", { x: 14, y: (T + H - B) / 2, "text-anchor": "middle", class: "sw-ax", transform: `rotate(-90 14 ${(T + H - B) / 2})` }, s, "loss = −ln p");
    let d = ""; for (let k = 0; k <= 100; k++) { const p = Math.pow(10, Math.log10(pmin) * (1 - k / 100)); d += (k ? "L" : "M") + X(p) + "," + Y(-Math.log(p)); }
    el("path", { d, fill: "none", stroke: C.navy, "stroke-width": 2.5, class: "loss-line" }, s);
    [[K.mlm_p_spots, `“spots” in the fill-mask (${fmt(K.mlm_loss_spots, 2)})`, C.teal], [K.gpt_p_spray, `“ spray” after the GPT prompt (${fmt(K.gpt_loss_spray, 2)})`, C.rust]].forEach(([p, lab, col]) => {
      el("circle", { cx: X(p), cy: Y(-Math.log(p)), r: 6, fill: col }, s);
      el("text", { x: X(p) + 10, y: Y(-Math.log(p)) + 4, class: "sw-tok", fill: col }, s, lab);
    });
    const dot = el("circle", { r: 7, fill: "none", stroke: C.navy, "stroke-width": 2.5 }, s);
    function upd() {
      const p = Math.pow(10, +sl.value);
      dot.setAttribute("cx", X(p)); dot.setAttribute("cy", Y(-Math.log(p)));
      out.innerHTML = `p = <b>${p < 0.01 ? p.toFixed(4) : p.toFixed(3)}</b> → loss = −ln p = <b>${(-Math.log(p)).toFixed(3)}</b>; perplexity of this one token = 1/p = <b>${(1 / p).toFixed(1)}</b>`;
    }
    sl.addEventListener("input", upd); upd();
    OK.loss = $$("#loss-chart path.loss-line").length === 1;
  }

  /* ------------------------------------------------------------ station 10: n^2 cost */
  function cost() {
    const sl = $("#cost-n"); if (!sl) return;
    const out = $("#cost-out"), host = $("#cost-grid");
    function upd() {
      const LENS = [K.db_n_tokens, 64, 128, 256, K.max_pos, 1024, 4096, 32768, 131072];
      const n = LENS[+sl.value];
      const per = n * n, all = per * K.n_heads * K.n_layers;
      out.innerHTML = `n = <b>${n.toLocaleString()}</b> tokens${n === K.db_n_tokens ? " (our sentence)" : ""} → <b>${per.toLocaleString()}</b> attention weights per head → <b>${all.toLocaleString()}</b> in all ${K.n_layers * K.n_heads} heads of DistilBERT` +
        (n > K.max_pos ? ` <span class="nsig">(longer than DistilBERT's limit of ${K.max_pos} tokens: it cannot read this in one go)</span>` : "");
      const W = 300, s = svg(host, W, W), g = Math.min(n, 64), c = (W - 2) / g;
      el("rect", { x: 0.5, y: 0.5, width: W - 1, height: W - 1, fill: "#fff", stroke: C.grey }, s);
      for (let i = 0; i < g; i++) for (let j = 0; j < g; j++) el("rect", { x: 1 + j * c, y: 1 + i * c, width: Math.max(0.6, c - 0.6), height: Math.max(0.6, c - 0.6), fill: C.blue, opacity: 0.45 }, s);
      if (n > g) el("text", { x: W / 2, y: W / 2, "text-anchor": "middle", class: "sw-tok", fill: C.navy }, s, `(drawn as 64 × 64; real grid ${n} × ${n})`);
    }
    sl.addEventListener("input", upd); upd();
    OK.cost = true;
  }

  /* ------------------------------------------------------------ station map */
  function stationMap() {
    const map = $("#stmap"); if (!map) return;
    const items = $$("[data-go]", map), sts = $$(".station");
    items.forEach(it => it.addEventListener("click", () => { const t = document.getElementById("st" + it.dataset.go); if (t) t.scrollIntoView({ behavior: "smooth", block: "start" }); }));
    const label = $("#stmap-cur");
    function update() {
      let cur = null;
      sts.forEach(s => { if (s.getBoundingClientRect().top < window.innerHeight * 0.45) cur = s; });
      const k = cur ? cur.dataset.st : "";
      items.forEach(it => it.classList.toggle("on", it.dataset.go === k));
      if (label) label.textContent = cur ? `Station ${k}: ${cur.dataset.name}` : "The sentence enters at station 1";
    }
    let tick = false;
    window.addEventListener("scroll", () => { if (!tick) { tick = true; requestAnimationFrame(() => { tick = false; update(); }); } }, { passive: true });
    update();
    OK.stmap = items.length >= 10;
  }

  function init() {
    SD = window.STORY_DATA; K = SD && SD.keys;
    if (!SD) { window.PAGE_SELFTEST = () => ["STORY_DATA not loaded"]; return; }
    const fns = { lenses, timeline, tokens, strip, cosine, clocks, attention, toy, block, ctx, fillmask, search, gpt, loss, cost, stationMap };
    const errs = [];
    for (const k in fns) { try { fns[k](); } catch (e) { errs.push(`${k}: ${e.message}`); console.warn(e); } }
    window.PAGE_SELFTEST = () => errs.concat(Object.keys(fns).filter(k => !OK[k === "stationMap" ? "stmap" : k]).map(k => `widget did not render: ${k}`));
  }
  document.addEventListener("DOMContentLoaded", init);
})();
