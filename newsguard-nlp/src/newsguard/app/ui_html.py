"""Self-contained modern editorial web UI served by the aiohttp server."""

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>NewsGuard NLP — Style &amp; Leakage Analyzer</title>
  <style>
    :root {
      --bg: #f3f5f8;
      --surface: #ffffff;
      --surface-2: #f8fafc;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --accent: #2563eb;
      --accent-soft: #eff6ff;
      --danger: #dc2626;
      --danger-soft: #fef2f2;
      --ok: #16a34a;
      --ok-soft: #f0fdf4;
      --warn: #d97706;
      --warn-soft: #fffbeb;
      --radius: 12px;
      --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 8px 24px rgba(15, 23, 42, 0.04);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      background: #0f172a;
      color: #f8fafc;
      padding: 16px 24px;
      border-bottom: 1px solid #1e293b;
    }
    .header-inner {
      max-width: 1200px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .logo {
      width: 36px; height: 36px; border-radius: 10px;
      background: linear-gradient(135deg, #3b82f6, #1d4ed8);
      display: grid; place-items: center; font-weight: 800; font-size: 16px;
    }
    .brand h1 { margin: 0; font-size: 18px; letter-spacing: -0.01em; }
    .brand p { margin: 0; font-size: 12px; color: #94a3b8; }
    .meta-pills { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; font-size: 12px; }
    .pill {
      background: #1e293b; color: #cbd5e1; padding: 6px 12px; border-radius: 999px;
      border: 1px solid #334155;
    }
    main { max-width: 1200px; margin: 20px auto 48px; padding: 0 20px; }
    .notice {
      background: var(--warn-soft);
      border: 1px solid #fde68a;
      color: #92400e;
      padding: 12px 16px;
      border-radius: var(--radius);
      font-size: 13px;
      margin-bottom: 18px;
    }
    .tabs {
      display: flex; gap: 8px; margin-bottom: 18px;
      border-bottom: 1px solid var(--border); padding-bottom: 10px;
    }
    .tab-btn {
      border: 1px solid transparent; background: transparent; color: var(--muted);
      padding: 8px 16px; border-radius: 8px; font-weight: 600; font-size: 14px; cursor: pointer;
    }
    .tab-btn.active {
      background: var(--surface); color: var(--accent);
      border-color: var(--border); box-shadow: 0 1px 2px rgba(0,0,0,0.04);
    }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      padding: 20px;
      margin-bottom: 18px;
    }
    .card h2, .card h3 { margin-top: 0; font-size: 16px; }
    .row { display: flex; gap: 12px; flex-wrap: wrap; align-items: end; }
    .grow { flex: 1 1 260px; }
    label { display: block; font-size: 12px; font-weight: 600; color: var(--muted); margin-bottom: 6px; }
    input[type="text"], input[type="url"], textarea, select {
      width: 100%; padding: 10px 12px; border: 1px solid var(--border);
      border-radius: 8px; font: inherit; font-size: 14px; background: var(--surface-2); color: var(--text);
    }
    input:focus, textarea:focus, select:focus {
      outline: none; border-color: var(--accent); background: #fff;
      box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
    }
    textarea { min-height: 180px; resize: vertical; }
    .btn {
      padding: 10px 16px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--surface); color: var(--text); font-weight: 600; font-size: 14px; cursor: pointer;
    }
    .btn:hover { background: var(--surface-2); }
    .btn.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
    .btn.primary:hover { background: #1d4ed8; }
    .btn:disabled { opacity: 0.6; cursor: wait; }
    .preset-bar { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; align-items: center; }
    .preset-chip {
      font-size: 12px; padding: 5px 11px; border-radius: 999px; border: 1px solid var(--border);
      background: var(--surface-2); cursor: pointer; color: var(--text);
    }
    .preset-chip:hover { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }
    .alert {
      padding: 12px 14px; border-radius: 8px; font-size: 13px; margin-top: 12px; display: none;
    }
    .alert.error { display: block; background: var(--danger-soft); border: 1px solid #fecaca; color: #991b1b; }
    .alert.info { display: block; background: var(--accent-soft); border: 1px solid #bfdbfe; color: #1e40af; }
    .grid-2 { display: grid; grid-template-columns: 360px 1fr; gap: 18px; align-items: start; }
    @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }
    .score-box {
      padding: 16px; border-radius: 10px; border: 1px solid var(--border); background: var(--surface-2);
    }
    .score-num { font-size: 36px; font-weight: 800; letter-spacing: -0.02em; }
    .badge {
      display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700;
      text-transform: uppercase; letter-spacing: 0.04em;
    }
    .badge.fake { background: var(--danger-soft); color: var(--danger); border: 1px solid #fecaca; }
    .badge.real { background: var(--ok-soft); color: var(--ok); border: 1px solid #bbf7d0; }
    .badge.uncertain { background: var(--warn-soft); color: var(--warn); border: 1px solid #fde68a; }
    .meter {
      height: 12px; border-radius: 999px; background: #e2e8f0; position: relative; overflow: hidden; margin: 12px 0 8px;
    }
    .meter-fill { height: 100%; border-radius: 999px; transition: width 0.25s ease; }
    .sent-wrap { line-height: 1.85; font-size: 15px; }
    .sent-span { padding: 2px 5px; border-radius: 4px; margin-right: 4px; display: inline; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
    th { font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
    .bar-track { background: #e2e8f0; height: 8px; border-radius: 4px; width: 100%; overflow: hidden; }
    .bar-val { height: 100%; border-radius: 4px; }
    .svg-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }
    .svg-box { border: 1px solid var(--border); border-radius: 10px; padding: 10px; background: #fff; overflow: auto; }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div class="brand">
        <div class="logo">NG</div>
        <div>
          <h1>NewsGuard NLP</h1>
          <p>Stylometry, Source Leakage &amp; Calibration Analyzer (aiohttp)</p>
        </div>
      </div>
      <div class="meta-pills">
        <span class="pill" id="pill-model">Model: loading…</span>
        <span class="pill" id="pill-thr">Threshold: --</span>
        <label style="margin:0;color:#cbd5e1;display:flex;align-items:center;gap:8px;">
          Abstain ±<span id="margin-val">0.05</span>
          <input id="abstain-margin" type="range" min="0" max="0.25" step="0.01" value="0.05" style="width:110px;">
        </label>
      </div>
    </div>
  </header>

  <main>
    <div class="notice">
      <strong>Scope note:</strong> This classifier scores <em>writing style and wording</em>, not factual truth.
      Treat predictions (and <em>uncertain</em> abstentions) as a prompt to verify the primary source.
    </div>

    <div class="tabs">
      <button class="tab-btn active" data-tab="single">Analyze Article</button>
      <button class="tab-btn" data-tab="batch">Batch CSV</button>
      <button class="tab-btn" data-tab="reports">Diagnostics &amp; Reports</button>
    </div>

    <section id="tab-single" class="tab-panel active">
      <div class="card">
        <div class="preset-bar">
          <span style="font-size:12px;font-weight:600;color:var(--muted);">Examples:</span>
          <button class="preset-chip" data-preset="real">Calm factual report</button>
          <button class="preset-chip" data-preset="fake">Sensational clickbait</button>
          <button class="preset-chip" data-preset="against">Sensational real (against type)</button>
        </div>

        <div class="row" style="margin-bottom:14px;">
          <div class="grow">
            <label for="url-input">Fetch article from URL (powered by aiohttp)</label>
            <input id="url-input" type="url" placeholder="https://example.com/news-article (paywalled/bot-protected sites must be pasted)" />
          </div>
          <button class="btn" id="fetch-btn">Fetch URL</button>
          <label class="btn" for="html-file" style="margin:0;">Import .html / .txt</label>
          <input id="html-file" type="file" accept=".html,.htm,.txt" style="display:none;" />
        </div>
        <div id="fetch-alert" class="alert"></div>

        <div style="margin-top:14px;">
          <label for="title-input">Headline</label>
          <input id="title-input" type="text" placeholder="Enter or paste headline…" />
        </div>
        <div style="margin-top:12px;">
          <label for="body-input">Article body</label>
          <textarea id="body-input" placeholder="Paste full article text here…"></textarea>
        </div>
        <div class="row" style="margin-top:14px;justify-content:space-between;">
          <button class="btn primary" id="analyze-btn">Analyze Article</button>
          <button class="btn" id="clear-btn">Clear</button>
        </div>
      </div>

      <div id="results-area" style="display:none;">
        <div class="grid-2">
          <div>
            <div class="card">
              <div class="score-box">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                  <span style="font-size:12px;font-weight:700;color:var(--muted);">P(FAKE)</span>
                  <span id="res-badge" class="badge">--</span>
                </div>
                <div class="score-num" id="res-prob">--%</div>
                <div class="meter"><div id="res-meter" class="meter-fill"></div></div>
                <div style="font-size:12px;color:var(--muted);" id="res-meta"></div>
              </div>
              <h3 style="margin-top:18px;">Style Signals</h3>
              <div style="max-height:360px;overflow:auto;">
                <table id="style-table"><thead><tr><th>Signal</th><th>Value</th></tr></thead><tbody></tbody></table>
              </div>
            </div>
          </div>

          <div>
            <div class="card">
              <h3>Sentence Influence (Occlusion)</h3>
              <p style="font-size:12px;color:var(--muted);margin-top:-4px;">
                Red pushes toward fake; blue pushes toward real. Hover a sentence for its exact probability delta.
              </p>
              <div id="sentences-box" class="sent-wrap"></div>
            </div>

            <div class="card" id="features-card">
              <h3>Top Contributing Features</h3>
              <table id="features-table">
                <thead><tr><th>Block</th><th>Feature</th><th>Log-Odds</th><th>Impact</th></tr></thead>
                <tbody></tbody>
              </table>
            </div>

            <div class="card">
              <h3>Live Perturbation Sensitivity</h3>
              <table id="perturb-table">
                <thead><tr><th>Perturbation</th><th>New P(fake)</th><th>Shift</th></tr></thead>
                <tbody></tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </section>

    <section id="tab-batch" class="tab-panel">
      <div class="card">
        <h2>Batch CSV Scoring</h2>
        <p style="font-size:13px;color:var(--muted);">
          Upload a CSV containing <code>title</code> and <code>text</code> columns (or <code>text</code> alone).
        </p>
        <div class="row">
          <input type="file" id="csv-file" accept=".csv" />
          <button class="btn primary" id="batch-btn">Score CSV</button>
          <button class="btn" id="download-btn" style="display:none;">Download Results CSV</button>
        </div>
        <div id="batch-alert" class="alert"></div>
        <div style="overflow:auto;margin-top:14px;">
          <table id="batch-table" style="display:none;">
            <thead><tr><th>#</th><th>Title</th><th>P(fake)</th><th>Prediction</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="tab-reports" class="tab-panel">
      <div class="card">
        <h2>Evaluation Reports &amp; Charts</h2>
        <div id="reports-metrics"></div>
        <div class="svg-grid" id="reports-svgs" style="margin-top:14px;"></div>
      </div>
      <div id="reports-tables"></div>
    </section>
  </main>

  <script>
    const PRESETS = {
      real: [
        "Central bank reviews interest rates",
        'WASHINGTON (Ledger Wire) - Officials said the central bank would review interest rates after a 4 percent change reported in 2025. According to a statement, "interest rates will be assessed again next quarter," a spokesperson told reporters.'
      ],
      fake: [
        "SHOCKING truth about interest rates they are hiding!!!",
        "THEY don't want you to know the TRUTH about interest rates!!! Share before it gets BANNED! You won't believe what leaked... the media is LYING to you!!!"
      ],
      against: [
        "EXPOSED: the rail fares review",
        "A study of 32 households found rail fares shifted modestly, researchers said on Friday. The transport department confirmed figures were revised, officials announced."
      ]
    };

    const $ = (id) => document.getElementById(id);
    let lastBatchCsv = "";

    async function loadHealth() {
      const r = await fetch("/health");
      const d = await r.json();
      $("pill-model").textContent = "Model: " + d.model;
      $("pill-thr").textContent = "Threshold: " + Number(d.threshold).toFixed(2);
    }
    loadHealth();

    $("abstain-margin").addEventListener("input", (e) => {
      $("margin-val").textContent = Number(e.target.value).toFixed(2);
    });

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        $("tab-" + btn.dataset.tab).classList.add("active");
        if (btn.dataset.tab === "reports") loadReports();
      });
    });

    document.querySelectorAll(".preset-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        const [t, b] = PRESETS[chip.dataset.preset];
        $("title-input").value = t;
        $("body-input").value = b;
      });
    });

    $("clear-btn").addEventListener("click", () => {
      $("url-input").value = "";
      $("title-input").value = "";
      $("body-input").value = "";
      $("fetch-alert").className = "alert";
      $("results-area").style.display = "none";
    });

    $("html-file").addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const alertBox = $("fetch-alert");
      alertBox.className = "alert";
      const content = await file.text();
      const r = await fetch("/api/extract-html", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({content})
      });
      const d = await r.json();
      if (!r.ok) {
        alertBox.className = "alert error";
        alertBox.textContent = d.error || "Could not parse file.";
        return;
      }
      $("title-input").value = d.title || "";
      $("body-input").value = d.text || "";
      alertBox.className = "alert info";
      alertBox.textContent = "Imported article from file. Click Analyze Article to score it.";
      e.target.value = "";
    });

    $("fetch-btn").addEventListener("click", async () => {
      const alertBox = $("fetch-alert");
      alertBox.className = "alert";
      const url = $("url-input").value.trim();
      if (!url) {
        alertBox.className = "alert error";
        alertBox.textContent = "Please enter an http:// or https:// URL first.";
        return;
      }
      $("fetch-btn").disabled = true;
      try {
        const r = await fetch("/api/fetch-url", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({url})
        });
        const d = await r.json();
        if (!r.ok) {
          alertBox.className = "alert error";
          alertBox.textContent = d.error || "Could not fetch URL.";
          return;
        }
        if (d.url && d.url !== url) $("url-input").value = d.url;
        $("title-input").value = d.title || "";
        $("body-input").value = d.text || "";
        alertBox.className = "alert info";
        alertBox.textContent = "Article text extracted. Click Analyze Article to score it.";
      } catch (err) {
        alertBox.className = "alert error";
        alertBox.textContent = "Request failed: " + err.message;
      } finally {
        $("fetch-btn").disabled = false;
      }
    });

    function esc(s) {
      return String(s).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
    }

    $("analyze-btn").addEventListener("click", async () => {
      const title = $("title-input").value;
      const text = $("body-input").value;
      const margin = Number($("abstain-margin").value);
      if (!title.trim() && !text.trim()) return;
      $("analyze-btn").disabled = true;
      try {
        const [resA, resP] = await Promise.all([
          fetch("/api/analyze", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({title, text, explain_sentences: true, abstain_margin: margin})
          }).then((r) => r.json()),
          fetch("/api/perturb", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({title, text})
          }).then((r) => r.json())
        ]);
        renderAnalysis(resA, resP);
      } finally {
        $("analyze-btn").disabled = false;
      }
    });

    function renderAnalysis(d, pRes) {
      $("results-area").style.display = "block";
      const pct = (d.p_fake * 100).toFixed(1) + "%";
      $("res-prob").textContent = pct;
      const badge = $("res-badge");
      badge.textContent = d.label;
      badge.className = "badge " + (d.abstained ? "uncertain" : (d.p_fake >= d.threshold ? "fake" : "real"));

      const meter = $("res-meter");
      meter.style.width = Math.min(Math.max(d.p_fake * 100, 2), 100) + "%";
      meter.style.background = d.abstained ? "#d97706" : (d.p_fake >= d.threshold ? "#dc2626" : "#16a34a");
      $("res-meta").textContent = `Threshold ${d.threshold.toFixed(2)} | Abstain ±${d.abstain_margin.toFixed(2)}`;

      const styleBody = $("style-table").querySelector("tbody");
      styleBody.innerHTML = Object.entries(d.style || {}).map(([k, v]) =>
        `<tr><td><code>${esc(k)}</code></td><td>${Number(v).toFixed(3)}</td></tr>`
      ).join("");

      const sents = d.sentences || [];
      if (!sents.length) {
        $("sentences-box").innerHTML = '<span style="color:var(--muted)">No body sentences to explain.</span>';
      } else {
        const maxAbs = Math.max(...sents.map((s) => Math.abs(s.delta)), 1e-6);
        $("sentences-box").innerHTML = sents.map((s) => {
          const alpha = (Math.min(Math.abs(s.delta) / maxAbs, 1) * 0.45).toFixed(2);
          const bg = s.delta >= 0 ? `rgba(220,38,38,${alpha})` : `rgba(37,99,235,${alpha})`;
          return `<span class="sent-span" style="background:${bg}" title="delta=${s.delta >= 0 ? "+" : ""}${s.delta.toFixed(3)}">${esc(s.sentence)}</span>`;
        }).join(" ");
      }

      const feats = d.features || [];
      $("features-card").style.display = feats.length ? "block" : "none";
      const maxF = Math.max(...feats.map((f) => Math.abs(f.contribution)), 1e-6);
      $("features-table").querySelector("tbody").innerHTML = feats.map((f) => {
        const w = Math.min(Math.abs(f.contribution) / maxF * 100, 100).toFixed(0);
        const col = f.contribution >= 0 ? "#dc2626" : "#2563eb";
        return `<tr>
          <td>${esc(f.block)}</td>
          <td><code>${esc(f.feature)}</code></td>
          <td>${f.contribution >= 0 ? "+" : ""}${f.contribution.toFixed(3)}</td>
          <td style="width:120px;"><div class="bar-track"><div class="bar-val" style="width:${w}%;background:${col}"></div></div></td>
        </tr>`;
      }).join("");

      const pRows = pRes.results || [];
      $("perturb-table").querySelector("tbody").innerHTML = pRows.map((r) =>
        `<tr><td><code>${esc(r.perturbation)}</code></td><td>${(r.new_p_fake * 100).toFixed(1)}%</td><td>${r.shift >= 0 ? "+" : ""}${r.shift.toFixed(3)}</td></tr>`
      ).join("");
    }

    function parseCsv(text) {
      const lines = [];
      let row = [], cell = "", inQ = false;
      for (let i = 0; i < text.length; i++) {
        const ch = text[i];
        if (inQ) {
          if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; }
          else if (ch === '"') inQ = false;
          else cell += ch;
        } else {
          if (ch === '"') inQ = true;
          else if (ch === ',') { row.push(cell); cell = ""; }
          else if (ch === '\\n' || ch === '\\r') {
            if (ch === '\\r' && text[i + 1] === '\\n') i++;
            row.push(cell); lines.push(row); row = []; cell = "";
          } else cell += ch;
        }
      }
      if (cell.length || row.length) { row.push(cell); lines.push(row); }
      return lines.filter((r) => r.length > 1 || (r[0] && r[0].trim()));
    }

    $("batch-btn").addEventListener("click", async () => {
      const file = $("csv-file").files[0];
      const box = $("batch-alert");
      box.className = "alert";
      if (!file) { box.className = "alert error"; box.textContent = "Choose a CSV file first."; return; }
      const raw = await file.text();
      const rows = parseCsv(raw);
      if (rows.length < 2) { box.className = "alert error"; box.textContent = "CSV has no data rows."; return; }
      const headers = rows[0].map((h) => h.trim().toLowerCase());
      const tIdx = headers.indexOf("title");
      const xIdx = headers.indexOf("text");
      if (xIdx === -1) { box.className = "alert error"; box.textContent = "CSV must have a 'text' column."; return; }
      const articles = rows.slice(1).map((r) => ({title: tIdx >= 0 ? (r[tIdx] || "") : "", text: r[xIdx] || ""}));
      const margin = Number($("abstain-margin").value);
      const res = await fetch("/api/batch", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({articles, abstain_margin: margin})
      }).then((r) => r.json());
      const tbl = $("batch-table");
      tbl.style.display = "table";
      tbl.querySelector("tbody").innerHTML = res.results.slice(0, 100).map((r, i) =>
        `<tr><td>${i + 1}</td><td>${esc(articles[i].title || "(no title)")}</td><td>${(r.p_fake * 100).toFixed(1)}%</td><td>${esc(r.label)}</td></tr>`
      ).join("");
      lastBatchCsv = "title,p_fake,abstained,prediction\\n" + res.results.map((r, i) =>
        `"${articles[i].title.replace(/"/g, '""')}",${r.p_fake.toFixed(4)},${r.abstained},"${r.label}"`
      ).join("\\n");
      $("download-btn").style.display = "inline-block";
    });

    $("download-btn").addEventListener("click", () => {
      const blob = new Blob([lastBatchCsv], {type: "text/csv"});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "newsguard_predictions.csv";
      a.click();
    });

    let reportsLoaded = false;
    async function loadReports() {
      if (reportsLoaded) return;
      reportsLoaded = true;
      const d = await fetch("/api/reports").then((r) => r.json());
      $("reports-metrics").innerHTML = d.metrics
        ? `<pre style="background:var(--surface-2);padding:12px;border-radius:8px;overflow:auto;">${esc(JSON.stringify(d.metrics, null, 2))}</pre>`
        : '<p style="color:var(--muted)">No metrics report found yet.</p>';
      $("reports-svgs").innerHTML = (d.svgs || []).map((s) =>
        `<div class="svg-box"><div style="font-size:12px;font-weight:600;margin-bottom:6px;">${esc(s.name)}</div>${s.content}</div>`
      ).join("");
      $("reports-tables").innerHTML = (d.tables || []).map((t) => {
        if (!t.rows.length) return "";
        const cols = Object.keys(t.rows[0]);
        return `<div class="card"><h3>${esc(t.name)}</h3><div style="overflow:auto;"><table><thead><tr>${
          cols.map((c) => `<th>${esc(c)}</th>`).join("")
        }</tr></thead><tbody>${
          t.rows.slice(0, 40).map((r) => `<tr>${cols.map((c) => `<td>${esc(r[c])}</td>`).join("")}</tr>`).join("")
        }</tbody></table></div></div>`;
      }).join("");
    }
  </script>
</body>
</html>
"""
