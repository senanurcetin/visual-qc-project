"""HMI page (HTML/CSS/JS) served at `/`."""

# --- 1. FRONTEND: HMI ARAYÜZÜ (HTML/JS) ---
# Gerçek bir endüstriyel panel (HMI) simülasyonu için karanlık tema ve yüksek kontrastlı tasarım.
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NEXUSENA Visual QC | Simulated Quality Inspection HMI</title>
    <link rel="icon" type="image/svg+xml" href="/line/static/seo/favicon.svg">
    <meta name="description" content="Simulated quality-control production line with a 3D digital twin, separate NEU-CLS vision model evaluation and evidence-backed reporting.">
    <meta name="robots" content="index,follow,max-image-preview:large">
    <meta name="theme-color" content="#071829">
    <meta property="og:type" content="website">
    <meta property="og:site_name" content="NEXUSENA">
    <meta property="og:locale" content="en_US">
    <meta property="og:title" content="NEXUSENA Visual QC | Simulated Quality Inspection HMI">
    <meta property="og:description" content="Simulated quality-control production line with a 3D digital twin, separate NEU-CLS vision model evaluation and evidence-backed reporting.">
    <meta property="og:url" content="https://visual-qc-project-pearl.vercel.app/">
    <meta property="og:image" content="https://visual-qc-project-pearl.vercel.app/line/static/seo/visual-qc-social.jpg">
    <meta property="og:image:secure_url" content="https://visual-qc-project-pearl.vercel.app/line/static/seo/visual-qc-social.jpg">
    <meta property="og:image:width" content="1200">
    <meta property="og:image:height" content="630">
    <meta property="og:image:type" content="image/jpeg">
    <meta property="og:image:alt" content="Simulated Visual QC production-line HMI">
    <meta name="twitter:card" content="summary_large_image">
    <meta name="twitter:title" content="NEXUSENA Visual QC | Simulated Quality Inspection HMI">
    <meta name="twitter:description" content="Simulated quality-control production line with a 3D digital twin, separate NEU-CLS vision model evaluation and evidence-backed reporting.">
    <meta name="twitter:image" content="https://visual-qc-project-pearl.vercel.app/line/static/seo/visual-qc-social.jpg">
    <link rel="canonical" href="https://visual-qc-project-pearl.vercel.app/">
    <script type="application/ld+json">{"@context":"https://schema.org","@type":"WebPage","name":"NEXUSENA Visual QC | Simulated Quality Inspection HMI","description":"Simulated quality-control production line with a 3D digital twin, separate NEU-CLS vision model evaluation and evidence-backed reporting.","url":"https://visual-qc-project-pearl.vercel.app/","isPartOf":{"@type":"WebSite","name":"NEXUSENA","url":"https://visual-qc-project-pearl.vercel.app/"},"primaryImageOfPage":{"@type":"ImageObject","url":"https://visual-qc-project-pearl.vercel.app/line/static/seo/visual-qc-social.jpg"}}</script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Roboto+Mono:wght@500&display=swap" rel="stylesheet">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <link rel="stylesheet" href="/line/static/line3d.css">
    <script type="importmap">
        {"imports": {
            "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
            "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
        }}
    </script>
    <script type="module" src="/line/static/line3d.js"></script>
    <style>
        :root {
            --bg: #071829; --card: #10263d; --border: #294767; --text: #eff5ff;
            --green: #43c99d; --yellow: #f6b95f; --red: #f37a88; --blue: #4ea8ff; --purple: #8f9bff; --teal: #487fd8;
        }
        html, body { height: 100%; margin: 0; padding: 0; overflow: hidden; background: var(--bg); color: var(--text); }
        body { font-family: 'Inter', sans-serif; display: flex; flex-direction: column; }

        .header { flex-shrink: 0; display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; padding: 12px; background: #030712; border-bottom: 1px solid var(--border); }
        .kpi-card { background: var(--card); border: 1px solid var(--border); padding: 8px 12px; border-radius: 4px; }
        .kpi-title { font-size: 0.7rem; color: #9ca3af; text-transform: uppercase; margin-bottom: 4px; font-weight: 600; }
        .kpi-val { font-family: 'Roboto Mono', monospace; font-size: 1.4rem; font-weight: 500; }

        .control-bar { flex-shrink: 0; padding: 10px; display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 10px; background: #111827; border-bottom: 1px solid var(--border); }
        .btn { padding: 10px; border: none; border-radius: 4px; color: white; font-weight: 600; cursor: pointer; text-transform: uppercase; font-size: 0.85rem; transition: 0.2s; text-decoration: none; display: flex; align-items: center; justify-content: center; }
        .btn-start { background: #065f46; border-bottom: 3px solid #064e3b; } .btn-start:active { transform: translateY(2px); border-bottom: 0px; }
        .btn-pause { background: #92400e; border-bottom: 3px solid #78350f; } .btn-pause:active { transform: translateY(2px); border-bottom: 0px; }
        .btn-reset { background: #1e40af; border-bottom: 3px solid #1e3a8a; } .btn-reset:active { transform: translateY(2px); border-bottom: 0px; }
        .btn-estop { background: #991b1b; border-bottom: 3px solid #7f1d1d; } .btn-estop:active { transform: translateY(2px); border-bottom: 0px; }
        .btn-sim-fail { background: #6b21a8; border-bottom: 3px solid #581c87; } .btn-sim-fail:active { transform: translateY(2px); border-bottom: 0px; }
        .btn-case-study { background: #0369a1; border-bottom: 3px solid #075985; } .btn-case-study:active { transform: translateY(2px); border-bottom: 0px; }
        .btn-rag { background: #4338ca; border-bottom: 3px solid #3730a3; } .btn-rag:active { transform: translateY(2px); border-bottom: 0px; }
        .btn-export { background: var(--teal); border-bottom: 3px solid #0f766e; } .btn-export:active { transform: translateY(2px); border-bottom: 0px; }

        .main-grid { flex-grow: 1; display: grid; grid-template-columns: 1.8fr 1.2fr; gap: 12px; padding: 12px; min-height: 0; }
        .panel { background: var(--card); border: 1px solid var(--border); border-radius: 4px; overflow: hidden; display: flex; flex-direction: column; }
        .video-box { background: #000; position: relative; }
        .video-box img { width: 100%; height: 100%; object-fit: contain; }

        .right-col { display: flex; flex-direction: column; gap: 12px; min-height: 0; background: #0f172a; padding: 8px; border-radius: 4px; border: 1px solid var(--border); }
        .section-header { padding: 6px 10px; background: #334155; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; border-bottom: 1px solid var(--border); }
        .profit-sec { border-top: 3px solid var(--blue); }
        .oee-sec { border-top: 3px solid var(--green); }
        .log-sec { border-top: 3px solid var(--yellow); flex-grow: 1; display: flex; flex-direction: column; min-height: 0; }

        .chart-container { height: 140px; padding: 8px; position: relative; }
        .log-box { flex-grow: 1; overflow-y: auto; padding: 0; }
        .log-table { width: 100%; border-collapse: collapse; font-family: 'Roboto Mono', monospace; font-size: 0.75rem; }
        .log-table th { position: sticky; top: 0; background: #1e293b; padding: 8px; text-align: left; color: #9ca3af; }
        .log-table td { padding: 6px 8px; border-bottom: 1px solid #334155; }
        .text-ok { color: var(--green); } .text-fail { color: var(--red); font-weight: bold; }
        .review-sec { border-top: 3px solid var(--purple); max-height: 150px; }
        .review-list { overflow-y: auto; font-family: 'Roboto Mono', monospace; font-size: 0.75rem; }
        .review-row { display: flex; align-items: center; gap: 8px; padding: 5px 8px; border-bottom: 1px solid #334155; }
        .review-row .who { flex: 1; } .review-row .done { color: var(--green); }
        .review-row button, .review-row select { background: #334155; color: var(--text); border: 1px solid var(--border); border-radius: 3px; font: inherit; padding: 2px 6px; cursor: pointer; }
        .review-empty { padding: 8px; color: #9ca3af; }
        .kb-btn { padding: 2px 7px !important; }
        .kb-box { padding: 6px 10px 8px; background: #172033; border-bottom: 1px solid #334155; font-family: Inter, sans-serif; font-size: 0.72rem; line-height: 1.35; color: #cbd5e1; }
        .kb-box a { color: #a78bfa; } .kb-box .kb-item { margin-bottom: 6px; } .kb-box .kb-note { color: #94a3b8; font-style: italic; }
        .warn-card { border: 1px solid var(--yellow) !important; color: var(--yellow) !important; }
    </style>
    <link rel="stylesheet" href="/line/static/nexusena-premium.css">
</head>
<body>
    <header class="hmi-masthead" aria-label="VisionQC quality control dashboard">
        <div class="hmi-brand-mark" aria-hidden="true"><span></span><span></span><span></span><span></span></div>
        <div class="hmi-brand-copy">
            <span class="nexusena-vq-wordmark">NEXUSENA / QUALITY INTELLIGENCE</span>
            <strong>Visual QC <em>Control Center</em></strong>
            <small>Computer vision · Steel surface inspection · Digital twin</small>
        </div>
        <div class="hmi-brand-meta"><span class="hmi-mode-pill">SIMULATED PRODUCTION LINE</span><span class="nexusena-vq-meta">VISION INSPECTION / OPERATIONS</span><span class="hmi-keyboard-hint">Operations / Quality Engineering</span></div>
    </header>
    <div class="nexusena-vq-label">01 / PRODUCTION QUALITY KPIs</div>
    <div class="header">
        <div class="kpi-card" id="oee_card"><div class="kpi-title">Demo OEE · Simulated</div><div class="kpi-val" id="val_oee" data-loading="true">—</div></div>
        <div class="kpi-card"><div class="kpi-title">Status</div><div id="status_val" class="kpi-val" data-state="INIT" style="color:var(--purple)">INIT</div></div>
        <div class="kpi-card"><div class="kpi-title">Demo Net Profit</div><div class="kpi-val" id="val_profit" data-loading="true">—</div></div>
        <div class="kpi-card"><div class="kpi-title">Total Output</div><div class="kpi-val" id="val_total" data-loading="true">—</div></div>
        <div class="kpi-card"><div class="kpi-title">Yield OK</div><div class="kpi-val" style="color:var(--green)" id="val_ok" data-loading="true">—</div></div>
        <div class="kpi-card"><div class="kpi-title">Yield NOK</div><div class="kpi-val" style="color:var(--red)" id="val_nok" data-loading="true">—</div></div>
    </div>
    <div class="nexusena-vq-label nexusena-vq-controls-title">02 / LINE OPERATIONS &amp; REPORTING</div>
    <div class="control-bar">
        <button class="btn btn-start" onclick="sendCmd('START')">Start Cycle</button>
        <button class="btn btn-pause" onclick="sendCmd('PAUSE')">Pause System</button>
        <button class="btn btn-reset" onclick="sendCmd('RESET')">Master Reset</button>
        <button class="btn btn-estop" onclick="sendCmd('ESTOP')">Emergency Stop</button>
        <button class="btn btn-sim-fail" onclick="sendCmd('SIMULATE_FAIL')">Simulate Defect</button>
        <a href="/case-study" class="btn btn-case-study">Case Study</a>
        <a href="/rag" class="btn btn-rag">RAG Map</a>
        <a href="/spc" class="btn btn-case-study">SPC Chart</a>
        <a href="/api/export_report" class="btn btn-export">&#x1F4E5; Export Report</a>
    </div>
    <div class="nexusena-command-status" id="nexusena-command-status" data-state="ready" role="status" aria-live="polite">
      <span class="nexusena-command-dot" aria-hidden="true"></span><span id="nexusena-command-label">SIMULATED LINE CONTROLS READY</span>
    </div>
    <div class="data-provenance" role="note" aria-label="Dashboard data provenance">
      <strong>SIMULATED PRODUCTION DATA</strong>
      <span>Line counts, OEE and profit are calculated from the visitor's simulated run. The review queue uses simulated defect events; evaluated NEU-CLS model results are documented separately in the <a href="/case-study">model case study</a>.</span>
      <span id="telemetry-status" role="note" aria-live="off" aria-label="Simulated demo API update status">Awaiting first API response</span>
    </div>
    <div class="nexusena-vq-label nexusena-vq-workspace-title">03 / DIGITAL TWIN &amp; QUALITY TELEMETRY</div>
    <div class="main-grid">
        <div class="panel video-box" id="line-twin">
            <div class="twin-loading" id="twin-loading">Loading 3D line…</div>
            <img id="twin-fallback" alt="Simulated 2D inspection camera feed" hidden>
        </div>
        <div class="right-col">
            <div class="panel profit-sec"><div class="section-header">Simulated Net Profit Trend</div><div class="chart-container"><canvas id="profitChart" role="img" aria-label="Simulated session profit trend in US dollars"></canvas><div class="nexusena-chart-empty" id="profit-chart-empty" role="status">Waiting for the first simulated profit reading</div></div></div>
            <div class="panel oee-sec"><div class="section-header">OEE Factors · Simulated Line</div><div class="chart-container"><canvas id="oeeChart" role="img" aria-label="Simulated availability, performance and quality factors as percentages"></canvas></div></div>
            <div class="panel review-sec"><div class="section-header">Review Queue &middot; <a href="/api/review/export.csv" style="color:#a78bfa">corrections CSV</a></div><div class="review-list" id="review-list"><div class="review-empty">No rejected units yet.</div></div></div>
            <div class="panel log-sec"><div class="section-header">Event Historian</div><div class="log-box"><table class="log-table"><thead><tr><th>Time</th><th>ID</th><th>Result</th></tr></thead><tbody id="log-tbody"><tr class="nexusena-log-empty"><td colspan="3">Awaiting simulated production events</td></tr></tbody></table></div></div>
        </div>
    </div>
<script>
    let profitChart = null;
    let oeeChart = null;

    // --- Chart.js Başlatma ---
    function initCharts() {
        try {
            if (typeof Chart === 'undefined') { console.error("Chart.js missing"); return; }
            const chartConfig = (type, color) => ({
                type: type,
                data: { labels: [], datasets: [{ data: [], borderColor: color, borderWidth: 2.5,
                    pointRadius: 0, pointHoverRadius: 4, pointHitRadius: 15,
                    backgroundColor: color + '22', fill: true, tension: 0.3 }] },
                options: { responsive: true, maintainAspectRatio: false, animation: false,
                    interaction: { mode: 'index', intersect: false },
                    plugins: { legend: { display: false },
                        tooltip: { backgroundColor: '#081b31', titleColor: '#f2f8ff',
                            bodyColor: '#c2d9f1', borderColor: '#38638d', borderWidth: 1, padding: 10 } },
                    scales: { x: { display: false },
                        y: { grid: { color: 'rgba(142,185,229,.16)' },
                             ticks: { color: '#bed0e8', font: {size: 10}, maxTicksLimit: 5 } } } }
            });
            profitChart = new Chart('profitChart', chartConfig('line', '#4ea8ff'));
            oeeChart = new Chart('oeeChart', {
                type: 'bar',
                data: { labels: ['Availability', 'Performance', 'Quality'], datasets: [{ data: [0,0,0], backgroundColor: ['#4ea8ff', '#8f9bff', '#f6b95f'] }] },
                options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false,
                    animation: false, plugins: { legend: {display: false},
                        tooltip: { backgroundColor: '#081b31', titleColor: '#f2f8ff',
                            bodyColor: '#c2d9f1', borderColor: '#38638d', borderWidth: 1, padding: 10,
                            callbacks: { label: context => (Number(context.parsed.x) * 100).toFixed(1) + '%' } } },
                    scales: { x: { min: 0, max: 1, grid: { color: 'rgba(142,185,229,.14)' },
                             ticks: { color: '#bed0e8', callback: v => (v*100)+'%' } },
                              y: { grid: { display: false }, ticks: { color: '#e6f1ff' } } } }
            });
        } catch (e) { console.warn("Chart Init Error", e); }
    }

    // --- AJAX Veri Çekme (1000ms Loop) ---
    // Do not render an older API response after a newer polling interval.
    let dashboardPollInFlight = false;
    function update() {
        if (dashboardPollInFlight) return;
        dashboardPollInFlight = true;
        return fetch('/api/data', { cache: 'no-store' })
            .then(r => {
                if (!r.ok) return r.text().then(text => { throw new Error(text) });
                return r.json();
            })
            .then(data => {
                // Browser receipt time is not physical machine event time.
                const telemetry = document.getElementById('telemetry-status');
                if (telemetry) {
                    telemetry.textContent = 'Last API response: ' + new Date().toLocaleTimeString();
                }
                // Durum Göstergesi
                const statusEl = document.getElementById('status_val');
                if(statusEl) {
                    statusEl.textContent = data.system_mode;
                    statusEl.dataset.state = data.system_mode;
                    statusEl.style.color = data.system_mode === 'RUNNING' ? 'var(--green)' :
                                         (data.system_mode === 'ESTOP' ? 'var(--red)' : 'var(--yellow)');
                }

                // KPI Güncellemeleri
                document.getElementById('val_profit').textContent = `$${data.net_profit.toFixed(2)}`;
                document.getElementById('val_total').textContent = data.total_units;
                document.getElementById('val_ok').textContent = data.ok_units;
                document.getElementById('val_nok').textContent = data.nok_units;
                // A real zero is displayed only after the first actual demo API response.
                ['val_oee', 'val_profit', 'val_total', 'val_ok', 'val_nok'].forEach(id => {
                    document.getElementById(id).removeAttribute('data-loading');
                });

                const oeeVal = (data.oee * 100).toFixed(1);
                document.getElementById('val_oee').textContent = oeeVal + '%';
                const oeeCard = document.getElementById('oee_card');
                if (oeeCard) oeeCard.className = oeeVal < 65 ? 'kpi-card warn-card' : 'kpi-card';

                // Log Tablosu Güncelleme
                const tbody = document.getElementById('log-tbody');
                if(tbody && data.recent_logs) {
                    tbody.innerHTML = data.recent_logs.length
                        ? data.recent_logs.map(log => `<tr><td>${esc(log.time)}</td><td>${esc(log.id)}</td><td class="${log.status==='OK'?'text-ok':'text-fail'}">${esc(log.status)}${log.defect ? ' · ' + esc(log.defect).replace(/_/g, ' ') : ''}</td></tr>`).join('')
                        : '<tr class="nexusena-log-empty"><td colspan="3">Awaiting simulated production events</td></tr>';
                }

                // Grafik Güncellemeleri
                if (profitChart && data.system_mode === 'RUNNING') {
                    profitChart.data.labels.push('');
                    profitChart.data.datasets[0].data.push(data.net_profit);
                    if (profitChart.data.labels.length > 30) { profitChart.data.labels.shift(); profitChart.data.datasets[0].data.shift(); }
                    profitChart.update('none');
                    const profitEmpty = document.getElementById('profit-chart-empty');
                    if (profitEmpty) profitEmpty.hidden = true;
                }
                if (oeeChart) {
                    oeeChart.data.datasets[0].data = [data.availability, data.performance, data.quality];
                    oeeChart.update();
                }
            })
            .catch(err => {
                console.error("Data Fetch Error:", err);
                const telemetry = document.getElementById('telemetry-status');
                if (telemetry) {
                    telemetry.textContent = 'Data unavailable — check the demo connection';
                }
                const statusEl = document.getElementById('status_val');
                if(statusEl && statusEl.textContent !== "SERVER ERR") {
                    statusEl.textContent = "SERVER ERR";
                    statusEl.dataset.state = "SERVER_ERR";
                    statusEl.style.color = "var(--red)";
                }
            }).finally(() => {
                dashboardPollInFlight = false;
            });
    }

    // Commands control a simulation. A request in flight is not confirmation
    // that a command was actually accepted by the backend.
    let lastCommandId = 0;
    async function sendCmd(cmd) {
        const requestId = ++lastCommandId;
        const indicator = document.getElementById('nexusena-command-status');
        const label = document.getElementById('nexusena-command-label');
        const setStatus = (state, text) => {
            if (requestId !== lastCommandId) return;
            if (indicator) indicator.dataset.state = state;
            if (label) label.textContent = text;
        };
        setStatus('pending', 'SENDING ' + cmd + ' · SIMULATED LINE');
        try {
            const response = await fetch('/api/control', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                cache: 'no-store',
                body: JSON.stringify({command: cmd})
            });
            if (!response.ok) throw new Error('Control HTTP ' + response.status);
            const result = await response.json();
            if (result.status === 'ok' && result.applied === true) {
                setStatus('accepted', cmd + ' APPLIED TO SIMULATED LINE');
            } else if (result.mode === 'ESTOP' && cmd === 'START') {
                setStatus('ignored', 'EMERGENCY STOP LATCHED · RESET REQUIRED');
            } else {
                setStatus('ignored', cmd + ' NOT APPLIED · CURRENT MODE: ' + String(result.mode || 'UNKNOWN'));
            }
            setTimeout(update, 50);
        } catch (error) {
            console.error('Simulated command failed:', error);
            setStatus('error', cmd + ' NOT ACCEPTED · CHECK DEMO CONNECTION');
        }
    }

    // 3D hat ikizi yüklenemezse (WebGL yok / CDN erişilemiyor) eski 2D kamera akışına düş.
    window.showLineFallback = function () {
        const img = document.getElementById('twin-fallback');
        if (!img.src) img.src = '/video_feed';
        img.hidden = false;
        const loading = document.getElementById('twin-loading');
        if (loading) loading.hidden = true;
    };
    setTimeout(() => { if (!window.lineTwinReady) window.showLineFallback(); }, 8000);


    // --- Review queue: confirm or correct the predicted defect of rejected units ---
    const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
    const openKnowledge = new Set();      // units whose background reading is expanded
    const knowledgeCache = {};            // defect -> passages

    function knowledgeHtml(defect) {
        const d = knowledgeCache[defect];
        if (!d) return '<div class="kb-box">Loading&hellip;</div>';
        const items = d.passages.map(p => `<div class="kb-item"><b>${p.url ? `<a href="${esc(p.url)}" target="_blank" rel="noopener noreferrer">${esc(p.article)}</a>` : esc(p.article)}</b> &middot; ${esc(p.section)}<br>${esc(p.preview)}</div>`).join('');
        return `<div class="kb-box">${items || 'No related passages.'}<div class="kb-note">Encyclopaedic background from the steel-QC knowledge base (Wikipedia), not plant procedures.</div></div>`;
    }

    function toggleKnowledge(unitId, defect) {
        if (openKnowledge.has(unitId)) openKnowledge.delete(unitId); else openKnowledge.add(unitId);
        if (openKnowledge.has(unitId) && !knowledgeCache[defect]) {
            fetch('/api/defect-knowledge?defect=' + encodeURIComponent(defect)).then(r => r.json()).then(d => { knowledgeCache[defect] = d; loadReview(); }).catch(() => {});
        }
        loadReview();
    }

    function loadReview() {
        fetch('/api/review-queue').then(r => r.json()).then(q => {
            const list = document.getElementById('review-list');
            if (!list) return;
            if (!q.items.length) { list.innerHTML = '<div class="review-empty">No rejected units yet.</div>'; return; }
            list.innerHTML = q.items.map(i => {
                const options = q.classes.map(c => `<option value="${c}">${c.replace(/_/g, ' ')}</option>`).join('');
                const state = i.decision
                    ? `<span class="done">${i.decision === 'confirm' ? '&#10003; confirmed' : '&#9998; ' + i.operator_label.replace(/_/g, ' ')}</span>`
                    : `<button onclick="submitReview('${i.unit_id}','${i.predicted_defect}')">Confirm</button>
                       <select onchange="if(this.value)submitReview('${i.unit_id}',this.value)"><option value="">Correct&hellip;</option>${options}</select>`;
                const info = `<button class="kb-btn" title="Background reading on this defect" onclick="toggleKnowledge('${i.unit_id}','${i.predicted_defect}')">i</button>`;
                const kb = openKnowledge.has(i.unit_id) ? knowledgeHtml(i.predicted_defect) : '';
                return `<div class="review-row"><span class="who">${i.unit_id} &middot; ${i.predicted_defect.replace(/_/g, ' ')}</span>${info}${state}</div>${kb}`;
            }).join('');
        }).catch(() => {});
    }

    function submitReview(unitId, label) {
        fetch('/api/review', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({unit_id: unitId, label: label})
        }).then(loadReview);
    }

    setInterval(loadReview, 4000);
    loadReview();

    setInterval(update, 1000);
    window.onload = initCharts;
</script>
</body>
</html>
"""
