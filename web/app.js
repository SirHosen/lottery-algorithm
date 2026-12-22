/* ==========================================================================
   ALGORITMA ANGKA v2.0 · Audit-Grade Quantitative Dashboard Frontend
   ========================================================================== */

(() => {
  "use strict";

  const POS_NAMES = ["AS (P1)", "KOP (P2)", "KEPALA (P3)", "EKOR (P4)"];
  const BMA_COLORS = [
    "#f59e0b", // Uniform Random (amber - safety anchor)
    "#818cf8", // Pooled+Struct(1.00) (indigo)
    "#22d3ee", // Hier(100)+Struct(0.99) (cyan)
    "#10b981", // Hier(100)+Struct(0.93) (emerald)
    "#f43f5e", // Pooled(0.90) (rose)
  ];

  const appState = {
    overview: null,
    backtest: null,
    modelMode: "bma", // "bma" | "manual"
    alphaMix: 0.05,
    decay: 0.99,
    mPos: "100",
    structural: true,
    twoDMode: "tail",
    fourDMode: "all",
    fourDFilter: "",
    activeTab: "predict",
    ackedSlotKey: null,
    notifiedSlotKey: null,
    lastLookupNum: null,
    overviewSeq: 0,
    evDebounce: null,
    debounceHandle: null,
  };

  /* -------------------- Utilities -------------------- */

  function esc(str) {
    return String(str)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function fmtPct(v, digits = 2) {
    return `${(v * 100).toFixed(digits)}%`;
  }

  function fmtP(p) {
    if (p === null || p === undefined || Number.isNaN(p)) return "--";
    if (p < 1e-4) return p.toExponential(2);
    return p.toFixed(4);
  }

  function fmtBF(val) {
    if (!Number.isFinite(val)) return "∞";
    if (val >= 1e4 || (val > 0 && val < 1e-3)) return val.toExponential(2);
    return val.toFixed(2);
  }

  function tagClass(tag) {
    if (tag.includes("AAAA") || tag.includes("ABAB")) return "tag-amber";
    if (tag.includes("AABB") || tag.includes("AS==KOP")) return "tag-indigo";
    if (tag.includes("3-SAMA") || tag.includes("URUT")) return "tag-cyan";
    if (tag.includes("ABCD")) return "tag-muted";
    return "tag-emerald";
  }

  function renderTags(tags) {
    return tags.map((t) => `<span class="tag ${tagClass(t)}">${esc(t)}</span>`).join("");
  }

  function toast(message, isError = false) {
    const container = document.getElementById("toast-container");
    const el = document.createElement("div");
    el.className = `toast${isError ? " error" : ""}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.25s ease";
      setTimeout(() => el.remove(), 260);
    }, 3800);
  }

  function queryParams() {
    const p = new URLSearchParams({
      mode: appState.modelMode,
      alpha_mix: appState.alphaMix.toFixed(2),
      decay: appState.decay.toFixed(2),
      m_pos: appState.mPos,
      structural: appState.structural ? "true" : "false",
      top: "50",
    });
    return p.toString();
  }

  function heatColor(t) {
    const clamped = Math.max(0, Math.min(1, t));
    if (clamped < 0.5) {
      const u = clamped * 2;
      const r = Math.round(18 + u * (14 - 18));
      const g = Math.round(28 + u * (116 - 28));
      const b = Math.round(48 + u * (144 - 48));
      return `rgb(${r}, ${g}, ${b})`;
    }
    const u = (clamped - 0.5) * 2;
    const r = Math.round(14 + u * (16 - 14));
    const g = Math.round(116 + u * (185 - 116));
    const b = Math.round(144 + u * (129 - 144));
    return `rgb(${r}, ${g}, ${b})`;
  }

  /* -------------------- API Calls -------------------- */

  async function apiJson(url, options = {}) {
    const res = await fetch(url, options);
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  async function loadOverview() {
    const seq = ++appState.overviewSeq;
    try {
      const data = await apiJson(`/api/overview?${queryParams()}`);
      if (seq !== appState.overviewSeq) return;
      appState.overview = data;
      renderAll();
      if (appState.lastLookupNum) {
        runLookup(appState.lastLookupNum);
      }
    } catch (err) {
      if (seq === appState.overviewSeq) {
        toast(`Gagal memuat data: ${err.message}`, true);
      }
    }
  }

  async function loadBacktest(force = false) {
    const startSel = document.getElementById("backtest-start");
    const startVal = startSel ? startSel.value : "40";
    if (
      !force &&
      appState.backtest &&
      String(appState.backtest.start_index) === String(startVal) &&
      Math.abs(Number(appState.backtest.alpha_mix) - appState.alphaMix) < 1e-4
    ) {
      renderBacktest();
      return;
    }
    const tbody = document.getElementById("backtest-tbody");
    tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--text-secondary);padding:24px;">Menjalankan walk-forward backtest out-of-sample, kalibrasi, &amp; benchmark strategi...</td></tr>`;
    try {
      const qs = new URLSearchParams({
        start: String(startVal),
        alpha_mix: appState.alphaMix.toFixed(2),
      });
      const data = await apiJson(`/api/backtest?${qs.toString()}`);
      appState.backtest = data;
      renderBacktest();
    } catch (err) {
      toast(`Gagal menjalankan backtest: ${err.message}`, true);
    }
  }

  async function handleEvalOrAdd(mode) {
    const input = document.getElementById("new-draw-input");
    const raw = input.value.trim();
    if (!/^\d{4}$/.test(raw)) {
      toast("Masukkan tepat 4 digit angka (0000–9999).", true);
      input.focus();
      return;
    }

    const btnEval = document.getElementById("btn-eval-draw");
    const btnAdd = document.getElementById("btn-add-draw");
    btnEval.disabled = true;
    btnAdd.disabled = true;

    try {
      const payload = {
        result: raw,
        mode: appState.modelMode,
        alpha_mix: appState.alphaMix,
        decay: appState.decay,
        m_pos: appState.mPos,
        structural: appState.structural,
      };
      if (mode === "eval") {
        const ev = await apiJson("/api/eval", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        renderEvalBanner(ev, false);
        toast(`Evaluasi dry-run untuk ${raw} selesai (rekap tidak diubah).`);
      } else {
        const resp = await apiJson("/api/add", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        appState.overview = resp.overview;
        appState.backtest = null;
        renderAll();
        renderEvalBanner(resp.evaluation, true, resp.saved, resp.resolved_ledger_count || 0);
        input.value = "";
        ackCurrentSlot();
        const extra = resp.resolved_ledger_count
          ? ` (${resp.resolved_ledger_count} ledger diselesaikan)`
          : "";
        if (resp.ledger_error) {
          toast(`Tersimpan ${resp.saved.pasaran}, namun resolusi ledger gagal: ${resp.ledger_error}`, true);
        } else {
          toast(`Tersimpan: ${resp.saved.pasaran} = ${resp.saved.result}${extra}.`);
        }
      }
    } catch (err) {
      toast(err.message, true);
    } finally {
      btnEval.disabled = false;
      btnAdd.disabled = false;
    }
  }

  async function handleLockLedger() {
    const btn1 = document.getElementById("btn-lock-ledger");
    const btn2 = document.getElementById("btn-lock-ledger-tab");
    if (btn1) btn1.disabled = true;
    if (btn2) btn2.disabled = true;
    try {
      const payload = {
        mode: appState.modelMode,
        alpha_mix: appState.alphaMix,
        decay: appState.decay,
        m_pos: appState.mPos,
        structural: appState.structural,
      };
      const resp = await apiJson("/api/ledger/lock", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (appState.overview) {
        appState.overview.ledger_summary = resp.ledger;
        renderLedger(resp.ledger);
        document.getElementById("tab-ledger-badge").textContent = String(resp.ledger.total_entries);
      }
      toast(`Prediksi ${resp.locked.target_pasaran} dikunci (SHA-256 ${resp.locked.data_sha256.slice(0, 10)}...).`);
    } catch (err) {
      toast(`Gagal mengunci ledger: ${err.message}`, true);
    } finally {
      if (btn1) btn1.disabled = false;
      if (btn2) btn2.disabled = false;
    }
  }

  async function runLookup(numOverride = null) {
    const input = document.getElementById("lookup-input");
    const num = (numOverride !== null ? numOverride : input.value).trim();
    if (numOverride !== null) input.value = num;
    if (!/^\d{4}$/.test(num)) {
      toast("Masukkan 4 digit angka untuk inspeksi (contoh: 6102).", true);
      return;
    }
    try {
      const ev = await apiJson(`/api/lookup?number=${encodeURIComponent(num)}&${queryParams()}`);
      appState.lastLookupNum = num;
      renderLookupResult(ev);
    } catch (err) {
      toast(err.message, true);
    }
  }

  async function computeEV() {
    const fmt = document.getElementById("ev-format").value;
    const payout = Number(document.getElementById("ev-payout").value);
    const probPct = Number(document.getElementById("ev-prob").value);
    if (!Number.isFinite(payout) || payout < 0 || !Number.isFinite(probPct) || probPct < 0 || probPct > 100) {
      document.getElementById("ev-result-box").innerHTML =
        `<div class="reality-note">Masukkan nilai peluang (0–100%) dan pembayaran (&ge; 0) yang valid.</div>`;
      return;
    }
    try {
      const qs = new URLSearchParams({
        format: fmt,
        payout: String(payout),
        prob: (probPct / 100).toFixed(8),
      });
      const res = await apiJson(`/api/ev?${qs.toString()}`);
      const posEv = res.ev_per_stake >= 0;
      document.getElementById("ev-result-box").innerHTML = `
        <div class="eval-grid">
          <div class="eval-stat">
            <div class="eval-stat-label">EV per 1 Stake</div>
            <div class="eval-stat-val mono ${posEv ? "accent-emerald" : "accent-rose"}">${res.ev_per_stake >= 0 ? "+" : ""}${res.ev_per_stake.toFixed(4)}</div>
            <div class="kpi-sub">${posEv ? "Ekspektasi positif (teoretis)" : "Ekspektasi negatif"}</div>
          </div>
          <div class="eval-stat">
            <div class="eval-stat-label">Titik Impas (p*)</div>
            <div class="eval-stat-val mono accent-cyan">${fmtPct(res.breakeven_p, 3)}</div>
            <div class="kpi-sub">Butuh ${res.edge_required_x.toFixed(2)}x baseline</div>
          </div>
          <div class="eval-stat">
            <div class="eval-stat-label">Margin Pembayaran</div>
            <div class="eval-stat-val mono accent-amber">${fmtPct(res.house_margin, 1)}</div>
            <div class="kpi-sub">Baseline acak = ${fmtPct(res.baseline_prob, 2)}</div>
          </div>
        </div>`;
    } catch (err) {
      toast(`Gagal menghitung EV: ${err.message}`, true);
    }
  }

  /* -------------------- Master Render -------------------- */

  function renderAll() {
    const data = appState.overview;
    if (!data) return;

    renderTopbar(data);
    renderPredictKpis(data);
    renderBmaWeightsCard(data);
    renderPosCards(data);
    renderTwoD(data);
    renderTailHeatmap(data);
    renderFourDTable(data);
    renderDiagnostics(data);
    renderLedger(data.ledger_summary);
    renderHistory(data);
    renderLookupQuickPicks(data);

    document.getElementById("footer-model-name").textContent = data.config.name;
  }

  function renderTopbar(data) {
    const { meta, randomness, ledger_summary } = data;
    document.getElementById("meta-count").textContent = `${meta.n_records} periode`;
    document.getElementById("meta-last").textContent = `${meta.last_pasaran} (${meta.last_jam}) · ${meta.last_result}`;
    document.getElementById("meta-next").textContent = `${meta.next_pasaran} · ${meta.next_jam}`;
    document.getElementById("input-target-label").textContent = `${meta.next_pasaran} (${meta.next_jam})`;
    document.getElementById("tab-next-badge").textContent = `P${meta.next_periode}`;
    document.getElementById("tab-hist-badge").textContent = `${meta.n_records}`;
    document.getElementById("tab-ledger-badge").textContent = `${ledger_summary ? ledger_summary.total_entries : 0}`;

    const ml = randomness.multiplicity_ledger || [];
    const mt = randomness.multiple_testing_table || [];
    const basis = ml.length ? ml : mt;
    const nRej = basis.filter((e) => e.rejected_bh).length;
    const verdictEl = document.getElementById("meta-verdict");
    if (!randomness.verdict_is_uniform) {
      verdictEl.textContent = `NON-UNIFORM (${nRej}/${basis.length} BH)`;
      verdictEl.className = "meta-val accent-amber";
    } else {
      verdictEl.textContent = `ACAK / TAK TERDETEKSI`;
      verdictEl.className = "meta-val accent-emerald";
    }

    const driftBadge = document.getElementById("tab-drift-badge");
    driftBadge.classList.toggle("hidden", !randomness.regime.drift_alert);
  }

  /* -------------------- Tab 1: Predict -------------------- */

  function renderPredictKpis(data) {
    const { forecast, meta, randomness, config } = data;
    const lw = forecast.learned_weights;
    const regime = randomness.regime;

    const kpis = [
      {
        label: "Entropi Prediksi (Bits)",
        value: `${forecast.entropy_bits.toFixed(4)}`,
        cls: "accent-cyan",
        sub: `vs acak ${meta.uniform_bits} bits (gain +${forecast.gain_bits_vs_uniform.toFixed(4)} bit)`,
      },
      {
        label: "Ruang Tebak Efektif",
        value: `${Math.round(forecast.effective_space).toLocaleString("id-ID")}`,
        cls: "accent-emerald",
        sub: `dari 10.000 kombinasi (N_efektif = ${forecast.effective_n})`,
      },
      {
        label: "Bobot Pola Struktural",
        value: config.use_structural ? `P(AS=KOP) ${fmtPct(lw.emp_p01, 1)}` : "NONAKTIF",
        cls: config.use_structural ? "accent-amber" : "accent-cyan",
        sub: config.use_structural
          ? `ekstra ABAB ${fmtPct(lw.w_abab, 2)} · AABB ${fmtPct(lw.w_aabb, 2)}`
          : "Mode bias digit murni (tanpa layer pola)",
      },
      {
        label: `Regime ${regime.recent_window} Draw Terakhir`,
        value: regime.drift_alert ? "PERLU PANTAU" : "STABIL",
        cls: regime.drift_alert ? "accent-amber" : "accent-emerald",
        sub: `{0,1,2} terbaru ${fmtPct(regime.recent_012, 1)} vs histori ${fmtPct(regime.all_012, 1)}`,
      },
    ];

    document.getElementById("predict-kpis").innerHTML = kpis
      .map(
        (k) => `
      <div class="kpi-card">
        <span class="kpi-label">${esc(k.label)}</span>
        <span class="kpi-value mono ${k.cls}">${esc(k.value)}</span>
        <span class="kpi-sub">${esc(k.sub)}</span>
      </div>`
      )
      .join("");
  }

  function renderBmaWeightsCard(data) {
    const card = document.getElementById("bma-weights-card");
    const ew = data.forecast.expert_weights || {};
    const entries = Object.entries(ew);
    if (data.config.mode !== "bma" || !entries.length) {
      card.classList.add("hidden");
      return;
    }
    card.classList.remove("hidden");

    const segs = entries
      .map(([name, w], i) => {
        const pct = (w * 100).toFixed(1);
        const label = w >= 0.11 ? `${pct}%` : "";
        return `<div class="bma-seg" style="width:${(w * 100).toFixed(2)}%;background:${BMA_COLORS[i % BMA_COLORS.length]}" title="${esc(name)}: ${pct}%">${label}</div>`;
      })
      .join("");

    const legend = entries
      .map(
        ([name, w], i) => `
        <span class="bma-legend-item">
          <i class="bma-swatch" style="background:${BMA_COLORS[i % BMA_COLORS.length]}"></i>
          <span>${esc(name)}</span>
          <strong class="mono">${(w * 100).toFixed(1)}%</strong>
        </span>`
      )
      .join("");

    document.getElementById("bma-weights-bar").innerHTML = `
      <div class="bma-stack-track">${segs}</div>
      <div class="bma-legend">${legend}</div>`;
  }

  function renderPosCards(data) {
    const ranked = data.forecast.pos_ranked;
    const maxProb = Math.max(...ranked.flat().map((x) => x.prob), 0.18);
    const refPosPct = (0.1 / maxProb) * 100;

    document.getElementById("pos-cards-grid").innerHTML = ranked
      .map((digits, posIdx) => {
        const top3Nums = digits
          .slice(0, 3)
          .map((x) => x.digit)
          .join(" · ");
        const rows = digits
          .map((item, rankIdx) => {
            const w = Math.min(100, (item.prob / maxProb) * 100);
            const cls = rankIdx < 3 ? "top3" : rankIdx < 5 ? "mid2" : "low5";
            return `
              <div class="digit-bar-row" title="Digit ${item.digit}: ${fmtPct(item.prob, 2)} (${item.lift.toFixed(2)}x vs acak)">
                <span class="digit-pill mono">${item.digit}</span>
                <div class="bar-track">
                  <div class="bar-fill ${cls}" style="width:${w.toFixed(1)}%"></div>
                  <div class="bar-ref-line" style="left:${refPosPct.toFixed(1)}%"></div>
                </div>
                <span class="digit-pct mono">${fmtPct(item.prob, 1)}</span>
              </div>`;
          })
          .join("");

        return `
          <div class="pos-card">
            <div class="pos-card-head">
              <span class="pos-title">${esc(POS_NAMES[posIdx])}</span>
              <span class="pos-top3-badge mono">Top 3: ${top3Nums}</span>
            </div>
            ${rows}
          </div>`;
      })
      .join("");
  }

  function renderTwoD(data) {
    const list = appState.twoDMode === "tail" ? data.forecast.top_2d_tail : data.forecast.top_2d_head;
    document.getElementById("twod-top-grid").innerHTML = list
      .slice(0, 20)
      .map(
        (item, idx) => `
      <div class="twod-card ${idx < 6 ? "hot" : ""}">
        <div class="twod-top">
          <span class="twod-num mono">${esc(item.angka)}</span>
          <span class="twod-lift mono">${item.lift.toFixed(2)}x</span>
        </div>
        <div class="twod-prob mono">#${idx + 1} · ${fmtPct(item.prob, 2)}</div>
      </div>`
      )
      .join("");
  }

  function renderTailHeatmap(data) {
    const mat = data.forecast.tail_2d_matrix;
    const flat = mat.flat();
    const minV = Math.min(...flat);
    const maxV = Math.max(...flat);

    let html = `<table class="hm-table"><thead><tr><th>K\\E</th>`;
    for (let c = 0; c < 10; c++) html += `<th>${c}</th>`;
    html += `</tr></thead><tbody>`;

    for (let r = 0; r < 10; r++) {
      html += `<tr><th>${r}</th>`;
      for (let c = 0; c < 10; c++) {
        const val = mat[r][c];
        const t = maxV > minV ? (val - minV) / (maxV - minV) : 0.5;
        const bg = heatColor(t);
        const txtColor = t > 0.62 ? "#041311" : "#dbe7f7";
        const lift = (val / 0.01).toFixed(2);
        html += `<td class="hm-cell" style="background:${bg};color:${txtColor}" title="2D Belakang ${r}${c}: ${fmtPct(val, 3)} (${lift}x vs acak)">${(val * 100).toFixed(1)}</td>`;
      }
      html += `</tr>`;
    }
    html += `</tbody></table>`;
    document.getElementById("tail-2d-heatmap").innerHTML = html;
  }

  function renderFourDTable(data) {
    const { forecast } = data;
    let list = forecast.top_4d_all;
    if (appState.fourDMode === "special") list = forecast.top_4d_special;
    if (appState.fourDMode === "abcd") list = forecast.top_4d_abcd;

    const filter = appState.fourDFilter.trim();
    if (filter) {
      list = list.filter((row) => row.angka.includes(filter));
    }

    const maxProb = list.length ? list[0].prob : 0.001;
    const tbody = document.getElementById("fourd-tbody");

    if (!list.length) {
      tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:24px;">Tidak ada angka Top-${esc(appState.fourDMode)} yang cocok dengan filter "${esc(filter)}". Gunakan tab <strong>Cek &amp; Simulasi 4D</strong> untuk angka mana saja.</td></tr>`;
    } else {
      tbody.innerHTML = list
        .map((row) => {
          const barW = Math.min(100, (row.prob / maxProb) * 100);
          return `
            <tr class="clickable" data-inspect="${esc(row.angka)}" title="Klik untuk inspeksi detail ${esc(row.angka)}">
              <td class="mono">#${row.rank}</td>
              <td><span class="code-4d">${esc(row.angka)}</span></td>
              <td class="mono">${fmtPct(row.prob, 4)}</td>
              <td class="mono accent-emerald">${row.lift.toFixed(2)}x</td>
              <td>
                <div class="bar-track" style="height:10px;min-width:110px">
                  <div class="bar-fill top3" style="width:${barW.toFixed(1)}%"></div>
                </div>
              </td>
              <td>${renderTags(row.tags)}</td>
              <td>${row.seen_before ? '<span class="tag tag-amber">Pernah keluar</span>' : '<span class="tag tag-muted">Belum pernah</span>'}</td>
            </tr>`;
        })
        .join("");
    }

    document.getElementById("reality-note").innerHTML =
      `<strong>Transparansi Probabilistik (Edisi 2.0):</strong> Peringkat #1 memiliki lift <strong>${forecast.top1_lift.toFixed(2)}x</strong> vs acak, namun probabilitas absolut 1 angka tetap <strong>${fmtPct(forecast.top1_prob, 3)}</strong> (entropi ${forecast.entropy_bits.toFixed(2)} bits). Pada pembayaran hipotetis 3.000:1 (4D), dibutuhkan lift konsisten &ge; 3.33x secara out-of-sample untuk mencapai titik impas. Ini adalah instrumen audit &amp; riset statistik, bukan jaminan hasil.`;
  }

  /* -------------------- Eval Banner -------------------- */

  function renderEvalBanner(ev, saved, savedRec = null, resolvedCount = 0) {
    const banner = document.getElementById("eval-banner");
    const win = ev.delta_bits_vs_uniform > 0;
    banner.className = `eval-banner ${win ? "win" : "loss"}`;

    const hitsT1 = ev.pos_details.filter((p) => p.in_top1).length;
    const hitsT3 = ev.pos_details.filter((p) => p.in_top3).length;
    const hitsT5 = ev.pos_details.filter((p) => p.in_top5).length;

    const statusBadge = saved
      ? `<span class="tag tag-emerald">TERSIMPAN · ${esc(savedRec.pasaran)} (${esc(savedRec.tanggal)})</span>`
      : `<span class="tag tag-cyan">DRY-RUN · Rekap Tidak Diubah</span>`;
    const ledgerBadge =
      saved && resolvedCount > 0
        ? `<span class="tag tag-indigo">${resolvedCount} Ledger Resolved</span>`
        : "";

    banner.innerHTML = `
      <div class="eval-head">
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
          <span class="eval-num-badge mono">${esc(ev.result)}</span>
          ${statusBadge}
          ${ledgerBadge}
          <span class="tag ${win ? "tag-emerald" : "tag-rose"}">${win ? "MODEL MENANG" : "UNIFORM UNGGUL"} (${ev.delta_bits_vs_uniform >= 0 ? "+" : ""}${ev.delta_bits_vs_uniform.toFixed(4)} bits)</span>
        </div>
        <button class="btn-icon" id="btn-close-eval">Tutup &times;</button>
      </div>
      <div class="eval-grid">
        <div class="eval-stat">
          <div class="eval-stat-label">Ranking 4D (Pre-Draw)</div>
          <div class="eval-stat-val mono">#${ev.rank_4d.toLocaleString("id-ID")} / 10.000</div>
          <div class="kpi-sub">Top ${ev.percentile_4d.toFixed(2)}% · Lift ${ev.lift_4d.toFixed(2)}x</div>
        </div>
        <div class="eval-stat">
          <div class="eval-stat-label">Surprise &amp; Brier Posisi</div>
          <div class="eval-stat-val mono ${win ? "accent-emerald" : "accent-rose"}">${ev.surprise_bits.toFixed(4)} bits</div>
          <div class="kpi-sub">Brier ${Number(ev.brier_pos_avg || 0).toFixed(4)} (acak 0.9000)</div>
        </div>
        <div class="eval-stat">
          <div class="eval-stat-label">Skor 2D Depan / Belakang</div>
          <div class="eval-stat-val mono">${esc(ev.result.slice(0, 2))} (#${ev.head_2d_rank}) · ${esc(ev.result.slice(2))} (#${ev.tail_2d_rank})</div>
          <div class="kpi-sub">Hit Posisi: T1=${hitsT1}/4 · T3=${hitsT3}/4 · T5=${hitsT5}/4</div>
        </div>
        <div class="eval-stat">
          <div class="eval-stat-label">Pola &amp; Riwayat</div>
          <div style="margin-top:4px">${renderTags(ev.pattern_tags)}</div>
          <div class="kpi-sub">${ev.previous_exact_periods.length ? `Pernah di P${ev.previous_exact_periods.join(", P")}` : `Baru · Hamming ${ev.hamming_to_last}/4 dr ${ev.last_result}`}</div>
        </div>
      </div>
      <div class="eval-pos-strip">
        ${ev.pos_details
          .map((p) => {
            const cls = p.in_top3 ? "tag-emerald" : p.in_top5 ? "tag-cyan" : "tag-muted";
            return `
              <div class="eval-pos-cell">
                <div>
                  <div class="meta-label">${esc(POS_NAMES[p.pos])}</div>
                  <div class="mono" style="font-size:15px;font-weight:700">Digit ${p.digit} <span style="font-size:12px;color:var(--text-secondary)">(${fmtPct(p.prob, 1)})</span></div>
                </div>
                <span class="tag ${cls}">#${p.rank}/10</span>
              </div>`;
          })
          .join("")}
      </div>`;

    document.getElementById("btn-close-eval").addEventListener("click", () => {
      banner.classList.add("hidden");
    });
  }

  /* -------------------- Tab 2: Audit Edisi 2.0 & Regime -------------------- */

  function renderDiagnostics(data) {
    const r = data.randomness;

    // 0. Data Quality Strip (Lampiran B)
    const dq = r.data_quality;
    if (dq) {
      document.getElementById("dq-strip").innerHTML = `
        <span class="tag ${dq.quality_ok ? "tag-emerald" : "tag-rose"}">${dq.quality_ok ? "DATA VALID" : "PERLU CEK DATA"}</span>
        <span><strong>Rentang:</strong> <span class="mono">${esc(dq.period_range)}</span> (${esc(dq.date_range)})</span>
        <span><strong>Nol-depan terjaga:</strong> <span class="mono">${dq.leading_zero_preserved_count}</span> string</span>
        <span><strong>Celah periode:</strong> <span class="mono">${dq.period_gaps.length}</span></span>
        <span><strong>Baris rusak:</strong> <span class="mono">${dq.malformed_lines.length}</span></span>
        <span><strong>SHA-256:</strong> <span class="mono">${esc(String(dq.sha256 || "").slice(0, 16))}…</span></span>`;
    }

    // 1. Verdict Banner
    document.getElementById("verdict-banner").innerHTML = `
      <div class="verdict-title">
        <span class="tag ${r.verdict_is_uniform ? "tag-emerald" : "tag-amber"}" style="font-size:12px;padding:4px 10px">
          ${r.verdict_is_uniform ? "KONSISTEN DENGAN ACAK" : "BUKAN ACAK UNIFORM"}
        </span>
        <span class="tag ${r.verdict_is_deterministic ? "tag-rose" : "tag-cyan"}" style="font-size:12px;padding:4px 10px">
          ${r.verdict_is_deterministic ? "ADA KANDIDAT RUMUS EKSPLORATIF" : "TIDAK DITEMUKAN RUMUS SEDERHANA"}
        </span>
        <span>Kesimpulan Audit Edisi 2.0 (${r.n_records} Periode)</span>
      </div>
      <ul class="verdict-list">
        ${r.verdict_summary.map((s) => `<li>${esc(s)}</li>`).join("")}
      </ul>`;

    // 2. Multiple Testing Table (Bonferroni / Holm / BH)
    const mt = r.multiple_testing_table || [];
    const ml = r.multiplicity_ledger || [];
    const nBh = mt.filter((e) => e.rejected_bh).length;
    const nBonf = mt.filter((e) => e.rejected_bonf).length;
    const nMlBh = ml.filter((e) => e.rejected_bh).length;
    const mlSuffix = ml.length ? ` · Family penuh: ${nMlBh}/${ml.length} BH` : "";
    document.getElementById("mt-summary-chip").textContent = `${nBh}/${mt.length} Kanonik (BH) · ${nBonf}/${mt.length} (Bonf)${mlSuffix}`;
    document.getElementById("mt-tbody").innerHTML = mt
      .map(
        (e) => `
      <tr>
        <td><strong>${esc(e.name)}</strong></td>
        <td><span class="tag tag-muted">${esc(e.category)}</span></td>
        <td class="mono">${esc(e.statistic)}</td>
        <td class="num">${fmtP(e.p_raw)}</td>
        <td class="num">${fmtP(e.p_bonferroni)}</td>
        <td class="num">${fmtP(e.p_holm)}</td>
        <td class="num ${e.rejected_bh ? "accent-amber" : ""}">${fmtP(e.p_bh)}</td>
        <td>${e.rejected_bh ? '<span class="tag tag-amber">TOLAK H0</span>' : '<span class="tag tag-muted">normal</span>'}</td>
      </tr>`
      )
      .join("");

    // 3. Bayes Factor Card
    const bf = r.bayes_factor;
    if (bf) {
      const sensRows = bf.sensitivity
        .map(
          (s) => `
          <div class="seq-row">
            <span class="seq-key mono">Prior Dir(α=${s.alpha0})</span>
            <span class="seq-val mono ${s.log10_bf10 > 2 ? "accent-amber" : ""}">log10(BF10) = ${s.log10_bf10 >= 0 ? "+" : ""}${s.log10_bf10.toFixed(3)}</span>
          </div>`
        )
        .join("");
      document.getElementById("bf-box").innerHTML = `
        <div class="eval-stat" style="margin-bottom:10px">
          <div class="eval-stat-label">log10(BF10) pada Prior Dir(1,…,1)</div>
          <div class="eval-stat-val mono ${bf.log10_bf10 > 2 ? "accent-amber" : "accent-emerald"}">${bf.log10_bf10 >= 0 ? "+" : ""}${bf.log10_bf10.toFixed(3)}</div>
          <div class="kpi-sub">BF10 = ${fmtBF(bf.bf10)} · BF01 = ${fmtBF(bf.bf01)}</div>
        </div>
        <div style="font-size:12px;color:var(--text-secondary);margin-bottom:8px">${esc(bf.interpretation)}</div>
        ${sensRows}`;
    }

    // 4. Power & MDE Card
    const pa = r.power_analysis;
    if (pa) {
      const scRows = pa.scenarios
        .map(
          (sc) => `
          <div class="seq-row">
            <span class="seq-key mono">p1=${sc.p1.toFixed(2)} (w=${sc.w.toFixed(3)})</span>
            <span class="seq-val mono">${(sc.power_pos_at_n * 100).toFixed(1)}% pos · n80=${sc.n_draws_needed_80pct_pos}</span>
          </div>`
        )
        .join("");
      document.getElementById("power-box").innerHTML = `
        <div class="eval-stat" style="margin-bottom:10px">
          <div class="eval-stat-label">Cohen's w Global Teramati</div>
          <div class="eval-stat-val mono accent-cyan">${pa.cohens_w_global.toFixed(4)}</div>
          <div class="kpi-sub">MDE (80% daya): pos w=${pa.mde_w_per_pos_80pct.toFixed(3)} · 4n w=${pa.mde_w_global_80pct.toFixed(3)}</div>
        </div>
        <div style="font-size:11.5px;color:var(--text-muted);margin-bottom:6px">Daya mendeteksi 1 digit bias (α=5%, df=9):</div>
        ${scRows}`;
    }

    // 5. Modulo Bias 8-bit & Birthday Paradox Card
    const mb = r.modulo_bias_check;
    if (mb) {
      const modConsistent = mb.consistent_with_8bit_modulo !== undefined
        ? Boolean(mb.consistent_with_8bit_modulo)
        : Boolean(mb.explained_by_8bit_modulo);
      const modText = modConsistent
        ? (mb.explained_by_8bit_modulo
            ? "Konsisten null 10-bin modulo 8-bit (bukan bukti kausasi)"
            : "Tidak berbeda dari null 10-bin modulo 8-bit")
        : "TIDAK konsisten dengan null 10-bin modulo 8-bit";
      const modGofSub = Number.isFinite(mb.chi2_8bit_modulo)
        ? ` · GOF 10-bin χ²=${mb.chi2_8bit_modulo.toFixed(2)}, p=${fmtP(mb.p_value_8bit_modulo)}`
        : "";
      document.getElementById("modulo-bday-box").innerHTML = `
        <div class="eval-stat" style="margin-bottom:10px">
          <div class="eval-stat-label">Porsi Digit 0–5 vs 6–9</div>
          <div class="eval-stat-val mono">${fmtPct(mb.pct_0_5, 2)} <span style="font-size:12px;color:var(--text-secondary)">(rasio ${mb.ratio_per_digit_05_vs_69.toFixed(3)}x)</span></div>
          <div class="kpi-sub">Teori 8-bit mod 10: 60.94% (rasio 1.040x)${esc(modGofSub)}</div>
        </div>
        <div style="margin-bottom:10px">
          <span class="tag ${modConsistent ? "tag-emerald" : "tag-amber"}">
            ${esc(modText)}
          </span>
        </div>
        <div class="seq-row">
          <span class="seq-key">Peluang ≥1 ulang (Ulang Tahun)</span>
          <span class="seq-val mono accent-cyan">${fmtPct(r.birthday_prob_any_repeat || 0, 1)}</span>
        </div>
        <div class="seq-row">
          <span class="seq-key">Duplikat 4D Aktual</span>
          <span class="seq-val mono">${r.duplicate_pairs} pasang (teori ${r.expected_duplicate_pairs})</span>
        </div>`;
    }

    // 6. Global Digit Chart with Wilson 95% CI error bars
    document.getElementById("global-chi2-sub").textContent =
      `Chi-Square = ${r.global_chi2.toFixed(2)} (df=9, p = ${fmtP(r.global_p)}) · Total ${r.n_records * 4} digit · Garis vertikal = Wilson 95% CI`;
    renderGlobalDigitChart(r.global_digit_counts, r.n_records * 4, r.digit_ci_stats || []);

    // 7. Position Frequency Heatmap
    document.getElementById("homogeneity-sub").textContent =
      `Uji homogenitas 4×10: chi2 = ${r.homogeneity_chi2.toFixed(2)}, df = ${r.homogeneity_df}, p = ${r.homogeneity_p.toFixed(4)} (${r.homogeneity_p > 0.05 ? "bias antar posisi serupa" : "bias antar posisi berbeda"})`;
    renderPosFreqHeatmap(r);

    // 8. Exact Digit Sum Bell Curve + Multiset/Parity
    renderDigitSumAndParity(r);

    // 9. Regime Shift Section
    renderRegimeSection(r.regime);

    // 10. Runs & Ljung-Box + Transition MC + Debiased MI
    renderRunsAndSequential(r);

    // 11. Structural Patterns Table
    document.getElementById("structural-tbody").innerHTML = r.structural_patterns
      .map((st) => {
        const badgeCls =
          st.p_value < 0.005 ? "tag-amber" : st.p_value < 0.05 ? "tag-cyan" : "tag-muted";
        const label = st.p_value < 0.005 ? "SANGAT KUAT" : st.p_value < 0.05 ? "SIGNIFIKAN" : "Normal";
        return `
          <tr>
            <td>${esc(st.name)}</td>
            <td class="num">${st.observed}</td>
            <td class="num">${st.expected.toFixed(2)}</td>
            <td class="num">${st.ratio.toFixed(2)}x</td>
            <td class="num">${fmtP(st.p_value)}</td>
            <td><span class="tag ${badgeCls}">${st.direction} · ${label}</span></td>
          </tr>`;
      })
      .join("");

    // 12. Monte Carlo + Duplicates + Bigrams
    const mcEntries = Object.entries(r.monte_carlo_control);
    document.getElementById("mc-cards-box").innerHTML = `
      <div class="mc-grid">
        ${mcEntries
          .map(([name, val]) => {
            const sig = val.p_value < 0.05;
            return `
              <div class="mc-item">
                <div class="meta-label">${esc(name)}</div>
                <div class="mono" style="font-size:17px;font-weight:700;margin:3px 0">
                  ${Math.round(val.observed)} <span style="font-size:12px;color:var(--text-secondary)">vs eksp ${val.emp_indep_mean.toFixed(2)}</span>
                </div>
                <span class="tag ${sig ? "tag-amber" : "tag-muted"}">MC 1-sisi p = ${val.p_value.toFixed(4)} ${sig ? "· eksploratif p<0.05" : ""}</span>
              </div>`;
          })
          .join("")}
      </div>`;

    const dupHtml = r.exact_duplicates.length
      ? r.exact_duplicates
          .map((d) => `<span class="tag tag-amber mono">${esc(d.result)} (P${d.periods.join(", P")})</span>`)
          .join("")
      : `<span class="tag tag-muted">Belum ada duplikat eksak</span>`;

    const bgHtml = r.top_bigrams
      .slice(0, 10)
      .map((b) => `<span class="tag tag-cyan mono">${esc(b.pair)}:${b.count}</span>`)
      .join("");

    document.getElementById("dups-bigrams-box").innerHTML = `
      <div style="font-size:12.5px;color:var(--text-secondary);margin-bottom:6px">
        Duplikat 4D: <strong class="mono" style="color:var(--text-primary)">${r.duplicate_pairs}</strong> pasang (teori ${r.expected_duplicate_pairs}) · Hamming &le;1: <strong class="mono" style="color:var(--text-primary)">${r.hamming_le1_pairs}</strong> (teori ${r.expected_hamming_le1})
      </div>
      <div style="margin-bottom:10px">${dupHtml}</div>
      <div style="font-size:12.5px;color:var(--text-secondary);margin-bottom:6px">
        Bigram bersebelahan: <strong class="mono" style="color:var(--text-primary)">chi2=${r.bigram_chi2}</strong> (p=${fmtP(r.bigram_p)})
      </div>
      <div>${bgHtml}</div>`;

    // 13. Shift Jam Stats
    if (r.shift_stats) {
      const ss = r.shift_stats;
      document.getElementById("shift-homogeneity-sub").textContent =
        `Homogenitas 4 shift×10 digit: chi2=${ss.homogeneity_chi2.toFixed(2)}, df=${ss.homogeneity_df}, p=${ss.homogeneity_p.toFixed(4)}`;
      document.getElementById("shift-tbody").innerHTML = ss.shifts
        .map(
          (sh) => `
        <tr>
          <td><strong>${esc(sh.name)}</strong></td>
          <td class="mono">${esc(sh.window)}</td>
          <td class="num">${sh.n}</td>
          <td class="num ${sh.share_012 >= 0.42 ? "accent-emerald" : ""}">${fmtPct(sh.share_012, 1)}</td>
          <td class="num">${fmtPct(sh.p01_rate, 1)}</td>
          <td class="num ${sh.abab_count >= 3 ? "accent-amber" : ""}"><strong>${sh.abab_count}</strong></td>
          <td class="num ${sh.p_value < 0.05 ? "accent-amber" : ""}">${fmtP(sh.p_value)}</td>
        </tr>`
        )
        .join("");
    }

    // 14. Daily Stationarity Table
    document.getElementById("daily-tbody").innerHTML = r.draws_per_day
      .map(
        (d) => `
      <tr>
        <td class="mono">${esc(d.tanggal)}</td>
        <td>${esc(d.hari)}</td>
        <td class="num">${d.n}</td>
        <td class="num ${d.share_012 >= 0.35 ? "accent-emerald" : ""}">${fmtPct(d.share_012, 1)}</td>
        <td class="num ${d.share_345 <= 0.25 ? "accent-rose" : ""}">${fmtPct(d.share_345, 1)}</td>
        <td class="num">${d.p01}</td>
        <td class="num">${d.abab}</td>
      </tr>`
      )
      .join("");
  }

  function renderGlobalDigitChart(counts, totalDigits, ciStats) {
    const W = 560;
    const H = 235;
    const pad = { top: 24, right: 16, bottom: 32, left: 38 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const maxProp = Math.max(
      ...counts.map((c) => c / totalDigits),
      ...ciStats.map((s) => s.wilson_hi || 0),
      0.16
    );
    const yScale = (prop) => pad.top + plotH - (prop / (maxProp * 1.08)) * plotH;
    const yRef = yScale(0.10);
    const barGap = 8;
    const barW = (plotW - barGap * 9) / 10;

    let bars = "";
    counts.forEach((cnt, d) => {
      const prop = cnt / totalDigits;
      const x = pad.left + d * (barW + barGap);
      const cx = x + barW / 2;
      const y = yScale(prop);
      const h = pad.top + plotH - y;
      const ci = ciStats[d];
      const fill = prop >= 0.12 ? "#10b981" : prop <= 0.08 ? "#f43f5e" : "#22d3ee";

      let errLine = "";
      let tipExtra = "";
      if (ci) {
        const yLo = yScale(ci.wilson_lo);
        const yHi = yScale(ci.wilson_hi);
        errLine = `
          <line x1="${cx.toFixed(1)}" y1="${yHi.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${yLo.toFixed(1)}" stroke="#eef2f9" stroke-width="1.5" opacity="0.8" />
          <line x1="${(cx - 4).toFixed(1)}" y1="${yHi.toFixed(1)}" x2="${(cx + 4).toFixed(1)}" y2="${yHi.toFixed(1)}" stroke="#eef2f9" stroke-width="1.5" opacity="0.8" />
          <line x1="${(cx - 4).toFixed(1)}" y1="${yLo.toFixed(1)}" x2="${(cx + 4).toFixed(1)}" y2="${yLo.toFixed(1)}" stroke="#eef2f9" stroke-width="1.5" opacity="0.8" />`;
        tipExtra = ` | Wilson 95%: [${fmtPct(ci.wilson_lo, 1)}–${fmtPct(ci.wilson_hi, 1)}] | p_BH=${fmtP(ci.p_bh)}`;
      }
      bars += `
        <g>
          <title>Digit ${d}: ${cnt}x (${fmtPct(prop, 2)})${tipExtra}</title>
          <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="4" fill="${fill}" opacity="0.88" />
          ${errLine}
          <text x="${cx.toFixed(1)}" y="${(ci ? yScale(ci.wilson_hi) - 5 : y - 5).toFixed(1)}" text-anchor="middle" fill="#cbd5e1" font-size="10" font-family="monospace">${cnt}</text>
          <text x="${cx.toFixed(1)}" y="${(H - 12).toFixed(1)}" text-anchor="middle" fill="#94a3b8" font-size="11.5" font-weight="700" font-family="monospace">${d}</text>
        </g>`;
    });

    document.getElementById("global-digit-chart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Grafik frekuensi digit 0 sampai 9 dengan Wilson 95% CI">
        <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="#2d3e5e" stroke-width="1" />
        <line x1="${pad.left}" y1="${yRef.toFixed(1)}" x2="${W - pad.right}" y2="${yRef.toFixed(1)}" stroke="#f59e0b" stroke-width="1.4" stroke-dasharray="5 4" />
        <text x="${W - pad.right}" y="${(yRef - 5).toFixed(1)}" text-anchor="end" fill="#f59e0b" font-size="10" font-family="monospace">Acak 10%</text>
        ${bars}
      </svg>`;
  }

  function renderPosFreqHeatmap(r) {
    const allCounts = r.pos_digit_counts.flat();
    const minC = Math.min(...allCounts);
    const maxC = Math.max(...allCounts);

    let html = `<table class="pos-freq-table"><thead><tr><th>Posisi</th>`;
    for (let d = 0; d < 10; d++) html += `<th>${d}</th>`;
    html += `<th>p-val</th></tr></thead><tbody>`;

    r.pos_digit_counts.forEach((row, posIdx) => {
      const pv = r.pos_chi2_p[posIdx].p_value;
      html += `<tr><td class="pos-freq-label">${esc(POS_NAMES[posIdx])}</td>`;
      row.forEach((cnt, d) => {
        const t = maxC > minC ? (cnt - minC) / (maxC - minC) : 0.5;
        const bg = heatColor(t);
        const fg = t > 0.62 ? "#041311" : "#e2e8f0";
        html += `<td style="background:${bg};color:${fg}" title="${POS_NAMES[posIdx]} Digit ${d}: ${cnt}x">${cnt}</td>`;
      });
      html += `<td style="color:${pv < 0.05 ? "var(--amber)" : "var(--text-secondary)"};font-weight:700">${pv.toFixed(3)}</td></tr>`;
    });

    html += `</tbody></table>`;
    document.getElementById("pos-freq-heatmap").innerHTML = html;
  }

  function renderDigitSumAndParity(r) {
    const ds = r.digit_sum_test;
    if (ds) {
      document.getElementById("digitsum-sub").textContent =
        `χ² = ${ds.chi2} (df=${ds.df}, p = ${fmtP(ds.p_value)}) · Rata-rata aktual ${ds.mean_obs} vs teori ${ds.mean_theory} (SD ${ds.sd_theory})`;
      const bins = ds.bins;
      const W = 540;
      const H = 225;
      const pad = { top: 24, right: 16, bottom: 34, left: 36 };
      const plotW = W - pad.left - pad.right;
      const plotH = H - pad.top - pad.bottom;
      const maxVal = Math.max(...bins.flatMap((b) => [b.observed, b.expected]), 10) * 1.15;
      const grpW = plotW / bins.length;
      const bw = grpW * 0.34;

      const content = bins
        .map((b, i) => {
          const gx = pad.left + i * grpW;
          const hObs = (b.observed / maxVal) * plotH;
          const hExp = (b.expected / maxVal) * plotH;
          const yObs = pad.top + plotH - hObs;
          const yExp = pad.top + plotH - hExp;
          return `
            <g>
              <title>Jumlah ${b.label}: Obs=${b.observed} vs Eksak=${b.expected}</title>
              <rect x="${(gx + grpW * 0.14).toFixed(1)}" y="${yObs.toFixed(1)}" width="${bw.toFixed(1)}" height="${hObs.toFixed(1)}" rx="3" fill="#22d3ee" />
              <rect x="${(gx + grpW * 0.52).toFixed(1)}" y="${yExp.toFixed(1)}" width="${bw.toFixed(1)}" height="${hExp.toFixed(1)}" rx="3" fill="#f59e0b" opacity="0.65" />
              <text x="${(gx + grpW * 0.14 + bw / 2).toFixed(1)}" y="${(yObs - 4).toFixed(1)}" text-anchor="middle" fill="#cbd5e1" font-size="9.5" font-family="monospace">${b.observed}</text>
              <text x="${(gx + grpW / 2).toFixed(1)}" y="${(H - 12).toFixed(1)}" text-anchor="middle" fill="#94a3b8" font-size="10.5" font-family="monospace">${esc(b.label)}</text>
            </g>`;
        })
        .join("");

      document.getElementById("digitsum-chart").innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Distribusi jumlah digit dibandingkan ekspektasi eksak">
          <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="#2d3e5e" stroke-width="1" />
          <text x="${pad.left}" y="14" fill="#22d3ee" font-size="10.5" font-weight="700">■ Aktual (Obs)</text>
          <text x="${pad.left + 100}" y="14" fill="#f59e0b" font-size="10.5" font-weight="700">■ Teori Eksak (E)</text>
          ${content}
        </svg>`;
    }

    const pm = r.pattern_multiset_test;
    const oe = r.odd_even_test;
    const bs = r.big_small_test;
    if (pm && oe && bs) {
      const pmRows = pm.categories
        .map(
          (c) => `
          <div class="mini-bar-row">
            <span>${esc(c.label)}</span>
            <div class="bar-track" style="height:10px">
              <div class="bar-fill ${c.observed > c.expected * 1.3 ? "top3" : "mid2"}" style="width:${Math.min(100, (c.observed / Math.max(c.observed, c.expected, 1)) * 100).toFixed(1)}%"></div>
            </div>
            <span class="mono" style="text-align:right">${c.observed} / ${c.expected.toFixed(1)}</span>
          </div>`
        )
        .join("");

      document.getElementById("multiset-parity-box").innerHTML = `
        <div class="mini-title">Pola Multiset (χ²=${pm.chi2}, p=${fmtP(pm.p_value)})</div>
        ${pmRows}
        <div class="seq-row" style="margin-top:10px">
          <span class="seq-key">Banyak Digit Ganjil (0–4 vs Bin(4, 0.5))</span>
          <span class="seq-val mono ${oe.p_value < 0.05 ? "accent-amber" : ""}">χ²=${oe.chi2}, p=${fmtP(oe.p_value)}</span>
        </div>
        <div class="seq-row">
          <span class="seq-key">Banyak Digit Besar ≥5 (0–4 vs Bin(4, 0.5))</span>
          <span class="seq-val mono ${bs.p_value < 0.05 ? "accent-amber" : ""}">χ²=${bs.chi2}, p=${fmtP(bs.p_value)}</span>
        </div>`;
    }
  }

  function renderRegimeSection(regime) {
    const chip = document.getElementById("regime-status-chip");
    const shiftP = regime.shift_012_p !== undefined ? regime.shift_012_p : regime.recent_p;
    const shiftZ = regime.shift_012_z !== undefined ? `z=${regime.shift_012_z >= 0 ? "+" : ""}${regime.shift_012_z}, ` : "";
    if (regime.drift_alert) {
      chip.textContent = `PERGESERAN TERDETEKSI · ${shiftZ}p(${regime.recent_window} draw vs sebelumnya) = ${fmtP(shiftP)}`;
      chip.className = "status-chip tag-amber";
    } else {
      chip.textContent = `POLA HISTORIS STABIL · ${shiftZ}p(${regime.recent_window} draw vs sebelumnya) = ${fmtP(shiftP)}`;
      chip.className = "status-chip tag-emerald";
    }

    const blocks = regime.blocks;
    const W = 580;
    const H = 220;
    const pad = { top: 22, right: 20, bottom: 36, left: 42 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const yMin = 0.05;
    const yMax = 0.62;

    const xOf = (i) =>
      blocks.length > 1 ? pad.left + (i / (blocks.length - 1)) * plotW : pad.left + plotW / 2;
    const yOf = (v) => pad.top + plotH - ((Math.max(yMin, Math.min(yMax, v)) - yMin) / (yMax - yMin)) * plotH;

    const pts012 = blocks.map((b, i) => `${xOf(i).toFixed(1)},${yOf(b.share_012).toFixed(1)}`).join(" ");
    const pts345 = blocks.map((b, i) => `${xOf(i).toFixed(1)},${yOf(b.share_345).toFixed(1)}`).join(" ");
    const y30 = yOf(0.30);

    const gridLines = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
      .map((v) => {
        const y = yOf(v);
        const isRef = v === 0.3;
        return `
          <line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}"
            stroke="${isRef ? "#f59e0b" : "#1f2b42"}" stroke-width="${isRef ? 1.4 : 1}" ${isRef ? 'stroke-dasharray="5 4"' : ""} />
          <text x="${pad.left - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="${isRef ? "#f59e0b" : "#64748f"}" font-size="10" font-family="monospace">${Math.round(v * 100)}%</text>`;
      })
      .join("");

    const dots = blocks
      .map((b, i) => {
        const x = xOf(i);
        return `
          <g>
            <circle cx="${x.toFixed(1)}" cy="${yOf(b.share_012).toFixed(1)}" r="4" fill="#10b981"><title>${b.label} (n=${b.n}): {0,1,2}=${fmtPct(b.share_012, 1)}, chi2=${b.chi2}, p=${fmtP(b.p_value)}</title></circle>
            <circle cx="${x.toFixed(1)}" cy="${yOf(b.share_345).toFixed(1)}" r="4" fill="#f43f5e"><title>${b.label} (n=${b.n}): {3,4,5}=${fmtPct(b.share_345, 1)}</title></circle>
            <text x="${x.toFixed(1)}" y="${(H - 12).toFixed(1)}" text-anchor="middle" fill="#94a3b8" font-size="9.2" font-family="monospace">${b.label.replace("P", "")}</text>
          </g>`;
      })
      .join("");

    document.getElementById("regime-chart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Grafik pergeseran regime per blok 20 periode">
        ${gridLines}
        <polyline fill="none" stroke="#10b981" stroke-width="2.4" points="${pts012}" />
        <polyline fill="none" stroke="#f43f5e" stroke-width="2.4" points="${pts345}" />
        ${dots}
        <text x="${pad.left + 6}" y="14" fill="#10b981" font-size="10.5" font-weight="700">● Share {0,1,2}</text>
        <text x="${pad.left + 115}" y="14" fill="#f43f5e" font-size="10.5" font-weight="700">● Share {3,4,5}</text>
        <text x="${W - pad.right}" y="${(y30 - 5).toFixed(1)}" text-anchor="end" fill="#f59e0b" font-size="9.5" font-family="monospace">Teori Acak 30%</text>
      </svg>`;

    document.getElementById("recent-window-title").textContent =
      `${regime.recent_window} Draw Terakhir (${regime.recent_range}) vs Histori`;
    const sortedDelta = [...regime.recent_vs_all].sort((a, b) => b.diff_pct - a.diff_pct);
    document.getElementById("recent-delta-grid").innerHTML = sortedDelta
      .map((item) => {
        const up = item.diff_pct >= 0;
        const cls = item.diff_pct >= 0.04 ? "accent-emerald" : item.diff_pct <= -0.04 ? "accent-rose" : "";
        return `
          <div class="delta-item">
            <div>
              <span class="mono" style="font-size:15px;font-weight:800">Digit ${item.digit}</span>
              <div style="font-size:11px;color:var(--text-muted)">Baru: ${item.recent_count}x (${fmtPct(item.recent_pct, 1)}) · Hist: ${fmtPct(item.all_pct, 1)}</div>
            </div>
            <span class="mono ${cls}" style="font-weight:700">${up ? "+" : ""}${(item.diff_pct * 100).toFixed(1)}%</span>
          </div>`;
      })
      .join("");
  }

  function renderRunsAndSequential(r) {
    const rlb = r.runs_ljung_box_pos || [];
    const fmtRunsCells = (info) => {
      if (info.estimable === false) {
        return `<td class="num" title="Tidak dapat diestimasi (deret konstan)">N/A</td><td class="num" title="Tidak dapat diestimasi (deret konstan)">t/d</td>`;
      }
      return `<td class="num">${info.runs} (z=${info.z >= 0 ? "+" : ""}${info.z})</td><td class="num ${info.p_value < 0.05 ? "accent-amber" : ""}">${fmtP(info.p_value)}</td>`;
    };
    const fmtLbCells = (info) => {
      if (info.estimable === false) {
        return `<td class="num" title="Tidak dapat diestimasi (deret konstan)">N/A</td><td class="num" title="Tidak dapat diestimasi (deret konstan)">t/d</td>`;
      }
      return `<td class="num">Q=${info.q}</td><td class="num ${info.p_value < 0.05 ? "accent-amber" : ""}">${fmtP(info.p_value)}</td>`;
    };
    document.getElementById("runs-lb-tbody").innerHTML = rlb
      .map(
        (row) => `
      <tr>
        <td><strong>${esc(row.position)}</strong></td>
        ${fmtRunsCells(row.runs_big)}
        ${fmtRunsCells(row.runs_odd)}
        ${fmtLbCells(row.lb_big)}
        ${fmtLbCells(row.lb_odd)}
      </tr>`
      )
      .join("");

    const lt = r.lag1_transition_mc;
    const deb = (r.mi_lag1_debiased_bits || [])
      .map((x) => `${x.pair}: ${x.debiased_bits.toFixed(3)}b (raw ${x.raw_bits.toFixed(3)} − bias ${x.plugin_bias_bits.toFixed(3)})`)
      .join(" · ");

    const bestLin = r.best_linear_digit_rules.length
      ? `${r.best_linear_digit_rules[0].rule} (${fmtPct(r.best_linear_digit_rules[0].rate, 1)})`
      : "Tidak ada yang signifikan";

    document.getElementById("sequential-box").innerHTML = `
      ${lt ? `<div class="seq-row"><span class="seq-key">Transisi 10×10 Lag-1 (${esc(lt.position)}, rata² E/sel=${lt.avg_expected_cell})</span><span class="seq-val mono">χ²=${lt.chi2}, p_MC=${lt.p_monte_carlo.toFixed(4)} (${lt.mc_runs} permutasi)</span></div>` : ""}
      <div class="seq-row"><span class="seq-key">Scan Permutasi MI (${r.mi_scan_total_tests || 0} pasangan lag 1/2/3/4/24)</span><span class="seq-val mono ${(r.mi_scan_bh_sig || []).length ? "accent-amber" : "accent-emerald"}">${(r.mi_scan_bh_sig || []).length} bertahan koreksi BH q=5%</span></div>
      <div class="seq-row"><span class="seq-key">MI Lag-1 Terkoreksi Miller–Madow (bit)</span><span class="seq-val mono" style="font-size:11.5px">${esc(deb)}</span></div>
      <div class="seq-row"><span class="seq-key">Kandidat LCG (a·X + c) mod 10000</span><span class="seq-val mono ${r.lcg_candidates.length ? "accent-amber" : "accent-emerald"}">${r.lcg_candidates.length ? `${r.lcg_candidates.length} kandidat` : "TIDAK ADA"}</span></div>
      <div class="seq-row"><span class="seq-key">Aturan Linier Modular Terbaik</span><span class="seq-val mono">${esc(bestLin)}</span></div>`;
  }

  /* -------------------- Tab 3: Backtest, Strategy & EV -------------------- */

  function renderBacktest() {
    const bt = appState.backtest;
    if (!bt) return;

    const models = bt.models;
    const bestBits = Math.min(...models.map((m) => m.avg_bits));

    document.getElementById("backtest-tbody").innerHTML = models
      .map((m) => {
        const isBest = Math.abs(m.avg_bits - bestBits) < 1e-6;
        const gainStr =
          m.gain_ci95_half > 0
            ? `${m.gain_bits_vs_uniform >= 0 ? "+" : ""}${m.gain_bits_vs_uniform.toFixed(3)} ±${m.gain_ci95_half.toFixed(3)}`
            : `${m.gain_bits_vs_uniform.toFixed(3)} (base)`;
        const zpStr = m.gain_ci95_half > 0 ? `z=${m.gain_z >= 0 ? "+" : ""}${m.gain_z.toFixed(2)} / p=${fmtP(m.gain_p_value)}` : "—";
        const t3ci = m.pos_top3_ci95 ? `[${fmtPct(m.pos_top3_ci95[0], 0)}–${fmtPct(m.pos_top3_ci95[1], 0)}]` : "";
        return `
          <tr style="${isBest ? "background:rgba(16,185,129,0.09)" : ""}">
            <td><strong>${esc(m.model_name)}</strong> ${isBest ? '<span class="tag tag-emerald">TERBAIK</span>' : ""}</td>
            <td class="num">${m.avg_bits.toFixed(4)}</td>
            <td class="num ${m.gain_bits_vs_uniform > 0 ? "accent-emerald" : ""}">${gainStr}</td>
            <td class="num ${m.gain_p_value < 0.05 ? "accent-emerald" : ""}">${zpStr}</td>
            <td class="num">${m.brier_pos_avg.toFixed(4)}</td>
            <td class="num">${fmtPct(m.pos_top3, 1)} <span style="font-size:10.5px;color:var(--text-muted)">${t3ci}</span></td>
            <td class="num">${fmtPct(m.tail2d_top10, 1)}</td>
            <td class="num">${fmtPct(m.top4d_1000, 1)}</td>
          </tr>`;
      })
      .join("");

    renderBmaTrajectory(bt.bma_weight_history || []);
    renderStrategyBenchmarks(bt.strategy_benchmarks_2d || []);
    renderCalibration(bt.calibration_bins || []);
    renderAlphaSensitivity(bt.bma_alpha_sensitivity || []);

    const evEx = bt.ev_examples || [];
    document.getElementById("ev-examples-box").innerHTML = evEx.length
      ? `<div class="mini-title">Contoh Tabel 10.2 Edisi 2.0 (Hipotetis)</div>` +
        evEx
          .map(
            (x) => `
          <div class="seq-row">
            <span class="seq-key">${esc(x.format)} · payout ${Math.round(x.net_payout_b)}:1</span>
            <span class="seq-val mono">EV=${x.ev_per_stake.toFixed(4)} · p*=${fmtPct(x.breakeven_p, 3)} (${x.edge_required_x.toFixed(2)}x)</span>
          </div>`
          )
          .join("")
      : "";
  }

  function renderBmaTrajectory(history) {
    const box = document.getElementById("bma-trajectory-chart");
    if (!history.length) {
      box.innerHTML = `<div style="color:var(--text-muted);padding:16px">Data terlalu sedikit untuk riwayat bobot BMA.</div>`;
      return;
    }
    const keys = Object.keys(history[0].weights);
    const W = 900;
    const H = 220;
    const pad = { top: 24, right: 20, bottom: 32, left: 42 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const xOf = (i) => (history.length > 1 ? pad.left + (i / (history.length - 1)) * plotW : pad.left + plotW / 2);
    const yOf = (v) => pad.top + plotH - v * plotH;

    const grid = [0, 0.25, 0.5, 0.75, 1.0]
      .map(
        (v) => `
        <line x1="${pad.left}" y1="${yOf(v).toFixed(1)}" x2="${W - pad.right}" y2="${yOf(v).toFixed(1)}" stroke="#1f2b42" stroke-width="1" />
        <text x="${pad.left - 6}" y="${(yOf(v) + 3.5).toFixed(1)}" text-anchor="end" fill="#64748f" font-size="10" font-family="monospace">${Math.round(v * 100)}%</text>`
      )
      .join("");

    const lines = keys
      .map((k, kIdx) => {
        const pts = history.map((h, i) => `${xOf(i).toFixed(1)},${yOf(h.weights[k]).toFixed(1)}`).join(" ");
        return `<polyline fill="none" stroke="${BMA_COLORS[kIdx % BMA_COLORS.length]}" stroke-width="2" points="${pts}" opacity="0.92" />`;
      })
      .join("");

    const legendHtml = keys
      .map((k, kIdx) => {
        const lastW = history[history.length - 1].weights[k];
        return `
          <span class="bma-legend-item">
            <i class="bma-swatch" style="background:${BMA_COLORS[kIdx % BMA_COLORS.length]}"></i>
            <span>${esc(k)}</span>
            <strong class="mono">${(lastW * 100).toFixed(1)}%</strong>
          </span>`;
      })
      .join("");

    const xTicks = [0, Math.floor(history.length / 2), history.length - 1]
      .map((i) => `<text x="${xOf(i).toFixed(1)}" y="${H - 10}" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="monospace">P${history[i].periode}</text>`)
      .join("");

    box.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Evolusi bobot Adaptive BMA sepanjang waktu">
        ${grid}
        ${lines}
        ${xTicks}
      </svg>
      <div class="bma-legend" style="margin-top:8px">${legendHtml}</div>`;
  }

  function renderStrategyBenchmarks(rows) {
    document.getElementById("strategy-bench-box").innerHTML = rows
      .map((st) => {
        const w = Math.min(100, (st.rate / 0.30) * 100);
        const refPct = (0.10 / 0.30) * 100;
        const sig = st.p_value < 0.05 && st.rate > st.baseline;
        return `
          <div class="bt-row">
            <div class="bt-row-label">
              <span><strong>${esc(st.strategy)}</strong></span>
              <span class="mono ${sig ? "accent-emerald" : ""}">${st.hits}/${st.trials} (${fmtPct(st.rate, 1)}) · p=${fmtP(st.p_value)}</span>
            </div>
            <div class="bar-track" style="height:12px">
              <div class="bar-fill ${sig ? "top3" : "low5"}" style="width:${w.toFixed(1)}%"></div>
              <div class="bar-ref-line" style="left:${refPct.toFixed(1)}%"></div>
            </div>
            <div style="font-size:11px;color:var(--text-muted);margin-top:2px" class="mono">Wilson 95% CI: [${fmtPct(st.ci_lo, 1)} – ${fmtPct(st.ci_hi, 1)}] · Garis putih = acak 10.0%</div>
          </div>`;
      })
      .join("");
  }

  function renderCalibration(bins) {
    document.getElementById("calibration-box").innerHTML = `
      <table class="data-table compact-table">
        <thead>
          <tr>
            <th>Rentang Prediksi</th>
            <th class="num">n</th>
            <th class="num">Rata² Prediksi</th>
            <th class="num">Aktual</th>
            <th class="num">Wilson 95% CI</th>
          </tr>
        </thead>
        <tbody>
          ${bins
            .map(
              (b) => `
            <tr>
              <td class="mono">${esc(b.label)}</td>
              <td class="num">${b.n}</td>
              <td class="num">${b.n ? fmtPct(b.avg_predicted, 2) : "—"}</td>
              <td class="num accent-cyan">${b.n ? fmtPct(b.actual_rate, 2) : "—"}</td>
              <td class="num">${b.n ? `[${fmtPct(b.wilson_lo, 1)}–${fmtPct(b.wilson_hi, 1)}]` : "—"}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  function renderAlphaSensitivity(rows) {
    document.getElementById("alpha-sens-box").innerHTML = `
      <table class="data-table compact-table">
        <thead>
          <tr>
            <th class="num">&alpha; (Mix)</th>
            <th class="num">Avg Bits</th>
            <th class="num">Gain vs Acak</th>
            <th class="num">p-value</th>
            <th class="num">Bobot Uniform Akhir</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map(
              (r) => `
            <tr style="${Math.abs(r.alpha_mix - appState.alphaMix) < 1e-4 ? "background:rgba(34,211,238,0.09)" : ""}">
              <td class="num">${r.alpha_mix.toFixed(2)}</td>
              <td class="num">${r.avg_bits.toFixed(4)}</td>
              <td class="num ${r.gain_bits > 0 ? "accent-emerald" : ""}">${r.gain_bits >= 0 ? "+" : ""}${r.gain_bits.toFixed(4)}</td>
              <td class="num">${fmtP(r.p_value)}</td>
              <td class="num">${fmtPct(r.final_w_uniform, 1)}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  /* -------------------- Tab 4: Lookup -------------------- */

  function renderLookupQuickPicks(data) {
    const picks = [
      data.forecast.top_4d_all[0]?.angka,
      data.forecast.top_4d_abcd[0]?.angka,
      data.forecast.top_4d_abcd[1]?.angka,
      data.meta.last_result,
    ].filter(Boolean);

    const uniquePicks = [...new Set(picks)];
    document.getElementById("lookup-quick-picks").innerHTML =
      `<span style="font-size:12px;color:var(--text-muted)">Coba cepat:</span>` +
      uniquePicks
        .map((num) => `<button class="chip mono" data-quick="${esc(num)}">${esc(num)}</button>`)
        .join("");

    document.querySelectorAll("[data-quick]").forEach((btn) => {
      btn.addEventListener("click", () => runLookup(btn.dataset.quick));
    });
  }

  function renderLookupResult(ev) {
    const win = ev.delta_bits_vs_uniform > 0;
    document.getElementById("lookup-result-box").innerHTML = `
      <div class="eval-banner ${win ? "win" : "loss"}" style="box-shadow:none">
        <div class="eval-head">
          <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap">
            <span class="eval-num-badge mono">${esc(ev.result)}</span>
            <span class="tag ${win ? "tag-emerald" : "tag-rose"}">Lift ${ev.lift_4d.toFixed(2)}x vs acak</span>
            ${renderTags(ev.pattern_tags)}
          </div>
          <span class="mono" style="color:var(--text-secondary)">Target ${esc("GWIN - " + ev.target_periode)}</span>
        </div>
        <div class="eval-grid">
          <div class="eval-stat">
            <div class="eval-stat-label">Peringkat Model</div>
            <div class="eval-stat-val mono">#${ev.rank_4d.toLocaleString("id-ID")} / 10.000</div>
            <div class="kpi-sub">Persentil Top ${ev.percentile_4d.toFixed(2)}%</div>
          </div>
          <div class="eval-stat">
            <div class="eval-stat-label">Probabilitas Eksak</div>
            <div class="eval-stat-val mono accent-cyan">${fmtPct(ev.prob_4d, 4)}</div>
            <div class="kpi-sub">Acak seragam = 0.0100%</div>
          </div>
          <div class="eval-stat">
            <div class="eval-stat-label">Surprise &amp; Brier</div>
            <div class="eval-stat-val mono ${win ? "accent-emerald" : "accent-rose"}">${ev.surprise_bits.toFixed(4)} bits</div>
            <div class="kpi-sub">Brier ${Number(ev.brier_pos_avg || 0).toFixed(4)} · Delta ${ev.delta_bits_vs_uniform >= 0 ? "+" : ""}${ev.delta_bits_vs_uniform.toFixed(4)}</div>
          </div>
          <div class="eval-stat">
            <div class="eval-stat-label">Riwayat di Rekap</div>
            <div class="eval-stat-val mono">${ev.previous_exact_periods.length ? `${ev.previous_exact_periods.length}x keluar` : "Belum pernah"}</div>
            <div class="kpi-sub">${ev.previous_exact_periods.length ? `Periode: P${ev.previous_exact_periods.join(", P")}` : `Hamming ${ev.hamming_to_last}/4 dari ${ev.last_result}`}</div>
          </div>
        </div>
        <div class="eval-pos-strip">
          ${ev.pos_details
            .map((p) => {
              const cls = p.in_top3 ? "tag-emerald" : p.in_top5 ? "tag-cyan" : "tag-muted";
              return `
                <div class="eval-pos-cell">
                  <div>
                    <div class="meta-label">${esc(POS_NAMES[p.pos])}</div>
                    <div class="mono" style="font-size:15px;font-weight:700">Digit ${p.digit} · ${fmtPct(p.prob, 2)}</div>
                  </div>
                  <span class="tag ${cls}">#${p.rank}/10</span>
                </div>`;
            })
            .join("")}
        </div>
      </div>`;
  }

  /* -------------------- Tab 5: Pre-Draw Ledger -------------------- */

  function renderLedger(summary) {
    if (!summary) return;
    const chainValid = summary.chain_valid !== false;
    const legacyCnt = Number(summary.legacy_unscorable_count || 0);
    document.getElementById("ledger-kpis").innerHTML = [
      {
        label: "Total Kunci Ledger",
        value: String(summary.total_entries),
        cls: chainValid ? "accent-cyan" : "accent-rose",
        sub: chainValid ? "Rantai hash SHA-256 VALID" : `RANTAI ERROR: ${summary.ledger_error || "korup"}`,
      },
      {
        label: "Pending",
        value: String(summary.pending_count),
        cls: "accent-amber",
        sub: legacyCnt > 0 ? `Menunggu draw (${legacyCnt} legacy tak ternilai)` : "Menunggu angka keluar",
      },
      { label: "Resolved (Dinilai)", value: String(summary.resolved_count), cls: "accent-emerald", sub: `Menang vs acak: ${summary.wins_vs_uniform}x` },
      {
        label: "Kumulatif Gain Live",
        value: `${summary.cumulative_gain_bits >= 0 ? "+" : ""}${summary.cumulative_gain_bits.toFixed(3)} bit`,
        cls: summary.cumulative_gain_bits >= 0 ? "accent-emerald" : "accent-rose",
        sub: `Rata-rata ${summary.avg_gain_bits >= 0 ? "+" : ""}${summary.avg_gain_bits.toFixed(4)} bit/draw`,
      },
    ]
      .map(
        (k) => `
      <div class="kpi-card">
        <span class="kpi-label">${esc(k.label)}</span>
        <span class="kpi-value mono ${k.cls}">${esc(k.value)}</span>
        <span class="kpi-sub">${esc(k.sub)}</span>
      </div>`
      )
      .join("");

    const tbody = document.getElementById("ledger-tbody");
    if (!chainValid) {
      tbody.innerHTML = `<tr><td colspan="9" style="text-align:center;color:var(--rose);padding:24px;">Integritas ledger bermasalah: ${esc(summary.ledger_error || "rantai hash tidak valid")}. Jalankan <code>python3 main.py ledger --verify</code>.</td></tr>`;
      return;
    }
    const entries = summary.entries || [];
    if (!entries.length) {
      tbody.innerHTML = `<tr><td colspan="9" style="text-align:center;color:var(--text-muted);padding:24px;">Ledger masih kosong. Klik <strong>Kunci Ledger</strong> sebelum angka periode baru keluar agar performa live tercatat jujur.</td></tr>`;
      return;
    }
    tbody.innerHTML = entries
      .map((e) => {
        const resolved = e.status === "RESOLVED";
        const unscorable = e.status === "LEGACY_UNSCORABLE";
        const statusCls = resolved ? "tag-emerald" : (unscorable ? "tag-muted" : "tag-amber");
        const deltaStr = resolved ? `${e.delta_bits_vs_uniform >= 0 ? "+" : ""}${Number(e.delta_bits_vs_uniform).toFixed(3)}` : "—";
        const deltaCls = resolved ? (e.delta_bits_vs_uniform > 0 ? "accent-emerald" : "accent-rose") : "";
        return `
          <tr>
            <td class="mono" style="font-size:11.5px">${esc(e.created_at_local)}</td>
            <td class="mono"><strong>${esc(e.target_pasaran)}</strong></td>
            <td><span class="tag tag-cyan">${esc(String(e.model_mode).toUpperCase())}</span></td>
            <td class="mono" style="font-size:11px;color:var(--text-muted)">${esc(String(e.data_sha256 || "").slice(0, 12))}…</td>
            <td class="mono" style="font-size:11px">${esc((e.top_2d_tail_10 || []).slice(0, 6).join(","))}</td>
            <td><span class="tag ${statusCls}"${unscorable && e.integrity_warning ? ` title="${esc(e.integrity_warning)}"` : ""}>${esc(e.status)}</span></td>
            <td class="mono"><strong>${esc(e.actual_result || "----")}</strong></td>
            <td class="num ${deltaCls}">${deltaStr}</td>
            <td class="num">${e.actual_rank_4d ? `#${e.actual_rank_4d}` : "—"}</td>
          </tr>`;
      })
      .join("");
  }

  /* -------------------- Tab 6: History -------------------- */

  function renderHistory(data) {
    const daySelect = document.getElementById("hist-day-filter");
    const prevSelected = daySelect.value || "all";
    const uniqueDays = [...new Set(data.history.map((h) => h.tanggal))];
    daySelect.innerHTML =
      `<option value="all">Semua Tanggal (${data.history.length})</option>` +
      uniqueDays.map((d) => `<option value="${esc(d)}">${esc(d)}</option>`).join("");
    daySelect.value = uniqueDays.includes(prevSelected) ? prevSelected : "all";

    filterAndDrawHistory();
  }

  function filterAndDrawHistory() {
    const data = appState.overview;
    if (!data) return;

    const q = document.getElementById("hist-search").value.trim().toLowerCase();
    const dayVal = document.getElementById("hist-day-filter").value;
    const patVal = document.getElementById("hist-pattern-filter").value;

    const filtered = data.history.filter((row) => {
      if (dayVal !== "all" && row.tanggal !== dayVal) return false;
      if (q && !row.result.includes(q) && !row.pasaran.toLowerCase().includes(q) && !String(row.periode).includes(q)) {
        return false;
      }
      if (patVal === "DUPLIKAT" && !row.is_duplicate) return false;
      if (patVal === "ABAB" && !row.tags.some((t) => t.includes("ABAB") || t.includes("AAAA"))) return false;
      if (patVal === "AABB" && !row.tags.some((t) => t.includes("AABB"))) return false;
      if (patVal === "AS==KOP" && !row.tags.some((t) => t.includes("AS==KOP"))) return false;
      if (patVal === "ABCD" && !row.tags.some((t) => t.includes("ABCD"))) return false;
      return true;
    });

    const histTbody = document.getElementById("history-tbody");
    if (!filtered.length) {
      histTbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--text-muted);padding:24px;">Tidak ada riwayat yang cocok dengan filter saat ini.</td></tr>`;
      return;
    }

    histTbody.innerHTML = filtered
      .map(
        (row) => `
      <tr class="clickable" data-inspect="${esc(row.result)}">
        <td class="mono" style="color:var(--text-muted)">${row.no}</td>
        <td class="mono">${esc(row.tanggal)}</td>
        <td>${esc(row.hari)}</td>
        <td class="mono" style="color:var(--text-secondary)">${esc(row.jam || "--:15")}</td>
        <td class="mono">${esc(row.pasaran)}</td>
        <td><span class="code-4d">${esc(row.result)}</span></td>
        <td>${renderTags(row.tags)}</td>
        <td>${row.is_duplicate ? `<span class="tag tag-amber">Duplikat (${row.repeat_count}x)</span>` : `<span class="tag tag-muted">Unik</span>`}</td>
      </tr>`
      )
      .join("");
  }

  /* -------------------- Live Wall-Clock HH:15 Schedule Timer -------------------- */

  function currentSlotKey(now) {
    return `${now.getFullYear()}-${now.getMonth() + 1}-${now.getDate()}-${now.getHours()}`;
  }

  function ackCurrentSlot() {
    appState.ackedSlotKey = currentSlotKey(new Date());
    updateScheduleTimer();
  }

  function updateScheduleTimer() {
    const now = new Date();
    const min = now.getMinutes();
    const slotKey = currentSlotKey(now);

    const next = new Date(now.getTime());
    next.setSeconds(0, 0);
    if (min < 15) {
      next.setMinutes(15);
    } else {
      next.setHours(now.getHours() + 1, 15);
    }

    const diffSec = Math.max(0, Math.ceil((next.getTime() - now.getTime()) / 1000));
    const remM = Math.floor(diffSec / 60);
    const remS = diffSec % 60;
    const nextLabel = `${String(next.getHours()).padStart(2, "0")}:15`;
    const curHourLabel = `${String(now.getHours()).padStart(2, "0")}:15`;

    const inReleaseWindow = min >= 15 && min <= 35 && appState.ackedSlotKey !== slotKey;

    const widget = document.getElementById("timer-widget");
    const labelEl = document.getElementById("timer-schedule-label");
    const textEl = document.getElementById("timer-text");
    const ackBtn = document.getElementById("btn-timer-ack");

    if (inReleaseWindow) {
      widget.classList.add("timer-alert");
      labelEl.textContent = `JENDELA TAYANG ${curHourLabel}`;
      textEl.textContent = `Next ${nextLabel} (${String(remM).padStart(2, "0")}:${String(remS).padStart(2, "0")})`;
      ackBtn.classList.remove("hidden");
      if (appState.notifiedSlotKey !== slotKey) {
        appState.notifiedSlotKey = slotKey;
        toast(`Jadwal ${curHourLabel} tiba (estimasi tayang ±:20–:35). Siapkan angka baru.`);
      }
    } else {
      widget.classList.remove("timer-alert");
      labelEl.textContent = `Menuju Jadwal ${nextLabel}`;
      textEl.textContent = `${String(remM).padStart(2, "0")}:${String(remS).padStart(2, "0")}`;
      ackBtn.classList.add("hidden");
    }
  }

  /* -------------------- Event Wiring -------------------- */

  function switchTab(tabId) {
    appState.activeTab = tabId;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabId);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `panel-${tabId}`);
    });
    if (tabId === "backtest") {
      loadBacktest(false);
      computeEV();
    }
  }

  function scheduleReload() {
    clearTimeout(appState.debounceHandle);
    appState.debounceHandle = setTimeout(() => {
      loadOverview();
      if (appState.activeTab === "backtest") loadBacktest(false);
    }, 130);
  }

  function syncDecayUI(val) {
    appState.decay = Number(val);
    document.getElementById("decay-slider").value = appState.decay.toFixed(2);
    document.getElementById("decay-value").textContent = appState.decay.toFixed(2);
    document.querySelectorAll(".preset-chips .chip").forEach((c) => {
      c.classList.toggle("active", Math.abs(Number(c.dataset.decay) - appState.decay) < 0.001);
    });
  }

  function syncModelModeUI(mode) {
    appState.modelMode = mode;
    document.querySelectorAll("#model-mode-switch .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.modelMode === mode);
    });
    document.getElementById("bma-controls").classList.toggle("hidden", mode !== "bma");
    document.getElementById("manual-controls").classList.toggle("hidden", mode !== "manual");
  }

  function initEvents() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    const newInput = document.getElementById("new-draw-input");
    newInput.addEventListener("input", () => {
      newInput.value = newInput.value.replace(/\D/g, "").slice(0, 4);
    });
    newInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") handleEvalOrAdd("eval");
    });

    document.getElementById("btn-eval-draw").addEventListener("click", () => handleEvalOrAdd("eval"));
    document.getElementById("btn-add-draw").addEventListener("click", () => handleEvalOrAdd("add"));
    document.getElementById("btn-lock-ledger").addEventListener("click", handleLockLedger);
    document.getElementById("btn-lock-ledger-tab").addEventListener("click", handleLockLedger);

    // Model mode switch
    document.querySelectorAll("#model-mode-switch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        syncModelModeUI(btn.dataset.modelMode);
        scheduleReload();
      });
    });

    // BMA alpha slider
    document.getElementById("alpha-mix-slider").addEventListener("input", (e) => {
      appState.alphaMix = Number(e.target.value);
      document.getElementById("alpha-mix-value").textContent = appState.alphaMix.toFixed(2);
      scheduleReload();
    });

    // Manual decay slider & presets
    document.getElementById("decay-slider").addEventListener("input", (e) => {
      syncDecayUI(e.target.value);
      scheduleReload();
    });
    document.querySelectorAll(".preset-chips .chip").forEach((c) => {
      c.addEventListener("click", () => {
        syncDecayUI(c.dataset.decay);
        scheduleReload();
      });
    });

    document.getElementById("mpos-select").addEventListener("change", (e) => {
      appState.mPos = e.target.value;
      scheduleReload();
    });
    document.getElementById("structural-toggle").addEventListener("change", (e) => {
      appState.structural = e.target.checked;
      scheduleReload();
    });

    // 2D mode
    document.querySelectorAll("#twod-mode .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        appState.twoDMode = btn.dataset.mode;
        document.querySelectorAll("#twod-mode .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        if (appState.overview) renderTwoD(appState.overview);
      });
    });

    // 4D mode & filter
    document.querySelectorAll("#fourd-mode .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        appState.fourDMode = btn.dataset.mode;
        document.querySelectorAll("#fourd-mode .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        if (appState.overview) renderFourDTable(appState.overview);
      });
    });
    document.getElementById("fourd-filter").addEventListener("input", (e) => {
      appState.fourDFilter = e.target.value.replace(/\D/g, "").slice(0, 4);
      e.target.value = appState.fourDFilter;
      if (appState.overview) renderFourDTable(appState.overview);
    });

    // Click any 4D row to inspect in Lookup
    document.body.addEventListener("click", (e) => {
      const tr = e.target.closest("tr[data-inspect]");
      if (!tr) return;
      const num = tr.dataset.inspect;
      switchTab("lookup");
      runLookup(num);
    });

    // Backtest controls
    document.getElementById("btn-run-backtest").addEventListener("click", () => loadBacktest(true));
    document.getElementById("backtest-start").addEventListener("change", () => loadBacktest(true));

    // EV calculator
    const evSchedule = () => {
      clearTimeout(appState.evDebounce);
      appState.evDebounce = setTimeout(computeEV, 150);
    };
    document.getElementById("ev-format").addEventListener("change", (e) => {
      const fmt = e.target.value;
      const presets = { "2d": [70, 1.0], "3d": [500, 0.1], "4d": [3000, 0.03] };
      const [pay, pr] = presets[fmt] || [3000, 0.03];
      document.getElementById("ev-payout").value = String(pay);
      document.getElementById("ev-prob").value = String(pr);
      computeEV();
    });
    document.getElementById("ev-payout").addEventListener("input", evSchedule);
    document.getElementById("ev-prob").addEventListener("input", evSchedule);

    // Lookup
    const lInput = document.getElementById("lookup-input");
    lInput.addEventListener("input", () => {
      lInput.value = lInput.value.replace(/\D/g, "").slice(0, 4);
    });
    lInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") runLookup();
    });
    document.getElementById("btn-lookup").addEventListener("click", () => runLookup());

    // History filters
    document.getElementById("hist-search").addEventListener("input", filterAndDrawHistory);
    document.getElementById("hist-day-filter").addEventListener("change", filterAndDrawHistory);
    document.getElementById("hist-pattern-filter").addEventListener("change", filterAndDrawHistory);

    // Timer ack
    document.getElementById("btn-timer-ack").addEventListener("click", ackCurrentSlot);
  }

  /* -------------------- Bootstrap -------------------- */

  document.addEventListener("DOMContentLoaded", () => {
    initEvents();
    updateScheduleTimer();
    setInterval(updateScheduleTimer, 1000);
    loadOverview();
  });
})();
