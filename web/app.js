/* ==========================================================================
   ALGORITMA ANGKA · Interactive Quantitative Dashboard Frontend
   ========================================================================== */

(() => {
  "use strict";

  const POS_NAMES = ["AS (P1)", "KOP (P2)", "KEPALA (P3)", "EKOR (P4)"];

  const appState = {
    overview: null,
    backtest: null,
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
    if (p < 1e-4) return p.toExponential(2);
    return p.toFixed(4);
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
    }, 3600);
  }

  function queryParams() {
    const p = new URLSearchParams({
      decay: appState.decay.toFixed(2),
      m_pos: appState.mPos,
      structural: appState.structural ? "true" : "false",
      top: "50",
    });
    return p.toString();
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
    if (!force && appState.backtest && String(appState.backtest.start_index) === String(startVal)) {
      renderBacktest();
      return;
    }
    const tbody = document.getElementById("backtest-tbody");
    tbody.innerHTML = `<tr><td colspan="9" style="text-align:center;color:var(--text-secondary);padding:24px;">Menjalankan walk-forward backtest out-of-sample...</td></tr>`;
    try {
      const data = await apiJson(`/api/backtest?start=${encodeURIComponent(startVal)}`);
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
        appState.backtest = null; // invalidasi cache backtest
        renderAll();
        renderEvalBanner(resp.evaluation, true, resp.saved);
        input.value = "";
        ackCurrentSlot();
        toast(`Tersimpan: ${resp.saved.pasaran} = ${resp.saved.result}. Prediksi diperbarui!`);
      }
    } catch (err) {
      toast(err.message, true);
    } finally {
      btnEval.disabled = false;
      btnAdd.disabled = false;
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

  /* -------------------- Master Render -------------------- */

  function renderAll() {
    const data = appState.overview;
    if (!data) return;

    renderTopbar(data);
    renderPredictKpis(data);
    renderPosCards(data);
    renderTwoD(data);
    renderTailHeatmap(data);
    renderFourDTable(data);
    renderDiagnostics(data);
    renderHistory(data);
    renderLookupQuickPicks(data);

    document.getElementById("footer-model-name").textContent = data.config.name;
  }

  function renderTopbar(data) {
    const { meta, randomness } = data;
    document.getElementById("meta-count").textContent = `${meta.n_records} periode`;
    document.getElementById("meta-last").textContent = `${meta.last_pasaran} (${meta.last_jam}) · ${meta.last_result}`;
    document.getElementById("meta-next").textContent = `${meta.next_pasaran} · ${meta.next_jam}`;
    document.getElementById("input-target-label").textContent = `${meta.next_pasaran} (${meta.next_jam})`;
    document.getElementById("tab-next-badge").textContent = `P${meta.next_periode}`;
    document.getElementById("tab-hist-badge").textContent = `${meta.n_records}`;

    const verdictEl = document.getElementById("meta-verdict");
    if (!randomness.verdict_is_uniform) {
      verdictEl.textContent = `BUKAN ACAK (p=${fmtP(randomness.global_p)})`;
      verdictEl.className = "meta-val accent-amber";
    } else {
      verdictEl.textContent = "MENDEKATI ACAK";
      verdictEl.className = "meta-val accent-emerald";
    }

    const driftBadge = document.getElementById("tab-drift-badge");
    if (randomness.regime.drift_alert) {
      driftBadge.classList.remove("hidden");
    } else {
      driftBadge.classList.add("hidden");
    }
  }

  /* -------------------- Tab 1: Predict -------------------- */

  function renderPredictKpis(data) {
    const { forecast, meta, randomness } = data;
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
        value: data.config.use_structural ? `P(AS=KOP) ${fmtPct(lw.emp_p01, 1)}` : "NONAKTIF",
        cls: data.config.use_structural ? "accent-amber" : "accent-cyan",
        sub: data.config.use_structural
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

  function heatColor(t) {
    const clamped = Math.max(0, Math.min(1, t));
    // Dark slate -> deep cyan -> bright emerald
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
      tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:24px;">Tidak ada angka Top-${appState.fourDMode} yang cocok dengan filter "${esc(filter)}". Coba tab <strong>Cek &amp; Simulasi 4D</strong> untuk mencari angka 4D mana saja.</td></tr>`;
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
      `<strong>Transparansi Probabilistik:</strong> Peringkat #1 saat ini memiliki lift <strong>${forecast.top1_lift.toFixed(2)}x</strong> vs acak, namun probabilitas absolut 1 angka tetap <strong>${fmtPct(forecast.top1_prob, 3)}</strong> (entropi ${forecast.entropy_bits.toFixed(2)} bits). Hasil ini adalah pemeringkatan statistik — bukan jaminan kepastian.`;
  }

  /* -------------------- Eval Banner -------------------- */

  function renderEvalBanner(ev, saved, savedRec = null) {
    const banner = document.getElementById("eval-banner");
    const win = ev.delta_bits_vs_uniform > 0;
    banner.className = `eval-banner ${win ? "win" : "loss"}`;

    const hitsT1 = ev.pos_details.filter((p) => p.in_top1).length;
    const hitsT3 = ev.pos_details.filter((p) => p.in_top3).length;
    const hitsT5 = ev.pos_details.filter((p) => p.in_top5).length;

    const statusBadge = saved
      ? `<span class="tag tag-emerald">TERSIMPAN · ${esc(savedRec.pasaran)} (${esc(savedRec.tanggal)})</span>`
      : `<span class="tag tag-cyan">DRY-RUN · Rekap Tidak Diubah</span>`;

    banner.innerHTML = `
      <div class="eval-head">
        <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
          <span class="eval-num-badge mono">${esc(ev.result)}</span>
          ${statusBadge}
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
          <div class="eval-stat-label">Surprise vs Uniform</div>
          <div class="eval-stat-val mono ${win ? "accent-emerald" : "accent-rose"}">${ev.surprise_bits.toFixed(4)} bits</div>
          <div class="kpi-sub">Acak seragam = 13.2877 bits</div>
        </div>
        <div class="eval-stat">
          <div class="eval-stat-label">Skor 2D Depan / Belakang</div>
          <div class="eval-stat-val mono">${esc(ev.result.slice(0, 2))} (#${ev.head_2d_rank}) · ${esc(ev.result.slice(2))} (#${ev.tail_2d_rank})</div>
          <div class="kpi-sub">Hit Posisi: T1=${hitsT1}/4 · T3=${hitsT3}/4 · T5=${hitsT5}/4</div>
        </div>
        <div class="eval-stat">
          <div class="eval-stat-label">Pola &amp; Riwayat</div>
          <div style="margin-top:4px">${renderTags(ev.pattern_tags)}</div>
          <div class="kpi-sub">${ev.previous_exact_periods.length ? `Pernah keluar di P${ev.previous_exact_periods.join(", P")}` : `Baru · Hamming ${ev.hamming_to_last}/4 dr ${ev.last_result}`}</div>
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

  /* -------------------- Tab 2: Diagnostics & Regime -------------------- */

  function renderDiagnostics(data) {
    const r = data.randomness;

    // 1. Verdict Banner
    document.getElementById("verdict-banner").innerHTML = `
      <div class="verdict-title">
        <span class="tag ${r.verdict_is_uniform ? "tag-emerald" : "tag-amber"}" style="font-size:12px;padding:4px 10px">
          ${r.verdict_is_uniform ? "MENDEKATI ACAK" : "BUKAN ACAK UNIFORM"}
        </span>
        <span class="tag ${r.verdict_is_deterministic ? "tag-rose" : "tag-cyan"}" style="font-size:12px;padding:4px 10px">
          ${r.verdict_is_deterministic ? "ADA KANDIDAT RUMUS PASTI" : "TIDAK DETERMINISTIK (PROBABILISTIK)"}
        </span>
        <span>Ringkasan Diagnostik (${r.n_records} Periode)</span>
      </div>
      <ul class="verdict-list">
        ${r.verdict_summary.map((s) => `<li>${esc(s)}</li>`).join("")}
      </ul>`;

    // 2. Global Digit SVG Bar Chart
    document.getElementById("global-chi2-sub").textContent =
      `Chi-Square = ${r.global_chi2.toFixed(2)} (df=9, p = ${fmtP(r.global_p)}) · Total ${r.n_records * 4} digit`;
    renderGlobalDigitChart(r.global_digit_counts, r.n_records * 4);

    // 3. 4x10 Position Frequency Heatmap
    document.getElementById("homogeneity-sub").textContent =
      `Uji homogenitas 4×10: chi2 = ${r.homogeneity_chi2.toFixed(2)}, df = ${r.homogeneity_df}, p = ${r.homogeneity_p.toFixed(4)} (${r.homogeneity_p > 0.05 ? "bias antar posisi serupa" : "bias antar posisi berbeda"})`;
    renderPosFreqHeatmap(r);

    // 4. Regime Shift Chart & 10-Draw Delta
    renderRegimeSection(r.regime);

    // 5. Structural Patterns Table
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

    // 6. Monte Carlo + Duplicates + Bigrams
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
                <span class="tag ${sig ? "tag-amber" : "tag-muted"}">MC p = ${val.p_value.toFixed(4)} ${sig ? "· LOLOS KONTROL" : ""}</span>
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

    // 6.5 Shift Jam Stats (00:15 - 23:15)
    if (r.shift_stats) {
      const ss = r.shift_stats;
      document.getElementById("shift-homogeneity-sub").textContent =
        `Uji homogenitas 4 shift × 10 digit: chi2 = ${ss.homogeneity_chi2.toFixed(2)}, df = ${ss.homogeneity_df}, p = ${ss.homogeneity_p.toFixed(4)} (${ss.homogeneity_p > 0.05 ? "bias digit serupa antar shift, cek konsentrasi ABAB di malam/dini hari" : "ada perbedaan distribusi digit antar shift"})`;
      document.getElementById("shift-tbody").innerHTML = ss.shifts
        .map(
          (sh) => `
        <tr>
          <td><strong>${esc(sh.name)}</strong></td>
          <td class="mono">${esc(sh.window)}</td>
          <td class="num">${sh.n}</td>
          <td class="num ${sh.share_012 >= 0.42 ? "accent-emerald" : ""}">${fmtPct(sh.share_012, 1)}</td>
          <td class="num ${sh.share_345 <= 0.22 ? "accent-rose" : ""}">${fmtPct(sh.share_345, 1)}</td>
          <td class="num">${fmtPct(sh.p01_rate, 1)}</td>
          <td class="num ${sh.abab_count >= 3 ? "accent-amber" : ""}"><strong>${sh.abab_count}</strong></td>
          <td class="num">${sh.chi2.toFixed(1)}</td>
          <td class="num ${sh.p_value < 0.05 ? "accent-amber" : ""}">${fmtP(sh.p_value)}</td>
        </tr>`
        )
        .join("");
    }

    // 7. Sequential / Markov / LCG
    const acStr = r.significant_autocorr_lags.length
      ? r.significant_autocorr_lags.map((x) => `Lag-${x.lag} (r=${x.r >= 0 ? "+" : ""}${x.r})`).join(", ")
      : "Tidak ada lag signifikan";

    const miRows = Object.entries(r.mi_permutation_sig)
      .map(([lag, pairs]) => {
        const val = pairs.length
          ? pairs.map((p) => `${p.pair} (p=${p.p_value})`).join(", ")
          : "Tidak ada (independen)";
        return `<div class="seq-row"><span class="seq-key">Permutasi MI Lag-${esc(lag)} (16 pasang)</span><span class="seq-val mono">${esc(val)}</span></div>`;
      })
      .join("");

    const bestLin = r.best_linear_digit_rules.length
      ? `${r.best_linear_digit_rules[0].rule} (${fmtPct(r.best_linear_digit_rules[0].rate, 1)})`
      : "Tidak ada yang signifikan";

    document.getElementById("sequential-box").innerHTML = `
      <div class="seq-row"><span class="seq-key">Autokorelasi 4D Signifikan (Lag 1–24)</span><span class="seq-val mono">${esc(acStr)}</span></div>
      ${miRows}
      <div class="seq-row"><span class="seq-key">Kandidat LCG (a·X + c) mod 10000</span><span class="seq-val mono ${r.lcg_candidates.length ? "accent-amber" : "accent-emerald"}">${r.lcg_candidates.length ? `${r.lcg_candidates.length} kandidat` : "TIDAK ADA"}</span></div>
      <div class="seq-row"><span class="seq-key">Aturan Linier Modular Terbaik</span><span class="seq-val mono">${esc(bestLin)}</span></div>`;

    // 8. Daily Stationarity Table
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

  function renderGlobalDigitChart(counts, totalDigits) {
    const W = 540;
    const H = 225;
    const pad = { top: 22, right: 16, bottom: 32, left: 36 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const maxCnt = Math.max(...counts, totalDigits * 0.14);
    const expCnt = totalDigits / 10;
    const yExp = pad.top + plotH - (expCnt / maxCnt) * plotH;
    const barGap = 8;
    const barW = (plotW - barGap * 9) / 10;

    let bars = "";
    counts.forEach((cnt, d) => {
      const h = (cnt / maxCnt) * plotH;
      const x = pad.left + d * (barW + barGap);
      const y = pad.top + plotH - h;
      const dev = (cnt - expCnt) / expCnt;
      const fill = dev >= 0.15 ? "#10b981" : dev <= -0.15 ? "#f43f5e" : "#22d3ee";
      const pct = ((cnt / totalDigits) * 100).toFixed(1);
      bars += `
        <g>
          <title>Digit ${d}: ${cnt}x (${pct}%)</title>
          <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="4" fill="${fill}" opacity="0.9" />
          <text x="${(x + barW / 2).toFixed(1)}" y="${(y - 5).toFixed(1)}" text-anchor="middle" fill="#cbd5e1" font-size="10.5" font-family="monospace">${cnt}</text>
          <text x="${(x + barW / 2).toFixed(1)}" y="${(H - 12).toFixed(1)}" text-anchor="middle" fill="#94a3b8" font-size="11.5" font-weight="700" font-family="monospace">${d}</text>
        </g>`;
    });

    const svg = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Grafik frekuensi digit 0 sampai 9">
        <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="#2d3e5e" stroke-width="1" />
        <line x1="${pad.left}" y1="${yExp.toFixed(1)}" x2="${W - pad.right}" y2="${yExp.toFixed(1)}" stroke="#f59e0b" stroke-width="1.4" stroke-dasharray="5 4" />
        <text x="${W - pad.right}" y="${(yExp - 5).toFixed(1)}" text-anchor="end" fill="#f59e0b" font-size="10" font-family="monospace">Acak 10% (${expCnt.toFixed(0)})</text>
        ${bars}
      </svg>`;

    document.getElementById("global-digit-chart").innerHTML = svg;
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

  function renderRegimeSection(regime) {
    const chip = document.getElementById("regime-status-chip");
    if (regime.drift_alert) {
      chip.textContent = `PERGESERAN TERDETEKSI · p(${regime.recent_window} draw) = ${regime.recent_p.toFixed(2)}`;
      chip.className = "status-chip tag-amber";
    } else {
      chip.textContent = `POLA HISTORIS STABIL · p(${regime.recent_window} draw) = ${regime.recent_p.toFixed(2)}`;
      chip.className = "status-chip tag-emerald";
    }

    // SVG Dual Line Chart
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
        const y1 = yOf(b.share_012);
        const y2 = yOf(b.share_345);
        return `
          <g>
            <circle cx="${x.toFixed(1)}" cy="${y1.toFixed(1)}" r="4" fill="#10b981"><title>${b.label} (n=${b.n}): {0,1,2}=${fmtPct(b.share_012, 1)}, chi2=${b.chi2}, p=${fmtP(b.p_value)}</title></circle>
            <circle cx="${x.toFixed(1)}" cy="${y2.toFixed(1)}" r="4" fill="#f43f5e"><title>${b.label} (n=${b.n}): {3,4,5}=${fmtPct(b.share_345, 1)}</title></circle>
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

    // 10-draw vs All delta cards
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

  /* -------------------- Tab 3: Backtest -------------------- */

  function renderBacktest() {
    const bt = appState.backtest;
    if (!bt) return;

    const models = bt.models;
    const bestBits = Math.min(...models.map((m) => m.avg_bits));

    document.getElementById("backtest-tbody").innerHTML = models
      .map((m) => {
        const isBest = Math.abs(m.avg_bits - bestBits) < 1e-6;
        const gainCls = m.gain_bits_vs_uniform > 0 ? "accent-emerald" : "";
        return `
          <tr style="${isBest ? "background:rgba(16,185,129,0.08)" : ""}">
            <td><strong>${esc(m.model_name)}</strong> ${isBest ? '<span class="tag tag-emerald">TERBAIK</span>' : ""}</td>
            <td class="num">${m.avg_bits.toFixed(4)}</td>
            <td class="num ${gainCls}">${m.gain_bits_vs_uniform >= 0 ? "+" : ""}${m.gain_bits_vs_uniform.toFixed(4)}</td>
            <td class="num">${Math.round(m.effective_space).toLocaleString("id-ID")}</td>
            <td class="num">${fmtPct(m.pos_top1, 1)}</td>
            <td class="num">${fmtPct(m.pos_top3, 1)}</td>
            <td class="num">${fmtPct(m.tail2d_top10, 1)}</td>
            <td class="num">${fmtPct(m.top4d_500, 1)}</td>
            <td class="num">${fmtPct(m.top4d_1000, 1)}</td>
          </tr>`;
      })
      .join("");

    const metrics = [
      { key: "pos_top3", title: "Akurasi Digit Pos Top-3 (Acak = 30%)", max: 0.55 },
      { key: "tail2d_top10", title: "Akurasi 2D Belakang Top-10 (Acak = 10%)", max: 0.30 },
      { key: "top4d_500", title: "Hit 4D Top-500 / 10.000 (Acak = 5%)", max: 0.25 },
      { key: "top4d_1000", title: "Hit 4D Top-1000 / 10.000 (Acak = 10%)", max: 0.35 },
    ];

    document.getElementById("backtest-visual").innerHTML = metrics
      .map(
        (met) => `
      <div class="bt-metric-card">
        <div class="mini-title">${esc(met.title)}</div>
        ${models
          .map((m, idx) => {
            const val = m[met.key];
            const w = Math.min(100, (val / met.max) * 100);
            const cls = idx === 0 ? "low5" : idx === models.length - 1 ? "top3" : "mid2";
            return `
              <div class="bt-row">
                <div class="bt-row-label">
                  <span>${esc(m.model_name.replace(/^\d+\.\s*/, ""))}</span>
                  <span class="mono" style="font-weight:700">${fmtPct(val, 1)}</span>
                </div>
                <div class="bar-track" style="height:10px">
                  <div class="bar-fill ${cls}" style="width:${w.toFixed(1)}%"></div>
                </div>
              </div>`;
          })
          .join("")}
      </div>`
      )
      .join("");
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
            <div class="eval-stat-label">Surprise (Bits)</div>
            <div class="eval-stat-val mono ${win ? "accent-emerald" : "accent-rose"}">${ev.surprise_bits.toFixed(4)} bits</div>
            <div class="kpi-sub">Delta vs uniform: ${ev.delta_bits_vs_uniform >= 0 ? "+" : ""}${ev.delta_bits_vs_uniform.toFixed(4)}</div>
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

  /* -------------------- Tab 5: History -------------------- */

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

    // Hitung jadwal HH:15 terdekat berikutnya (00:15, 01:15, ..., 23:15)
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

    // Jendela rilis: menit :15 s/d :18 selama belum di-ack / belum input
    const inReleaseWindow = min >= 15 && min <= 18 && appState.ackedSlotKey !== slotKey;

    const widget = document.getElementById("timer-widget");
    const labelEl = document.getElementById("timer-schedule-label");
    const textEl = document.getElementById("timer-text");
    const ackBtn = document.getElementById("btn-timer-ack");

    if (inReleaseWindow) {
      widget.classList.add("timer-alert");
      labelEl.textContent = `WAKTUNYA RESULT ${curHourLabel}!`;
      textEl.textContent = `Next ${nextLabel} (${String(remM).padStart(2, "0")}:${String(remS).padStart(2, "0")})`;
      ackBtn.classList.remove("hidden");
      if (appState.notifiedSlotKey !== slotKey) {
        appState.notifiedSlotKey = slotKey;
        toast(`Jadwal ${curHourLabel} tiba! Silakan masukkan angka keluaran baru.`);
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
    }
  }

  function scheduleReload() {
    clearTimeout(appState.debounceHandle);
    appState.debounceHandle = setTimeout(() => {
      loadOverview();
    }, 120);
  }

  function syncDecayUI(val) {
    appState.decay = Number(val);
    document.getElementById("decay-slider").value = appState.decay.toFixed(2);
    document.getElementById("decay-value").textContent = appState.decay.toFixed(2);
    document.querySelectorAll(".preset-chips .chip").forEach((c) => {
      c.classList.toggle("active", Math.abs(Number(c.dataset.decay) - appState.decay) < 0.001);
    });
  }

  function initEvents() {
    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    // Live input numeric sanitize + Enter key
    const newInput = document.getElementById("new-draw-input");
    newInput.addEventListener("input", () => {
      newInput.value = newInput.value.replace(/\D/g, "").slice(0, 4);
    });
    newInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") handleEvalOrAdd("eval");
    });

    document.getElementById("btn-eval-draw").addEventListener("click", () => handleEvalOrAdd("eval"));
    document.getElementById("btn-add-draw").addEventListener("click", () => handleEvalOrAdd("add"));

    // Decay slider & presets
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

    // Shrinkage & Structural toggle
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

    // Click any 4D row (in Top 4D or History) to inspect in Lookup tab
    document.body.addEventListener("click", (e) => {
      const tr = e.target.closest("tr[data-inspect]");
      if (!tr) return;
      const num = tr.dataset.inspect;
      switchTab("lookup");
      runLookup(num);
    });

    // Backtest button
    document.getElementById("btn-run-backtest").addEventListener("click", () => loadBacktest(true));
    document.getElementById("backtest-start").addEventListener("change", () => loadBacktest(true));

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
