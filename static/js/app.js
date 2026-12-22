(() => {
  const THEME_KEY = "vitarisk_theme_v3";
  let unit = "metric";
  let gender = 0;
  let lastResult = null;
  let lastBatch = null;
  let modelInfoCache = null;
  let shapMode = "full";
  let impModel = "full";
  let cmModel = "full";

  const $ = (id) => document.getElementById(id);

  // ---------- Theme ----------
  document.documentElement.setAttribute("data-theme", localStorage.getItem(THEME_KEY) || "light");
  $("themeToggle").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem(THEME_KEY, next);
  });

  // ---------- Tabs ----------
  function switchTab(name) {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const active = btn.dataset.tab === name;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
    if (name === "validation") loadValidation();
    if (name === "progress") loadHistory();
  }
  document.querySelectorAll("[data-tab]").forEach((el) =>
    el.addEventListener("click", (e) => { e.preventDefault(); switchTab(el.dataset.tab); })
  );

  // ---------- Units ----------
  function getMetricValues() {
    if (unit === "metric") {
      return {
        heightCm: parseFloat($("heightCm").value) || 170,
        weightKg: parseFloat($("weightKg").value) || 72,
      };
    }
    const ft = parseFloat($("heightFt").value) || 5;
    const inch = parseFloat($("heightIn").value) || 7;
    const lb = parseFloat($("weightLb").value) || 159;
    return { heightCm: (ft * 12 + inch) * 2.54, weightKg: lb * 0.45359237 };
  }

  function setMetricInputs(heightCm, weightKg) {
    $("heightCm").value = Math.round(heightCm * 2) / 2;
    $("weightKg").value = Math.round(weightKg * 2) / 2;
    const totalIn = heightCm / 2.54;
    const ft = Math.floor(totalIn / 12);
    const inch = Math.round(totalIn - ft * 12);
    $("heightFt").value = inch === 12 ? ft + 1 : ft;
    $("heightIn").value = inch === 12 ? 0 : inch;
    $("weightLb").value = Math.round(weightKg / 0.45359237);
    updateLiveBmi();
  }

  document.querySelectorAll(".unit-btn[data-unit]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.dataset.unit === unit) return;
      const { heightCm, weightKg } = getMetricValues();
      unit = btn.dataset.unit;
      document.querySelectorAll(".unit-btn[data-unit]").forEach((b) => b.classList.toggle("active", b.dataset.unit === unit));
      $("metricFields").classList.toggle("hidden", unit !== "metric");
      $("imperialFields").classList.toggle("hidden", unit !== "imperial");
      setMetricInputs(heightCm, weightKg);
    });
  });

  document.querySelectorAll(".seg-btn[data-gender]").forEach((btn) => {
    btn.addEventListener("click", () => {
      gender = parseInt(btn.dataset.gender, 10);
      document.querySelectorAll(".seg-btn[data-gender]").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  function updateFcvcLabel() {
    const v = parseFloat($("fcvc").value);
    const desc = v <= 1.25 ? "Rarely" : v < 2.25 ? "Sometimes" : v < 2.75 ? "Often" : "Always";
    $("fcvcLabel").textContent = `${v.toFixed(1)} • ${desc}`;
  }
  $("fcvc").addEventListener("input", updateFcvcLabel);

  function bmiVisual(bmi, std) {
    if (std === "asian") {
      if (bmi < 18.5) return { text: "Underweight", color: "#0284c7", bg: "#e0f2fe" };
      if (bmi < 23.0) return { text: "Normal (Asian)", color: "#059669", bg: "#d1fae5" };
      if (bmi < 25.0) return { text: "Overweight (Asian)", color: "#d97706", bg: "#fef3c7" };
      if (bmi < 30.0) return { text: "Obesity I (Asian)", color: "#e11d48", bg: "#ffe4e6" };
      return { text: "Obesity II+ (Asian)", color: "#dc2626", bg: "#fee2e2" };
    }
    if (bmi < 18.5) return { text: "Underweight", color: "#0284c7", bg: "#e0f2fe" };
    if (bmi < 25.0) return { text: "Normal Weight", color: "#059669", bg: "#d1fae5" };
    if (bmi < 30.0) return { text: "Overweight", color: "#d97706", bg: "#fef3c7" };
    if (bmi < 35.0) return { text: "Obesity Class I", color: "#e11d48", bg: "#ffe4e6" };
    if (bmi < 40.0) return { text: "Obesity Class II", color: "#dc2626", bg: "#fee2e2" };
    return { text: "Obesity Class III", color: "#9f1239", bg: "#fce7f3" };
  }

  function updateLiveBmi() {
    const { heightCm, weightKg } = getMetricValues();
    const hm = heightCm / 100;
    if (hm <= 0.5) return;
    const bmi = weightKg / (hm * hm);
    $("liveBmiValue").textContent = bmi.toFixed(1);
    const vis = bmiVisual(bmi, $("bmiStandard").value);
    const badge = $("liveBmiBadge");
    badge.textContent = vis.text;
    badge.style.color = vis.color;
    badge.style.background = vis.bg;
  }
  ["heightCm", "weightKg", "heightFt", "heightIn", "weightLb", "bmiStandard"].forEach((id) =>
    $(id).addEventListener("input", updateLiveBmi)
  );
  $("bmiStandard").addEventListener("change", updateLiveBmi);

  // ---------- Prediction ----------
  function buildPayload(forceSave = false) {
    const { heightCm, weightKg } = getMetricValues();
    return {
      gender,
      age: $("age").value,
      height_m: heightCm / 100,
      weight_kg: weightKg,
      waist_cm: $("waistCm").value || null,
      bmi_standard: $("bmiStandard").value,
      fcvc: $("fcvc").value,
      ncp: $("ncp").value,
      favc: $("favc").value,
      caec: $("caec").value,
      ch2o: $("ch2o").value,
      calc: $("calc").value,
      faf: $("faf").value,
      tue: $("tue").value,
      mtrans: $("mtrans").value,
      family_history: $("family_history").value,
      smoke: $("smoke").value,
      scc: $("scc").value,
      target_weight_kg: $("targetWeight").value || null,
      pace_kg_week: $("paceKg").value,
      label: $("checkinLabel").value || "Personal Check-In",
      save: forceSave || $("saveToDb").checked,
    };
  }

  async function runPrediction(forceSave = false) {
    const errEl = $("formError");
    errEl.classList.add("hidden");
    const btn = $("predictBtn");
    btn.disabled = true;
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildPayload(forceSave)),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Prediction failed");
      lastResult = data;
      renderResult(data);
      if (data.saved_id) {
        $("saveCurrentBtn").textContent = "Saved ✓";
        setTimeout(() => { $("saveCurrentBtn").textContent = "Save Check-In"; }, 1800);
        refreshHistoryCount();
      }
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
    } finally {
      btn.disabled = false;
    }
  }

  $("predictForm").addEventListener("submit", (e) => { e.preventDefault(); runPrediction(false); });
  $("saveCurrentBtn").addEventListener("click", () => runPrediction(true));

  function renderResult(data) {
    $("resultsPlaceholder").classList.add("hidden");
    $("resultsContent").classList.remove("hidden");

    const p = data.prediction;
    const lp = data.lifestyle_prediction;
    const c = data.clinical;

    $("resLabel").textContent = p.label;
    $("resLabel").style.color = p.color;
    $("resConfidence").textContent = `${p.confidence.toFixed(1)}%`;
    $("resSummary").textContent = p.summary;
    $("resRiskScore").textContent = `${p.risk_score} / 100`;
    $("resRiskBar").style.width = `${p.risk_score}%`;
    $("resRiskBar").style.background = p.color;

    $("lifeLabel").textContent = lp.label;
    $("lifeLabel").style.color = lp.color;
    $("lifeConfidence").textContent = `${lp.confidence.toFixed(1)}%`;
    $("lifeNote").textContent = lp.note;
    $("lifeRiskScore").textContent = `${lp.risk_score} / 100`;
    $("lifeRiskBar").style.width = `${lp.risk_score}%`;
    $("lifeRiskBar").style.background = lp.color;

    $("clinicalSources").textContent = c.sources;
    $("kpiBmi").textContent = c.bmi.toFixed(1);
    $("kpiWho").textContent = c.bmi_category;
    $("kpiHealthy").textContent = `${c.healthy_min_kg}–${c.healthy_max_kg} kg`;
    $("kpiWater").textContent = `Water target: ~${c.recommended_water_l} L/day`;
    $("kpiTdee").textContent = `${c.tdee} kcal/d`;
    $("kpiBmr").textContent = `BMR ${c.bmr} • ${c.activity_label} (×${c.activity_multiplier})`;

    if (data.whtr) {
      $("kpiWhtr").textContent = data.whtr.ratio.toFixed(2);
      $("kpiWhtr").style.color = data.whtr.color;
      $("kpiWhtrCat").textContent = `${data.whtr.category} (< ${data.whtr.healthy_max_waist_cm} cm)`;
    } else {
      $("kpiWhtr").textContent = "—";
      $("kpiWhtr").style.color = "inherit";
      $("kpiWhtrCat").textContent = "Add waist cm to compute";
    }

    const pl = c.planner;
    $("planMode").textContent = pl.weight_change_kg === 0 ? "Maintenance" : `${pl.weight_change_kg > 0 ? "+" : ""}${pl.weight_change_kg} kg → ${pl.target_weight_kg} kg`;
    $("planKcal").textContent = `${pl.daily_calories} kcal / day`;
    $("planMeta").textContent = pl.estimated_weeks === 0 ? "At target weight" : `~${pl.estimated_weeks} weeks at ${pl.pace_kg_week} kg/wk (ETA ${pl.estimated_date})`;
    $("macroP").textContent = `${c.macros.protein_g} g`;
    $("macroC").textContent = `${c.macros.carbs_g} g`;
    $("macroF").textContent = `${c.macros.fat_g} g`;
    $("planNote").textContent = pl.note;

    renderGauge(c.bmi, p.color, c.bmi_standard);
    renderShap();
    renderCounterfactuals(data.counterfactuals);
    renderProbBars(data.probabilities);
    renderWhatIfChart(data.what_if_curve, data.inputs.display.weight_kg);
    renderTips(data.tips);
  }

  function renderGauge(bmi, accentColor, std) {
    const svg = $("bmiGauge");
    const cx = 160, cy = 148, r = 110, minB = 14, maxB = 46;
    const toAngle = (b) => Math.PI - ((Math.min(maxB, Math.max(minB, b)) - minB) / (maxB - minB)) * Math.PI;
    const polar = (ang, rad = r) => [cx + rad * Math.cos(ang), cy - rad * Math.sin(ang)];
    const segments = std === "asian"
      ? [
          { from: 14, to: 18.5, color: "#0284c7" },
          { from: 18.5, to: 23, color: "#059669" },
          { from: 23, to: 25, color: "#d97706" },
          { from: 25, to: 30, color: "#e11d48" },
          { from: 30, to: 46, color: "#dc2626" },
        ]
      : [
          { from: 14, to: 18.5, color: "#0284c7" },
          { from: 18.5, to: 25, color: "#059669" },
          { from: 25, to: 30, color: "#d97706" },
          { from: 30, to: 35, color: "#e11d48" },
          { from: 35, to: 40, color: "#dc2626" },
          { from: 40, to: 46, color: "#9f1239" },
        ];
    const arcs = segments.map((s) => {
      const [x1, y1] = polar(toAngle(s.from));
      const [x2, y2] = polar(toAngle(s.to));
      return `<path d="M ${x1.toFixed(1)} ${y1.toFixed(1)} A ${r} ${r} 0 0 1 ${x2.toFixed(1)} ${y2.toFixed(1)}" fill="none" stroke="${s.color}" stroke-width="18" opacity="0.88"/>`;
    }).join("");
    const [nx, ny] = polar(toAngle(bmi), r - 6);
    svg.innerHTML = `
      ${arcs}
      <line x1="${cx}" y1="${cy}" x2="${nx.toFixed(1)}" y2="${ny.toFixed(1)}" stroke="${accentColor}" stroke-width="4" stroke-linecap="round"/>
      <circle cx="${cx}" cy="${cy}" r="8" fill="${accentColor}"/>
      <text x="${cx}" y="${cy - 28}" text-anchor="middle" font-size="30" font-weight="800" fill="currentColor">${bmi.toFixed(1)}</text>
      <text x="${cx}" y="${cy - 10}" text-anchor="middle" font-size="11" font-weight="600" fill="currentColor" opacity="0.6">${std === "asian" ? "BMI (Asian Cutoff)" : "BMI (WHO)"}</text>
    `;
  }

  function renderShap() {
    if (!lastResult) return;
    const items = shapMode === "full" ? lastResult.shap : lastResult.lifestyle_prediction.shap;
    const maxAbs = Math.max(...items.map((x) => Math.abs(x.contribution)), 0.01);
    $("shapBars").innerHTML = items.map((x) => {
      const pct = (Math.abs(x.contribution) / maxAbs) * 48;
      const pos = x.contribution >= 0;
      const left = pos ? 50 : 50 - pct;
      const color = pos ? "#0f766e" : "#e11d48";
      const sign = pos ? "+" : "";
      return `
        <div class="shap-row">
          <div class="shap-meta">
            <span><strong>${x.label}</strong> <span class="muted tiny">(${x.value})</span></span>
            <span class="tabular" style="color:${color};font-weight:700">${sign}${x.contribution.toFixed(2)}</span>
          </div>
          <div class="shap-track">
            <div class="shap-mid"></div>
            <div class="shap-bar" style="left:${left}%;width:${Math.max(pct, 1)}%;background:${color}"></div>
          </div>
        </div>
      `;
    }).join("");
  }
  document.querySelectorAll(".unit-btn[data-shap]").forEach((btn) => {
    btn.addEventListener("click", () => {
      shapMode = btn.dataset.shap;
      document.querySelectorAll(".unit-btn[data-shap]").forEach((b) => b.classList.toggle("active", b === btn));
      renderShap();
    });
  });

  function renderCounterfactuals(items) {
    if (!items || !items.length) {
      $("counterfactualList").innerHTML = `<p class="muted small">Your lifestyle inputs are already near the strongest healthy settings in the dataset.</p>`;
      return;
    }
    $("counterfactualList").innerHTML = items.slice(0, 6).map((c) => {
      const cls = c.delta < 0 ? "cf-good" : "cf-up";
      const sign = c.delta > 0 ? "+" : "";
      return `
        <div class="cf-item">
          <div>
            <strong class="small">${c.change}</strong>
            <div class="muted tiny">New Lifestyle prediction: ${c.new_class} (${c.new_risk_score})</div>
          </div>
          <span class="cf-delta tabular ${cls}">${sign}${c.delta} pts</span>
        </div>
      `;
    }).join("");
  }

  function renderProbBars(probs) {
    $("probBars").innerHTML = probs.map((p) => `
      <div class="bar-row">
        <div class="bar-meta">
          <span><strong>${p.label}</strong></span>
          <span class="tabular muted">${p.probability.toFixed(2)}%</span>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.max(p.probability, 0.4)}%;background:${p.color}"></div></div>
      </div>
    `).join("");
  }

  function renderWhatIfChart(points, currentWeight) {
    const svg = $("whatIfChart");
    const tooltip = $("chartTooltip");
    const W = 420, H = 220, pad = { l: 36, r: 16, t: 18, b: 30 };
    const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
    const minW = points[0].weight, maxW = points[points.length - 1].weight;
    const xPos = (w) => pad.l + ((w - minW) / (maxW - minW || 1)) * iw;
    const yPos = (s) => pad.t + ih - (s / 100) * ih;
    const pathD = points.map((pt, i) => `${i === 0 ? "M" : "L"} ${xPos(pt.weight).toFixed(1)} ${yPos(pt.risk_score).toFixed(1)}`).join(" ");
    const areaD = `${pathD} L ${xPos(maxW).toFixed(1)} ${pad.t + ih} L ${xPos(minW).toFixed(1)} ${pad.t + ih} Z`;
    const closest = points.reduce((b, p) => Math.abs(p.weight - currentWeight) < Math.abs(b.weight - currentWeight) ? p : b, points[0]);
    const grid = [0, 25, 50, 75, 100].map((v) =>
      `<line x1="${pad.l}" y1="${yPos(v)}" x2="${W - pad.r}" y2="${yPos(v)}" stroke="currentColor" opacity="0.08"/>
       <text x="${pad.l - 6}" y="${yPos(v) + 3}" text-anchor="end" font-size="9" fill="currentColor" opacity="0.55">${v}</text>`
    ).join("");
    const dots = points.map((pt, idx) =>
      `<circle class="chart-hit" data-idx="${idx}" cx="${xPos(pt.weight).toFixed(1)}" cy="${yPos(pt.risk_score).toFixed(1)}" r="8" fill="transparent" style="cursor:pointer"/>`
    ).join("");
    svg.innerHTML = `
      <defs><linearGradient id="wg" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#0f766e" stop-opacity="0.28"/><stop offset="100%" stop-color="#0f766e" stop-opacity="0.02"/></linearGradient></defs>
      ${grid}
      <path d="${areaD}" fill="url(#wg)"/>
      <path d="${pathD}" fill="none" stroke="#0f766e" stroke-width="2.5" stroke-linejoin="round"/>
      <line x1="${xPos(currentWeight).toFixed(1)}" y1="${pad.t}" x2="${xPos(currentWeight).toFixed(1)}" y2="${pad.t + ih}" stroke="${closest.color}" stroke-dasharray="4 3" stroke-width="1.5"/>
      <circle cx="${xPos(currentWeight).toFixed(1)}" cy="${yPos(closest.risk_score).toFixed(1)}" r="5" fill="${closest.color}" stroke="#fff" stroke-width="2"/>
      <text x="${pad.l}" y="${H - 8}" font-size="9" fill="currentColor" opacity="0.6">${minW} kg</text>
      <text x="${W / 2}" y="${H - 8}" text-anchor="middle" font-size="9" fill="currentColor" opacity="0.6">Current: ${currentWeight} kg</text>
      <text x="${W - pad.r}" y="${H - 8}" text-anchor="end" font-size="9" fill="currentColor" opacity="0.6">${maxW} kg</text>
      ${dots}
    `;
    svg.querySelectorAll(".chart-hit").forEach((el) => {
      el.addEventListener("mouseenter", () => {
        const pt = points[parseInt(el.dataset.idx, 10)];
        tooltip.textContent = `${pt.weight} kg • BMI ${pt.bmi} • ${pt.predicted_class} • Risk ${pt.risk_score}`;
        tooltip.style.left = `${(xPos(pt.weight) / W) * 100}%`;
        tooltip.style.top = `${(yPos(pt.risk_score) / H) * 100}%`;
        tooltip.classList.remove("hidden");
      });
      el.addEventListener("mouseleave", () => tooltip.classList.add("hidden"));
    });
  }

  function renderTips(tips) {
    $("tipsGrid").innerHTML = tips.map((t) => `
      <div class="tip-card">
        <span class="tip-cat">${t.category}</span>
        <h4>${t.title}</h4>
        <p>${t.detail}</p>
      </div>
    `).join("");
  }

  $("printReportBtn").addEventListener("click", () => window.print());
  $("exportJsonBtn").addEventListener("click", () => {
    if (!lastResult) return;
    const blob = new Blob([JSON.stringify(lastResult, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `vitarisk_assessment_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  });

  // ---------- SQLite Progress / History ----------
  async function refreshHistoryCount() {
    const res = await fetch("/api/history");
    const data = await res.json();
    $("historyCount").textContent = data.count;
    return data.items;
  }

  async function loadHistory() {
    const items = await refreshHistoryCount();
    $("historyEmpty").classList.toggle("hidden", items.length > 0);
    $("historyTableWrap").classList.toggle("hidden", items.length === 0);
    $("progressChartCard").classList.toggle("hidden", items.length < 2);
    if (items.length >= 2) renderProgressChart([...items].reverse());

    $("historyTableBody").innerHTML = items.map((h) => `
      <tr>
        <td class="muted">${new Date(h.created_at).toLocaleString()}</td>
        <td><strong>${h.label}</strong></td>
        <td class="tabular">${h.weight_kg.toFixed(1)} kg</td>
        <td class="tabular"><strong>${h.bmi.toFixed(1)}</strong></td>
        <td class="tabular">${h.whtr ? h.whtr.toFixed(2) : "—"}</td>
        <td class="tabular">${Math.round(h.tdee)} kcal</td>
        <td><span class="tag-pill" style="background:${h.color}">${h.predicted_label}</span></td>
        <td class="muted">${h.lifestyle_label} (${h.lifestyle_risk_score})</td>
        <td>
          <div class="btn-group">
            <button type="button" class="btn-secondary" data-load-id="${h.id}">Load</button>
            <button type="button" class="btn-secondary" data-del-id="${h.id}">Del</button>
          </div>
        </td>
      </tr>
    `).join("");

    document.querySelectorAll("[data-del-id]").forEach((btn) =>
      btn.addEventListener("click", async () => {
        await fetch(`/api/history/${btn.dataset.delId}`, { method: "DELETE" });
        loadHistory();
      })
    );
    document.querySelectorAll("[data-load-id]").forEach((btn) =>
      btn.addEventListener("click", () => {
        const rec = items.find((i) => String(i.id) === btn.dataset.loadId);
        if (!rec) return;
        const d = rec.inputs;
        gender = d.gender === "Male" ? 1 : 0;
        document.querySelectorAll(".seg-btn[data-gender]").forEach((b) => b.classList.toggle("active", parseInt(b.dataset.gender, 10) === gender));
        $("age").value = d.age;
        setMetricInputs(d.height_m * 100, d.weight_kg);
        $("waistCm").value = d.waist_cm || "";
        $("fcvc").value = d.fcvc; updateFcvcLabel();
        $("ncp").value = Math.round(d.ncp);
        $("favc").value = d.favc;
        $("caec").value = d.caec;
        $("ch2o").value = d.ch2o;
        $("calc").value = d.calc;
        $("faf").value = Math.round(d.faf);
        $("tue").value = Math.round(d.tue);
        $("mtrans").value = d.mtrans;
        $("family_history").value = d.family_history;
        $("smoke").value = d.smoke;
        $("scc").value = d.scc;
        switchTab("assess");
        runPrediction(false);
      })
    );
  }

  function renderProgressChart(ascItems) {
    const svg = $("progressChart");
    const W = 760, H = 220, pad = { l: 48, r: 48, t: 20, b: 32 };
    const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
    const weights = ascItems.map((i) => i.weight_kg);
    const bmis = ascItems.map((i) => i.bmi);
    const wMin = Math.min(...weights) - 2, wMax = Math.max(...weights) + 2;
    const bMin = Math.min(...bmis) - 1, bMax = Math.max(...bmis) + 1;
    const xPos = (i) => pad.l + (i / (ascItems.length - 1 || 1)) * iw;
    const yW = (w) => pad.t + ih - ((w - wMin) / (wMax - wMin || 1)) * ih;
    const yB = (b) => pad.t + ih - ((b - bMin) / (bMax - bMin || 1)) * ih;
    const wPath = ascItems.map((it, i) => `${i === 0 ? "M" : "L"} ${xPos(i).toFixed(1)} ${yW(it.weight_kg).toFixed(1)}`).join(" ");
    const bPath = ascItems.map((it, i) => `${i === 0 ? "M" : "L"} ${xPos(i).toFixed(1)} ${yB(it.bmi).toFixed(1)}`).join(" ");
    svg.innerHTML = `
      <path d="${wPath}" fill="none" stroke="#0f766e" stroke-width="2.5"/>
      <path d="${bPath}" fill="none" stroke="#d97706" stroke-width="2" stroke-dasharray="5 3"/>
      ${ascItems.map((it, i) => `<circle cx="${xPos(i)}" cy="${yW(it.weight_kg)}" r="4" fill="#0f766e"/>`).join("")}
      ${ascItems.map((it, i) => `<circle cx="${xPos(i)}" cy="${yB(it.bmi)}" r="3.5" fill="#d97706"/>`).join("")}
      <text x="${pad.l}" y="13" font-size="10" fill="#0f766e" font-weight="700">● Weight (kg): ${wMin.toFixed(0)}–${wMax.toFixed(0)}</text>
      <text x="${W - pad.r}" y="13" text-anchor="end" font-size="10" fill="#d97706" font-weight="700">● BMI: ${bMin.toFixed(1)}–${bMax.toFixed(1)}</text>
      <text x="${pad.l}" y="${H - 8}" font-size="9.5" fill="currentColor" opacity="0.6">${ascItems[0].label}</text>
      <text x="${W - pad.r}" y="${H - 8}" text-anchor="end" font-size="9.5" fill="currentColor" opacity="0.6">${ascItems[ascItems.length - 1].label}</text>
    `;
  }

  $("clearHistoryBtn").addEventListener("click", async () => {
    if (!confirm("Delete all saved SQLite check-ins?")) return;
    await fetch("/api/history", { method: "DELETE" });
    loadHistory();
  });

  // ---------- Batch CSV ----------
  async function runBatchFile(file) {
    $("batchError").classList.add("hidden");
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await fetch("/api/batch-predict", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Batch prediction failed");
      lastBatch = data;
      renderBatch(data);
    } catch (err) {
      $("batchError").textContent = err.message;
      $("batchError").classList.remove("hidden");
    }
  }
  $("csvFileInput").addEventListener("change", (e) => { if (e.target.files?.[0]) runBatchFile(e.target.files[0]); });
  const dz = $("csvDropzone");
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("dragover"); if (e.dataTransfer.files?.[0]) runBatchFile(e.dataTransfer.files[0]); });
  $("runSampleBatchBtn").addEventListener("click", async () => {
    const csvText = await (await fetch("/api/sample-csv")).text();
    await runBatchFile(new File([csvText], "uci_sample_cohort.csv", { type: "text/csv" }));
  });

  function renderBatch(data) {
    $("batchResults").classList.remove("hidden");
    $("batchTotal").textContent = data.total;
    $("batchOk").textContent = data.succeeded;
    $("batchFail").textContent = data.failed;
    $("batchDistBars").innerHTML = data.distribution.map((d) =>
      `<div class="dist-card" style="border-left-color:${d.color}"><strong class="tabular">${d.count}</strong><span>${d.label}</span></div>`
    ).join("");
    $("batchTableBody").innerHTML = data.results.map((r) => {
      if (r.error) return `<tr><td>${r.row}</td><td>${r.id}</td><td colspan="7" style="color:#dc2626">${r.error}</td></tr>`;
      return `
        <tr>
          <td>${r.row}</td><td>${r.id}</td><td>${r.gender}</td><td>${r.age}</td>
          <td class="tabular"><strong>${r.bmi.toFixed(1)}</strong></td>
          <td><span class="tag-pill" style="background:${r.color}">${r.prediction}</span></td>
          <td class="tabular">${r.confidence.toFixed(1)}%</td>
          <td class="muted">${r.lifestyle_prediction} (${r.lifestyle_risk_score})</td>
          <td class="muted">${r.imputed_count === 0 ? "None" : `${r.imputed_count} median`}</td>
        </tr>`;
    }).join("");
  }

  $("downloadBatchCsvBtn").addEventListener("click", () => {
    if (!lastBatch) return;
    const header = "row,id,gender,age,height_m,weight_kg,bmi,prediction,confidence,lifestyle_prediction,lifestyle_risk_score,imputed_count,error\n";
    const body = lastBatch.results.map((r) =>
      [r.row, r.id, r.gender || "", r.age || "", r.height_m || "", r.weight_kg || "", r.bmi || "", r.prediction || "", r.confidence || "", r.lifestyle_prediction || "", r.lifestyle_risk_score || "", r.imputed_count ?? "", (r.error || "").replace(/,/g, ";")].join(",")
    ).join("\n");
    const blob = new Blob([header + body], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "vitarisk_batch_predictions.csv";
    a.click();
    URL.revokeObjectURL(a.href);
  });

  // ---------- Real Model Validation ----------
  async function loadValidation() {
    if (!modelInfoCache) {
      modelInfoCache = await (await fetch("/api/model-info")).json();
    }
    const { metrics, classes, feature_labels } = modelInfoCache;
    const ds = metrics.dataset;
    $("heroCvAcc").textContent = `${metrics.full_model.cv_accuracy_mean.toFixed(1)}%`;
    $("heroLifeAcc").textContent = `${metrics.lifestyle_model.cv_accuracy_mean.toFixed(1)}%`;
    $("heroCleanRows").textContent = ds.rows_clean.toLocaleString();

    $("valSubtitle").textContent = `${ds.name} — trained ${new Date(metrics.trained_at).toLocaleString()}`;
    $("valStats").innerHTML = `
      <div class="stat-chip"><span class="stat-val">${ds.rows_raw.toLocaleString()}</span><span class="stat-lbl">Raw UCI Rows</span></div>
      <div class="stat-chip"><span class="stat-val">${ds.duplicates_removed}</span><span class="stat-lbl">Duplicates Removed</span></div>
      <div class="stat-chip"><span class="stat-val">${ds.train_rows.toLocaleString()}</span><span class="stat-lbl">Train Split (80%)</span></div>
      <div class="stat-chip"><span class="stat-val">${ds.test_rows.toLocaleString()}</span><span class="stat-lbl">Held-Out Test (20%)</span></div>
      <div class="stat-chip"><span class="stat-val">${metrics.full_model.test_accuracy}%</span><span class="stat-lbl">XGB16 Test Acc</span></div>
      <div class="stat-chip"><span class="stat-val">${metrics.full_model.macro_f1}%</span><span class="stat-lbl">XGB16 Macro F1</span></div>
    `;
    $("valNote").textContent = ds.note;

    $("benchmarkBars").innerHTML = metrics.benchmarks.map((b, i) => `
      <div class="bar-row">
        <div class="bar-meta">
          <span><strong>${b.model}</strong> <span class="muted tiny">• ${b.features}</span></span>
          <span class="tabular"><strong>${b.test_accuracy.toFixed(2)}%</strong> <span class="muted tiny">(CV ${b.cv_accuracy_mean.toFixed(1)}±${b.cv_accuracy_std.toFixed(1)}%)</span></span>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${b.test_accuracy}%;background:${i === 0 ? "#0f766e" : b.model.includes("Lifestyle") ? "#d97706" : "#64748b"}"></div></div>
      </div>
    `).join("");

    renderImpBars(metrics, feature_labels);
    renderConfusionMatrix(metrics, classes);

    $("perClassBody").innerHTML = metrics.full_model.per_class.map((pc) => {
      const meta = classes.find((c) => c.key === pc.key);
      return `
        <tr>
          <td><span class="tag-pill" style="background:${meta.color}">${meta.short}</span></td>
          <td class="tabular">${pc.precision}%</td>
          <td class="tabular">${pc.recall}%</td>
          <td class="tabular"><strong>${pc.f1}%</strong></td>
          <td class="tabular muted">${pc.support}</td>
        </tr>`;
    }).join("");
  }

  function renderImpBars(metrics, labels) {
    const items = (impModel === "full" ? metrics.full_model : metrics.lifestyle_model).feature_importances.slice(0, 10);
    const maxPct = Math.max(...items.map((x) => x.gain_pct), 1);
    $("featureImpBars").innerHTML = items.map((f) => `
      <div class="bar-row">
        <div class="bar-meta">
          <span><strong>${labels[f.feature] || f.feature}</strong></span>
          <span class="tabular muted">${f.gain_pct}% gain</span>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${(f.gain_pct / maxPct) * 100}%;background:${impModel === "full" ? "#0f766e" : "#d97706"}"></div></div>
      </div>
    `).join("");
  }

  function renderConfusionMatrix(metrics, classes) {
    const cm = (cmModel === "full" ? metrics.full_model : metrics.lifestyle_model).confusion_matrix;
    const hdr = `<tr><th>True \\ Pred</th>${classes.map((c) => `<th>${c.short.slice(0, 6)}</th>`).join("")}</tr>`;
    const body = cm.map((row, rIdx) => {
      const rowMax = Math.max(...row, 1);
      return `<tr><th>${classes[rIdx].short}</th>${row.map((val, cIdx) => {
        const alpha = val === 0 ? 0 : (0.12 + 0.65 * (val / rowMax)).toFixed(2);
        const bg = val === 0 ? "transparent" : (rIdx === cIdx ? `rgba(15,118,110,${alpha})` : `rgba(220,38,38,${alpha})`);
        const fg = val > rowMax * 0.55 ? "#fff" : "inherit";
        return `<td style="background:${bg};color:${fg};font-variant-numeric:tabular-nums">${val}</td>`;
      }).join("")}</tr>`;
    }).join("");
    $("confusionMatrixWrap").innerHTML = `<table class="cm-table"><thead>${hdr}</thead><tbody>${body}</tbody></table>`;
  }

  document.querySelectorAll(".unit-btn[data-impmodel]").forEach((btn) =>
    btn.addEventListener("click", () => {
      impModel = btn.dataset.impmodel;
      document.querySelectorAll(".unit-btn[data-impmodel]").forEach((b) => b.classList.toggle("active", b === btn));
      if (modelInfoCache) renderImpBars(modelInfoCache.metrics, modelInfoCache.feature_labels);
    })
  );
  document.querySelectorAll(".unit-btn[data-cm]").forEach((btn) =>
    btn.addEventListener("click", () => {
      cmModel = btn.dataset.cm;
      document.querySelectorAll(".unit-btn[data-cm]").forEach((b) => b.classList.toggle("active", b === btn));
      if (modelInfoCache) renderConfusionMatrix(modelInfoCache.metrics, modelInfoCache.classes);
    })
  );

  // Init
  updateLiveBmi();
  updateFcvcLabel();
  refreshHistoryCount();
  runPrediction(false);
})();
