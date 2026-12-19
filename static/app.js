(function () {
  "use strict";

  const personas = window.__INITIAL_PERSONAS__ || {};
  let allCareers = [];
  let dsPage = 1;
  let dsCareerFilter = "";

  // DOM helpers
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  // Tab navigation
  function activateTab(tabName) {
    $$(".nav-tab").forEach((btn) => {
      const isActive = btn.dataset.tab === tabName;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", String(isActive));
    });
    $$(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
    if (tabName === "careers" && allCareers.length === 0) {
      loadCareers();
    }
    if (tabName === "dataset") {
      loadDatasetSample(dsPage);
    }
  }

  $$(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });

  // Chip selection logic
  function updateCounts() {
    $("#skill-count").textContent = $$("#skills-chips .chip.selected").length;
    $("#interest-count").textContent = $$("#interests-chips .chip.selected").length;
  }

  function wireChips(containerSelector) {
    $$(containerSelector + " .chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        chip.classList.toggle("selected");
        updateCounts();
      });
    });
  }

  wireChips("#skills-chips");
  wireChips("#interests-chips");

  // Slider live values
  $$("input[type='range'][data-slider-target]").forEach((slider) => {
    const out = document.getElementById(slider.dataset.sliderTarget);
    const sync = () => {
      if (out) out.textContent = Number(slider.value).toFixed(1);
    };
    slider.addEventListener("input", sync);
    sync();
  });

  // Load sample persona into form
  function applyPersona(key) {
    const p = personas[key];
    if (!p) return;

    $$(".persona-btn").forEach((b) => b.classList.toggle("active", b.dataset.persona === key));

    $("#age").value = p.age;
    $("#cgpa").value = p.cgpa;
    $("#education_level").value = p.education_level;
    $("#academic_stream").value = p.academic_stream;
    $("#experience_years").value = p.experience_years;

    const skillSet = new Set((p.skills || []).map((s) => s.toLowerCase()));
    $$("#skills-chips .chip").forEach((chip) => {
      chip.classList.toggle("selected", skillSet.has(chip.dataset.value.toLowerCase()));
    });

    const intSet = new Set((p.interests || []).map((i) => i.toLowerCase()));
    $$("#interests-chips .chip").forEach((chip) => {
      chip.classList.toggle("selected", intSet.has(chip.dataset.value.toLowerCase()));
    });

    $$("input[type='range'][data-slider-target]").forEach((slider) => {
      if (p[slider.name] !== undefined) {
        slider.value = p[slider.name];
        const out = document.getElementById(slider.dataset.sliderTarget);
        if (out) out.textContent = Number(slider.value).toFixed(1);
      }
    });

    updateCounts();
  }

  $$(".persona-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyPersona(btn.dataset.persona);
      submitPrediction();
    });
  });

  function gatherPayload() {
    const payload = {
      age: Number($("#age").value),
      cgpa: Number($("#cgpa").value),
      education_level: $("#education_level").value,
      academic_stream: $("#academic_stream").value,
      experience_years: Number($("#experience_years").value),
      skills: $$("#skills-chips .chip.selected").map((c) => c.dataset.value),
      interests: $$("#interests-chips .chip.selected").map((c) => c.dataset.value),
      top_k: 5,
    };
    $$("input[type='range']").forEach((slider) => {
      payload[slider.name] = Number(slider.value);
    });
    return payload;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderRecommendations(data) {
    const container = $("#results-container");
    const subtitle = $("#results-subtitle");
    const strengths = (data.profile_summary.top_strengths || [])
      .map((s) => `<span class="strength-pill">${escapeHtml(s.trait)}: ${Number(s.score).toFixed(1)}/10</span>`)
      .join("");

    subtitle.textContent = `Powered by ${data.model_used} (${data.model_test_accuracy}% test accuracy) · ${data.profile_summary.skill_count} skills & ${data.profile_summary.interest_count} interests analyzed.`;

    const cardsHtml = data.recommendations
      .map((rec, idx) => {
        const isTop = idx === 0;
        const matchedTags = rec.matched_skills.length
          ? rec.matched_skills.map((s) => `<span class="tag match">${escapeHtml(s)}</span>`).join("")
          : `<span class="tag neutral">None matched yet</span>`;
        const missingTags = rec.missing_skills.length
          ? rec.missing_skills.slice(0, 5).map((s) => `<span class="tag gap">${escapeHtml(s)}</span>`).join("")
          : `<span class="tag match">Full core skill coverage</span>`;
        const roadmapItems = rec.roadmap.map((step) => `<li>${escapeHtml(step)}</li>`).join("");
        const certs = rec.certifications.map(escapeHtml).join(" · ");

        return `
          <article class="rec-card ${isTop ? "top-match" : ""}">
            <div class="rec-top">
              <div>
                <span class="rank-badge ${isTop ? "gold" : "regular"}">${isTop ? "#1 Best Match" : `Rank #${idx + 1}`}</span>
                <h3 class="rec-title">${escapeHtml(rec.career)}</h3>
                <div class="rec-domain">${escapeHtml(rec.domain)}</div>
              </div>
              <div class="score-box">
                <div class="score-num">${rec.ml_probability.toFixed(1)}%</div>
                <div class="score-lbl">ML Confidence</div>
              </div>
            </div>
            <p class="rec-summary">${escapeHtml(rec.summary)}</p>
            <div class="progress-row">
              <div class="mini-metric">
                <div class="mini-metric-top"><span>ML Probability</span><span>${rec.ml_probability.toFixed(1)}%</span></div>
                <div class="bar-track"><div class="bar-fill ml" style="width:${Math.min(100, rec.ml_probability)}%"></div></div>
              </div>
              <div class="mini-metric">
                <div class="mini-metric-top"><span>Skill Coverage</span><span>${rec.skill_match_pct.toFixed(0)}%</span></div>
                <div class="bar-track"><div class="bar-fill skill" style="width:${Math.min(100, rec.skill_match_pct)}%"></div></div>
              </div>
              <div class="mini-metric">
                <div class="mini-metric-top"><span>Interest Fit</span><span>${rec.interest_match_pct.toFixed(0)}%</span></div>
                <div class="bar-track"><div class="bar-fill interest" style="width:${Math.min(100, rec.interest_match_pct)}%"></div></div>
              </div>
            </div>
            <div class="meta-strip">
              <span><strong>Salary (India):</strong> ${escapeHtml(rec.salary_range_inr)}</span>
              <span><strong>Global:</strong> ${escapeHtml(rec.salary_range_usd)}</span>
              <span><strong>Demand:</strong> ${escapeHtml(rec.demand)}</span>
              <span><strong>Growth:</strong> ${escapeHtml(rec.growth_outlook)}</span>
            </div>
            <div class="skills-gap-grid">
              <div>
                <div class="skill-col-title">Matched Skills (${rec.matched_skills.length})</div>
                <div class="tag-list">${matchedTags}</div>
              </div>
              <div>
                <div class="skill-col-title">Recommended To Learn (${rec.missing_skills.length})</div>
                <div class="tag-list">${missingTags}</div>
              </div>
            </div>
            ${
              idx < 2
                ? `<div class="roadmap-box">
                    <div class="skill-col-title" style="margin-bottom:2px;">Personalized Learning Roadmap</div>
                    <ol class="roadmap-list">${roadmapItems}</ol>
                    <div class="cert-row"><strong>Suggested Certifications:</strong> ${certs}</div>
                  </div>`
                : `<div class="cert-row" style="margin-top:4px;"><strong>Certifications:</strong> ${certs}</div>`
            }
          </article>
        `;
      })
      .join("");

    container.innerHTML = `
      <div class="strength-bar">
        <strong>Your Top Strengths:</strong>
        ${strengths}
      </div>
      ${cardsHtml}
    `;
  }

  async function submitPrediction() {
    const btn = $("#predict-btn");
    btn.disabled = true;
    try {
      const res = await fetch("/recommend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(gatherPayload()),
      });
      const data = await res.json();
      if (res.ok && data.status === "ok") {
        renderRecommendations(data);
      } else {
        $("#results-container").innerHTML = `<div class="rec-card"><strong>Error:</strong> ${escapeHtml(data.message || "Unable to generate recommendation.")}</div>`;
      }
    } catch (err) {
      $("#results-container").innerHTML = `<div class="rec-card"><strong>Network Error:</strong> ${escapeHtml(err.message)}</div>`;
    } finally {
      btn.disabled = false;
    }
  }

  $("#career-form").addEventListener("submit", (e) => {
    e.preventDefault();
    submitPrediction();
  });

  // Careers Directory
  function renderCareers(list) {
    const grid = $("#careers-grid");
    if (!list.length) {
      grid.innerHTML = `<p style="color:var(--color-text-muted);">No matching careers found.</p>`;
      return;
    }
    grid.innerHTML = list
      .map((c) => {
        const skills = c.core_skills.map((s) => `<span class="tag neutral">${escapeHtml(s)}</span>`).join("");
        return `
          <article class="career-dir-card">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;">
              <div>
                <h3 style="margin:0;font-size:1.02rem;font-weight:700;">${escapeHtml(c.name)}</h3>
                <div style="font-size:0.78rem;color:var(--color-text-subtle);">${escapeHtml(c.domain)}</div>
              </div>
              <span class="demand-pill">${escapeHtml(c.demand)}</span>
            </div>
            <p style="margin:0;font-size:0.83rem;color:var(--color-text-muted);">${escapeHtml(c.summary)}</p>
            <div class="tag-list">${skills}</div>
            <div style="margin-top:auto;padding-top:8px;border-top:1px dashed var(--color-border);display:flex;justify-content:space-between;font-size:0.78rem;color:var(--color-text-muted);">
              <span><strong>${escapeHtml(c.salary_range_inr)}</strong></span>
              <span>${escapeHtml(c.growth_outlook)}</span>
            </div>
          </article>
        `;
      })
      .join("");
  }

  async function loadCareers() {
    const res = await fetch("/api/careers");
    const data = await res.json();
    allCareers = data.careers || [];
    renderCareers(allCareers);
  }

  $("#career-search").addEventListener("input", (e) => {
    const q = e.target.value.trim().toLowerCase();
    const filtered = allCareers.filter(
      (c) =>
        c.name.toLowerCase().includes(q) ||
        c.domain.toLowerCase().includes(q) ||
        c.core_skills.some((s) => s.toLowerCase().includes(q))
    );
    renderCareers(filtered);
  });

  // Dataset Explorer
  async function loadDatasetSample(page) {
    const params = new URLSearchParams({ page: String(page), page_size: "12" });
    if (dsCareerFilter) params.set("career", dsCareerFilter);
    const res = await fetch("/api/dataset-sample?" + params.toString());
    const data = await res.json();

    const filterSel = $("#dataset-filter");
    if (filterSel.options.length <= 1 && data.careers) {
      data.careers.forEach((c) => {
        const opt = document.createElement("option");
        opt.value = c;
        opt.textContent = c;
        filterSel.appendChild(opt);
      });
    }

    const displayCols = [
      "Candidate_ID",
      "Age",
      "Education_Level",
      "Academic_Stream",
      "CGPA",
      "Experience_Years",
      "Skills",
      "Interests",
      "Recommended_Career",
    ];
    $("#dataset-table thead").innerHTML =
      "<tr>" + displayCols.map((col) => `<th>${escapeHtml(col.replace(/_/g, " "))}</th>`).join("") + "</tr>";

    $("#dataset-table tbody").innerHTML = data.rows
      .map(
        (row) =>
          "<tr>" +
          displayCols
            .map((col) => {
              const val = row[col];
              if (col === "Recommended_Career") {
                return `<td><span class="tag match">${escapeHtml(val)}</span></td>`;
              }
              if (col === "Candidate_ID" || col === "CGPA" || col === "Age" || col === "Experience_Years") {
                return `<td class="mono">${escapeHtml(val)}</td>`;
              }
              return `<td>${escapeHtml(val)}</td>`;
            })
            .join("") +
          "</tr>"
      )
      .join("");

    dsPage = data.page;
    $("#dataset-page-info").textContent = `Page ${data.page} of ${data.total_pages} (${data.total_rows} records)`;
    $("#ds-prev").disabled = data.page <= 1;
    $("#ds-next").disabled = data.page >= data.total_pages;
  }

  $("#ds-prev").addEventListener("click", () => {
    if (dsPage > 1) loadDatasetSample(dsPage - 1);
  });
  $("#ds-next").addEventListener("click", () => {
    loadDatasetSample(dsPage + 1);
  });
  $("#dataset-filter").addEventListener("change", (e) => {
    dsCareerFilter = e.target.value;
    dsPage = 1;
    loadDatasetSample(1);
  });

  // Boot: read optional URL parameters for direct view/persona navigation
  const urlParams = new URLSearchParams(window.location.search);
  const initialPersona = urlParams.get("persona") || "ai_researcher";
  const initialTab = urlParams.get("tab") || "predictor";

  applyPersona(initialPersona);
  submitPrediction();
  if (initialTab !== "predictor") {
    activateTab(initialTab);
  }
})();

