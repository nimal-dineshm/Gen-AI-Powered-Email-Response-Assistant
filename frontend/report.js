async function loadReport() {
  const root = document.getElementById("report-root");

  let data;
  try {
    const res = await fetch("/results-summary");
    data = await res.json();
  } catch {
    data = { success: false, error: "Could not reach the backend." };
  }

  if (!data.success) {
    root.innerHTML = `
      <div class="page-header">
        <h1>Evaluation report</h1>
      </div>
      <div class="card report-empty">
        <p>${escapeHtml(data.error || "No evaluation report yet.")}</p>
        <p style="margin-top: 10px"><a href="/">Try it yourself &rarr;</a></p>
      </div>
    `;
    return;
  }

  const generatedAt = data.generated_at
    ? new Date(data.generated_at).toLocaleString()
    : "unknown";

  root.innerHTML = `
    <div class="page-header">
      <h1>Evaluation report</h1>
      <p>Offline batch results over ${data.n_items} dataset emails. Generated ${escapeHtml(generatedAt)}.</p>
    </div>

    <div class="hero-stats">
      <div class="stat-tile">
        <div class="stat-label">Overall system score</div>
        <div class="stat-value">${data.overall.mean}</div>
        <div class="stat-sub">median ${data.overall.median} &middot; stdev ${data.overall.stdev}</div>
      </div>
      <div class="stat-tile">
        <div class="stat-label">Emails evaluated</div>
        <div class="stat-value">${data.n_items}</div>
        <div class="stat-sub">from the synthetic dataset</div>
      </div>
      <div class="stat-tile">
        <div class="stat-label">Metric validation</div>
        <div class="stat-value">${
          data.validation
            ? `${data.validation.sanity_checks_passed}/${data.validation.sanity_checks_total}`
            : "&mdash;"
        }</div>
        <div class="stat-sub">${
          data.validation
            ? "perturbation sanity checks passed"
            : "run evaluation.validate_metrics"
        }</div>
      </div>
    </div>

    <div class="charts-grid">
      <div class="card">
        <h2>Score distribution</h2>
        <div id="distribution-chart"></div>
      </div>
      <div class="card">
        <h2>Score by category</h2>
        <div id="category-chart"></div>
      </div>
    </div>

    <div class="examples-grid">
      <div class="card">
        <h2>Best 5</h2>
        <div class="example-card-list">${renderExampleCards(data.best_5)}</div>
      </div>
      <div class="card">
        <h2>Worst 5</h2>
        <div class="example-card-list">${renderExampleCards(data.worst_5)}</div>
      </div>
    </div>

    <div class="card">
      <details class="methodology">
        <summary>Methodology &amp; scoring weights</summary>
        <div class="methodology-body">
          <div>
            <div class="weight-row"><span>Coverage (asks answered)</span><span>${(data.scoring_weights.coverage * 100).toFixed(0)}%</span></div>
            <div class="weight-row"><span>LLM-judge qualitative average</span><span>${(data.scoring_weights.judge_qualitative_avg * 100).toFixed(0)}%</span></div>
            <div class="weight-row"><span>Hallucination penalty</span><span>${(data.scoring_weights.hallucination * 100).toFixed(0)}%</span></div>
            <div class="weight-row"><span>BERTScore vs. ideal reply</span><span>${(data.scoring_weights.bertscore * 100).toFixed(0)}%</span></div>
          </div>
          ${renderValidationNotes(data.validation)}
        </div>
      </details>
    </div>

    <div class="back-cta">
      <a href="/">Try it yourself &rarr;</a>
    </div>
  `;

  renderDistributionChart(document.getElementById("distribution-chart"), data.rating_distribution || {});
  renderCategoryChart(document.getElementById("category-chart"), data.by_category || []);
}

function renderExampleCards(examples) {
  if (!examples || examples.length === 0) {
    return `<p class="chart-legend-note">No examples available.</p>`;
  }

  return examples
    .map((ex) => {
      const tier = tierFor(ex.score);
      return `
        <div class="example-card">
          <div class="example-card-top">
            <span class="example-card-subject">${escapeHtml(ex.subject || "Untitled")}</span>
            <span class="score-pill ${tier.cls}">${ex.score}</span>
          </div>
          <div class="example-card-reason">${escapeHtml(ex.category)} &middot; ${escapeHtml(ex.reason || "")}</div>
        </div>
      `;
    })
    .join("");
}

function renderValidationNotes(validation) {
  if (!validation) {
    return `<p>No metric validation report yet &mdash; run <code>python -m evaluation.validate_metrics</code>.</p>`;
  }

  return `
    <p>
      <strong>Metric validation</strong> is automated perturbation/sanity testing,
      not human evaluation &mdash; see the README for full limitations.
      ${validation.sanity_checks_passed}/${validation.sanity_checks_total} sanity
      checks passed (ideal &ge; generated &gt; deliberately-degraded variants).
      Coverage/BERTScore Spearman correlation: ${validation.coverage_bertscore_spearman_correlation ?? "n/a"}.
    </p>
  `;
}

document.addEventListener("DOMContentLoaded", loadReport);
