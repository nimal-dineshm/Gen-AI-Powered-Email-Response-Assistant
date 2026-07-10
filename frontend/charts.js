// Two chart renderers for the Evaluation Report page. Both are plain
// HTML/CSS bar charts (no canvas/SVG dependency) built against the design
// tokens in styles.css, following the dataviz skill's rules: single-hue
// ordinal ramp for the ordered rating tiers (ranked low->high, never sorted
// by count), a single accent hue for the category breakdown since there is
// only one series (position on the axis already carries category identity),
// direct value labels at each bar's tip, and no dual-axis / rainbow bars.

const TIER_ORDER = ["Needs Improvement", "Fair", "Good", "Very Good", "Excellent"];
const TIER_CLASS = {
  "Needs Improvement": "tier-1",
  Fair: "tier-2",
  Good: "tier-3",
  "Very Good": "tier-4",
  Excellent: "tier-5",
};

function renderDistributionChart(container, ratingDistribution) {
  const maxCount = Math.max(1, ...Object.values(ratingDistribution));

  const rows = TIER_ORDER.map((tier) => {
    const count = ratingDistribution[tier] || 0;
    const pct = (count / maxCount) * 100;
    const cls = TIER_CLASS[tier];

    return `
      <div class="bar-row">
        <span class="bar-label">${tier}</span>
        <span class="bar-track">
          <span class="bar-fill ${cls}" style="width:${pct}%; background: var(--${cls})"></span>
        </span>
        <span class="bar-value">${count}</span>
      </div>
    `;
  }).join("");

  container.innerHTML = `
    <div class="bar-chart">${rows}</div>
    <p class="chart-legend-note">Color intensity encodes score tier, low to high &mdash; each bar is also directly labeled.</p>
  `;
}

function renderCategoryChart(container, byCategory) {
  if (!byCategory || byCategory.length === 0) {
    container.innerHTML = `<p class="chart-legend-note">No category breakdown available.</p>`;
    return;
  }

  const sorted = [...byCategory].sort((a, b) => b.mean_score - a.mean_score);
  const maxScore = Math.max(...sorted.map((c) => c.mean_score), 1);

  const rows = sorted
    .map((c) => {
      const pct = (c.mean_score / maxScore) * 100;
      return `
        <div class="bar-row">
          <span class="bar-label" title="${escapeHtml(c.key)}">${escapeHtml(c.key)}</span>
          <span class="bar-track">
            <span class="bar-fill" style="width:${pct}%; background: var(--accent)"></span>
          </span>
          <span class="bar-value">${c.mean_score}</span>
        </div>
      `;
    })
    .join("");

  container.innerHTML = `
    <div class="bar-chart">${rows}</div>
    <p class="chart-legend-note">Average FinalScore per category (n shown in the methodology table below).</p>
  `;
}
