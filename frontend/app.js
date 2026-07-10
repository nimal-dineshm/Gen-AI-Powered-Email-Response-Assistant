const emailInput = document.getElementById("email-input");
const toneInput = document.getElementById("tone-input");
const lengthInput = document.getElementById("length-input");
const instructionInput = document.getElementById("instruction-input");
const apiKeyInput = document.getElementById("api-key-input");

const emailError = document.getElementById("email-error");

const generateBtn = document.getElementById("generate-btn");
const generateBtnLabel = document.getElementById("generate-btn-label");

const resultEmpty = document.getElementById("result-empty");
const resultContent = document.getElementById("result-content");
const replyBox = document.getElementById("reply-box");
const copyBtn = document.getElementById("copy-btn");
const evalPanel = document.getElementById("eval-panel");

function setLoading(isLoading) {
  generateBtn.disabled = isLoading;
  generateBtnLabel.innerHTML = isLoading
    ? '<span class="spinner"></span> Generating&hellip;'
    : "Generate reply";
}

function friendlyError(message) {
  const m = (message || "").toLowerCase();

  if (m.includes("invalid") && m.includes("key")) {
    return "That Gemini API key looks invalid. Double-check it at aistudio.google.com/apikey and try again.";
  }
  if (m.includes("quota")) {
    return "Gemini's usage quota is exhausted for this key. Try again later or use a different key.";
  }
  if (m.includes("no gemini api key")) {
    return "Add your Gemini API key above, or set GEMINI_API_KEY on the server.";
  }
  return message || "Something went wrong generating this reply.";
}

// Renders a {label: number} object generically -- values <= 1 are treated
// as ratios (shown as a percentage), values > 1 as an out-of-10 judge score.
// Deliberately does not hardcode specific field names.
function renderSubScores(subScores) {
  const rows = Object.entries(subScores)
    .map(([label, value]) => {
      const isRatio = value <= 1;
      const pct = isRatio ? value * 100 : (value / 10) * 100;
      const display = isRatio ? `${Math.round(value * 100)}%` : `${value}/10`;
      const prettyLabel = label.replace(/_/g, " ");

      return `
        <div class="subscore-row">
          <span class="subscore-label">${escapeHtml(prettyLabel)}</span>
          <span class="subscore-track"><span class="subscore-fill" style="width:${pct}%"></span></span>
          <span class="subscore-value">${display}</span>
        </div>
      `;
    })
    .join("");

  return `<div class="subscore-grid">${rows}</div>`;
}

function renderAsks(asks) {
  if (!asks || asks.length === 0) return "";

  const items = asks
    .map(
      (a) => `
        <li>
          <span class="ask-status ${a.status}">${a.status}</span>
          <span>${escapeHtml(a.ask)}</span>
        </li>
      `
    )
    .join("");

  return `<ul class="asks-list">${items}</ul>`;
}

function renderRetrievedExamples(examples) {
  if (!examples || examples.length === 0) return "";

  const rows = examples
    .map(
      (ex, i) => `
        <div class="example-row">
          <span class="example-rank">#${i + 1}</span>
          <strong>${escapeHtml(ex.subject || "Untitled")}</strong>
          &mdash; ${escapeHtml(ex.category || "")} &middot; similarity ${ex.similarity}
        </div>
      `
    )
    .join("");

  return `
    <details class="examples-accordion">
      <summary>Grounded on ${examples.length} similar past ${
    examples.length === 1 ? "reply" : "replies"
  }</summary>
      ${rows}
    </details>
  `;
}

function renderEvaluation(evaluation) {
  if (!evaluation) {
    evalPanel.innerHTML = `<p class="eval-degraded">Couldn't score this reply right now, but it generated fine.</p>`;
    evalPanel.style.display = "block";
    return;
  }

  const tier = tierFor(evaluation.accuracy_score);

  evalPanel.innerHTML = `
    <div class="eval-header">
      <h3>How this reply scored</h3>
      <span class="score-pill ${tier.cls}">
        <span class="score-number">${evaluation.accuracy_score}/100</span>
        <span>${tier.label}</span>
      </span>
    </div>
    ${renderSubScores(evaluation.sub_scores)}
    <div class="reasoning-callout">${escapeHtml(evaluation.feedback || "")}</div>
    ${renderAsks(evaluation.asks)}
  `;
  evalPanel.style.display = "block";
}

async function handleGenerate() {
  const email = emailInput.value.trim();

  emailError.style.display = "none";
  emailInput.classList.remove("field-error");

  if (!email) {
    emailError.style.display = "block";
    emailInput.classList.add("field-error");
    emailInput.focus();
    return;
  }

  setLoading(true);
  resultEmpty.style.display = "none";
  resultContent.style.display = "none";
  evalPanel.style.display = "none";

  try {
    const res = await fetch("/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        email,
        tone: toneInput.value,
        length: lengthInput.value,
        additional_instruction: instructionInput.value.trim(),
        api_key: apiKeyInput.value.trim(),
      }),
    });

    const data = await res.json();

    if (!res.ok || !data.success) {
      showToast(friendlyError(data.error), "error");
      resultEmpty.style.display = "block";
      resultEmpty.textContent = friendlyError(data.error);
      return;
    }

    replyBox.textContent = data.reply;
    resultContent.style.display = "block";

    const examplesHtml = renderRetrievedExamples(data.retrieved_examples);
    renderEvaluation(data.evaluation);
    if (examplesHtml) {
      evalPanel.innerHTML += examplesHtml;
    }
  } catch (err) {
    showToast(
      "Can't reach the backend right now. If running locally, make sure uvicorn is running; if using the hosted version, it may be waking from sleep -- try again shortly.",
      "error"
    );
    resultEmpty.style.display = "block";
  } finally {
    setLoading(false);
  }
}

copyBtn.addEventListener("click", async () => {
  const text = replyBox.textContent.trim();
  if (!text) {
    showToast("Nothing to copy", "error");
    return;
  }
  try {
    await navigator.clipboard.writeText(text);
    showToast("Reply copied");
  } catch {
    showToast("Copy failed", "error");
  }
});

generateBtn.addEventListener("click", handleGenerate);
