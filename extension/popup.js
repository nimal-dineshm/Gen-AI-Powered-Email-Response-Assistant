// ===============================
// Configuration
// ===============================

const BACKENDS = {
    deployed: "https://gen-ai-powered-email-suggested-response.onrender.com",
    local: "http://127.0.0.1:8000",
};

// ===============================
// DOM Elements
// ===============================

const backendInput = document.getElementById("backend");
const apiKeyInput = document.getElementById("apiKey");
const saveBtn = document.getElementById("saveKey");

const generateBtn = document.getElementById("generateBtn");
const copyBtn = document.getElementById("copyBtn");

const emailInput = document.getElementById("email");
const toneInput = document.getElementById("tone");
const instructionInput = document.getElementById("instruction");
const replyBox = document.getElementById("reply");
const evalPanel = document.getElementById("evalPanel");

const lengthInput = document.getElementById("length");

const togglePassword = document.getElementById("togglePassword");
const eyeOpen = document.getElementById("eyeOpen");
const eyeClosed = document.getElementById("eyeClosed");

const toast = document.getElementById("toast");
const toastMessage = document.getElementById("toastMessage");

function showToast(message, type = "success") {
    toastMessage.textContent = message;
    toast.className = `toast show ${type}`;
    setTimeout(() => {
        toast.className = "toast";
    }, 2500);
}

// ===============================
// Load Saved API Key + Backend
// ===============================

chrome.storage.local.get(["geminiKey", "backend"], (result) => {
    if (result.geminiKey) {
        apiKeyInput.value = result.geminiKey;
    }
    if (result.backend) {
        backendInput.value = result.backend;
    }
});

backendInput.addEventListener("change", () => {
    chrome.storage.local.set({ backend: backendInput.value });
});

// ===============================
// Save API Key
// ===============================

saveBtn.addEventListener("click", () => {
    const key = apiKeyInput.value.trim();

    if (!key) {
        showToast("Please enter a Gemini API key.", "error");
        return;
    }

    chrome.storage.local.set({ geminiKey: key }, () => {
        showToast("API Key Saved");
    });
});

// ===============================
// Loading State
// ===============================

function setLoading(isLoading) {
    if (isLoading) {
        generateBtn.disabled = true;
        generateBtn.innerHTML = "<span>Generating&hellip;</span>";
        replyBox.value = "";
        evalPanel.style.display = "none";
    } else {
        generateBtn.disabled = false;
        generateBtn.innerHTML = "<span>Generate Reply</span>";
    }
}

// ===============================
// Evaluation rendering (compact)
// ===============================

function tierFor(score) {
    if (score >= 90) return { cls: "tier-5", label: "Excellent" };
    if (score >= 80) return { cls: "tier-4", label: "Very Good" };
    if (score >= 70) return { cls: "tier-3", label: "Good" };
    if (score >= 60) return { cls: "tier-2", label: "Fair" };
    return { cls: "tier-1", label: "Needs Improvement" };
}

function renderEvaluation(evaluation, retrievedExamples) {
    if (!evaluation) {
        evalPanel.innerHTML = `<p class="grounded-line">Couldn't score this reply right now, but it generated fine.</p>`;
        evalPanel.style.display = "block";
        return;
    }

    const tier = tierFor(evaluation.accuracy_score);

    const subLines = Object.entries(evaluation.sub_scores)
        .slice(0, 4)
        .map(([label, value]) => {
            const display = value <= 1 ? `${Math.round(value * 100)}%` : `${value}/10`;
            return `<div class="subscore-line">${label.replace(/_/g, " ")}: <b>${display}</b></div>`;
        })
        .join("");

    const groundedLine =
        retrievedExamples && retrievedExamples.length > 0
            ? `<div class="grounded-line">Grounded on ${retrievedExamples.length} similar past ${
                  retrievedExamples.length === 1 ? "reply" : "replies"
              }.</div>`
            : "";

    evalPanel.innerHTML = `
        <div class="eval-header">
            <span class="eval-title">Score</span>
            <span class="score-pill ${tier.cls}">${evaluation.accuracy_score}/100 &middot; ${tier.label}</span>
        </div>
        ${subLines}
        <div class="reasoning-callout">${evaluation.feedback || ""}</div>
        ${groundedLine}
    `;
    evalPanel.style.display = "block";
}

// ===============================
// Generate Reply
// ===============================

generateBtn.addEventListener("click", async () => {
    const email = emailInput.value.trim();
    const tone = toneInput.value;
    const instruction = instructionInput.value.trim();
    const apiKey = apiKeyInput.value.trim();
    const baseUrl = BACKENDS[backendInput.value] || BACKENDS.deployed;

    if (!email) {
        showToast("Please paste an email", "error");
        emailInput.focus();
        return;
    }

    setLoading(true);

    try {
        const response = await fetch(`${baseUrl}/generate`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({
                email,
                tone,
                length: lengthInput.value,
                additional_instruction: instruction,
                api_key: apiKey,
            }),
        });

        const data = await response.json();

        if (!response.ok || !data.success) {
            replyBox.value = data.error || "Unknown error";
            showToast(data.error || "Request failed", "error");
            return;
        }

        replyBox.value = data.reply;
        renderEvaluation(data.evaluation, data.retrieved_examples);
    } catch (error) {
        console.error(error);
        replyBox.value =
            "Unable to generate reply.\n\nPossible reasons:\n- Backend server is not running\n- Wrong backend selected\n- Invalid Gemini API Key\n- Internet connection issue";
    } finally {
        setLoading(false);
    }
});

// ===============================
// Copy Reply
// ===============================

copyBtn.addEventListener("click", async () => {
    const reply = replyBox.value.trim();

    if (!reply) {
        showToast("Nothing to copy", "error");
        return;
    }

    try {
        await navigator.clipboard.writeText(reply);
        showToast("Reply copied");
    } catch (error) {
        showToast("Copy failed", "error");
    }
});

// ===============================
// Show / Hide password
// ===============================

togglePassword.addEventListener("click", () => {
    const hidden = apiKeyInput.type === "password";

    apiKeyInput.type = hidden ? "text" : "password";

    eyeOpen.style.display = hidden ? "none" : "block";
    eyeClosed.style.display = hidden ? "block" : "none";
});
