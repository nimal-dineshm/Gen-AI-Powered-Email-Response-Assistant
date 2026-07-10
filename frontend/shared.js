// Shared helpers used by both index.html (app.js) and report.html (report.js).

const THEME_KEY = "email-copilot-theme";

function initTheme() {
  const saved = localStorage.getItem(THEME_KEY);
  if (saved) {
    document.documentElement.setAttribute("data-theme", saved);
  }

  const toggle = document.getElementById("theme-toggle");
  if (!toggle) return;

  toggle.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    const isDark =
      current === "dark" ||
      (!current && window.matchMedia("(prefers-color-scheme: dark)").matches);

    const next = isDark ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem(THEME_KEY, next);
  });
}

function showToast(message, type = "success") {
  const toast = document.getElementById("toast");
  const toastMessage = document.getElementById("toast-message");
  if (!toast || !toastMessage) return;

  toastMessage.textContent = message;
  toast.className = `toast show ${type}`;

  setTimeout(() => {
    toast.className = "toast";
  }, 2800);
}

async function pingHealth() {
  const dot = document.getElementById("status-dot");
  const label = document.getElementById("status-label");
  if (!dot || !label) return;

  try {
    const res = await fetch("/api/health");
    if (res.ok) {
      dot.className = "status-dot online";
      label.textContent = "Backend connected";
      return;
    }
    throw new Error("not ok");
  } catch {
    dot.className = "status-dot offline";
    label.textContent = "Backend offline";
  }
}

// Maps a 0-100 accuracy score to one of 5 tier classes/labels, matching
// evaluation/scoring.py's rating() thresholds exactly.
function tierFor(score) {
  if (score >= 90) return { cls: "tier-5", label: "Excellent" };
  if (score >= 80) return { cls: "tier-4", label: "Very Good" };
  if (score >= 70) return { cls: "tier-3", label: "Good" };
  if (score >= 60) return { cls: "tier-2", label: "Fair" };
  return { cls: "tier-1", label: "Needs Improvement" };
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  pingHealth();
});
