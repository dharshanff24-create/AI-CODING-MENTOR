/* Global client helpers for AI Coding Mentor Guide */

const MentorUI = {
  toggleSidebar() {
    const sb = document.getElementById("app-sidebar");
    if (sb) sb.classList.toggle("open");
  },

  escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
  },

  formatMarkdownLite(text) {
    let html = MentorUI.escapeHtml(text);
    html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/\*(.+?)\*/g, "<em>$1</em>");
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    html = html.replace(/\n/g, "<br>");
    return html;
  },

  showToast(message, type = "info") {
    const container = document.getElementById("toast-container");
    if (!container) return;
    const toast = document.createElement("div");
    toast.className = "toast";
    const colorMap = {
      success: "#10b981",
      error: "#f43f5e",
      warning: "#f59e0b",
      info: "#8b5cf6",
    };
    toast.style.borderLeft = `4px solid ${colorMap[type] || colorMap.info}`;
    toast.innerHTML = MentorUI.formatMarkdownLite(message);
    container.appendChild(toast);
    setTimeout(() => toast.remove(), 4200);
  },

  notifyBadges(badges) {
    if (!Array.isArray(badges) || badges.length === 0) return;
    badges.forEach((b) => {
      MentorUI.showToast(`Badge Unlocked: **${b.title}**!`, "success");
    });
  },

  updateTopbarScore(newScore) {
    if (typeof newScore === "number") {
      const el = document.getElementById("topbar-score-val");
      if (el) el.textContent = `${newScore} XP`;
    }
  },

  async postJson(url, payload) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    });
    const data = await resp.json();
    if (!resp.ok && !data.error) {
      data.error = `Request failed (${resp.status})`;
    }
    return { ok: resp.ok, status: resp.status, data };
  },
};

document.addEventListener("click", (e) => {
  const sidebar = document.getElementById("app-sidebar");
  const btn = document.getElementById("mobile-menu-btn");
  if (
    sidebar &&
    sidebar.classList.contains("open") &&
    !sidebar.contains(e.target) &&
    btn &&
    !btn.contains(e.target)
  ) {
    sidebar.classList.remove("open");
  }
});
