/* FITAI — Shared frontend helpers */

window.FITAI = (function () {
  function toast(message, type = "info", duration = 3800) {
    const container = document.getElementById("toast-container");
    if (!container) return;
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    container.appendChild(el);
    window.setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 220ms ease";
      window.setTimeout(() => el.remove(), 240);
    }, duration);
  }

  function formatMMSS(totalSeconds) {
    const sec = Math.max(0, Math.floor(Number(totalSeconds) || 0));
    const hrs = Math.floor(sec / 3600);
    const mins = Math.floor((sec % 3600) / 60);
    const rem = sec % 60;
    const pad = (n) => String(n).padStart(2, "0");
    if (hrs > 0) return `${hrs}:${pad(mins)}:${pad(rem)}`;
    return `${pad(mins)}:${pad(rem)}`;
  }

  document.addEventListener("DOMContentLoaded", () => {
    // Dismissible flash alerts
    document.querySelectorAll(".alert-close").forEach((btn) => {
      btn.addEventListener("click", () => {
        const alertBox = btn.closest(".alert");
        if (alertBox) alertBox.remove();
      });
    });

    // Responsive sidebar drawer toggle
    const menuToggle = document.getElementById("menuToggle");
    const sidebar = document.getElementById("appSidebar");
    const backdrop = document.getElementById("sidebarBackdrop");

    if (menuToggle && sidebar && backdrop) {
      const closeSidebar = () => {
        sidebar.classList.remove("open");
        backdrop.classList.remove("open");
      };
      menuToggle.addEventListener("click", () => {
        sidebar.classList.toggle("open");
        backdrop.classList.toggle("open");
      });
      backdrop.addEventListener("click", closeSidebar);
    }
  });

  return { toast, formatMMSS };
})();
