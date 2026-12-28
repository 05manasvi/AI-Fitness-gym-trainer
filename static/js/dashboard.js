/* FITAI — Dashboard Chart.js graphs fueled by real SQLite data */

document.addEventListener("DOMContentLoaded", () => {
  const data = window.FITAI_DASHBOARD_DATA;
  if (!data || !data.has_data) return;

  const weeklyCanvas = document.getElementById("weeklyChart");
  const distCanvas = document.getElementById("distributionChart");

  if (typeof window.Chart === "undefined") {
    const wf = document.getElementById("weeklyChartFallback");
    const df = document.getElementById("distributionChartFallback");
    if (weeklyCanvas) weeklyCanvas.style.display = "none";
    if (distCanvas) distCanvas.style.display = "none";
    if (wf) wf.style.display = "block";
    if (df) df.style.display = "block";
    return;
  }

  // Global dark theme defaults
  Chart.defaults.color = "#a1a8b5";
  Chart.defaults.font.family = "'Plus Jakarta Sans', sans-serif";
  Chart.defaults.borderColor = "rgba(255, 255, 255, 0.07)";

  if (weeklyCanvas) {
    new Chart(weeklyCanvas.getContext("2d"), {
      type: "bar",
      data: {
        labels: data.weekly.labels,
        datasets: [
          {
            label: "Completed Reps",
            data: data.weekly.reps,
            backgroundColor: "rgba(182, 255, 46, 0.85)",
            hoverBackgroundColor: "#c9ff5e",
            borderRadius: 8,
            borderSkipped: false,
            maxBarThickness: 38,
          },
          {
            type: "line",
            label: "Workouts",
            data: data.weekly.workouts,
            yAxisID: "y1",
            borderColor: "#34d399",
            backgroundColor: "rgba(52, 211, 153, 0.15)",
            borderWidth: 2.5,
            pointRadius: 4,
            pointBackgroundColor: "#34d399",
            tension: 0.35,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: {
            position: "top",
            align: "end",
            labels: { usePointStyle: true, boxWidth: 8, padding: 14 },
          },
          tooltip: {
            backgroundColor: "#161920",
            borderColor: "rgba(255,255,255,0.14)",
            borderWidth: 1,
            padding: 10,
            cornerRadius: 10,
          },
        },
        scales: {
          x: {
            grid: { display: false },
          },
          y: {
            beginAtZero: true,
            ticks: { precision: 0 },
            title: { display: true, text: "Reps", color: "#6c7382" },
          },
          y1: {
            beginAtZero: true,
            position: "right",
            grid: { drawOnChartArea: false },
            ticks: { precision: 0, stepSize: 1 },
            title: { display: true, text: "Sessions", color: "#6c7382" },
          },
        },
      },
    });
  }

  if (distCanvas) {
    const palette = ["#b6ff2e", "#34d399", "#60a5fa", "#fbbf24", "#c084fc"];
    new Chart(distCanvas.getContext("2d"), {
      type: "doughnut",
      data: {
        labels: data.distribution.map((d) => d.exercise_name),
        datasets: [
          {
            data: data.distribution.map((d) => d.reps || d.sessions),
            backgroundColor: data.distribution.map((_, idx) => palette[idx % palette.length]),
            borderColor: "#111318",
            borderWidth: 3,
            hoverOffset: 8,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "66%",
        plugins: {
          legend: {
            position: "bottom",
            labels: { usePointStyle: true, boxWidth: 10, padding: 14 },
          },
          tooltip: {
            backgroundColor: "#161920",
            borderColor: "rgba(255,255,255,0.14)",
            borderWidth: 1,
            padding: 10,
            cornerRadius: 10,
            callbacks: {
              label(ctx) {
                const row = data.distribution[ctx.dataIndex];
                return ` ${row.exercise_name}: ${row.reps} reps (${row.sessions} session${row.sessions === 1 ? "" : "s"})`;
              },
            },
          },
        },
      },
    });
  }
});
