/* FITAI — Canvas pose skeleton overlay renderer */

window.FITAIPoseRenderer = (function () {
  const DEFAULT_CONNECTIONS = [
    [11, 12],
    [11, 13], [13, 15],
    [12, 14], [14, 16],
    [11, 23], [12, 24], [23, 24],
    [23, 25], [25, 27],
    [24, 26], [26, 28],
  ];

  // Key body joints get larger highlights
  const KEY_JOINTS = new Set([11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]);

  class PoseRenderer {
    constructor(canvasEl, videoEl) {
      this.canvas = canvasEl;
      this.video = videoEl;
      this.ctx = canvasEl.getContext("2d");
    }

    syncSize() {
      const rect = this.canvas.getBoundingClientRect();
      const targetW = Math.max(1, Math.round(rect.width));
      const targetH = Math.max(1, Math.round(rect.height));
      if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
        this.canvas.width = targetW;
        this.canvas.height = targetH;
      }
      return { width: targetW, height: targetH };
    }

    clear() {
      const { width, height } = this.syncSize();
      this.ctx.clearRect(0, 0, width, height);
    }

    draw(landmarks, connections, feedbackLevel = "info", minVisibility = 0.5) {
      const { width, height } = this.syncSize();
      const ctx = this.ctx;
      ctx.clearRect(0, 0, width, height);

      if (!landmarks || !landmarks.length) {
        return;
      }

      const edges = Array.isArray(connections) && connections.length ? connections : DEFAULT_CONNECTIONS;

      // Account for CSS object-fit: cover mapping between video frame and canvas box
      let drawW = width;
      let drawH = height;
      let offsetX = 0;
      let offsetY = 0;

      if (this.video && this.video.videoWidth && this.video.videoHeight) {
        const videoRatio = this.video.videoWidth / this.video.videoHeight;
        const boxRatio = width / height;
        if (videoRatio > boxRatio) {
          drawH = height;
          drawW = height * videoRatio;
          offsetX = (width - drawW) / 2;
        } else {
          drawW = width;
          drawH = width / videoRatio;
          offsetY = (height - drawH) / 2;
        }
      }

      const toXY = (lm) => ({
        x: offsetX + lm.x * drawW,
        y: offsetY + lm.y * drawH,
      });

      const strokeColor =
        feedbackLevel === "warning"
          ? "#fbbf24"
          : feedbackLevel === "error"
          ? "#f87171"
          : "#b6ff2e";

      // Draw skeleton bones
      ctx.lineWidth = 3.5;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.strokeStyle = strokeColor;
      ctx.shadowColor = strokeColor;
      ctx.shadowBlur = 8;

      for (const pair of edges) {
        const [i, j] = pair;
        const a = landmarks[i];
        const b = landmarks[j];
        if (!a || !b) continue;
        if ((a.visibility ?? 0) < minVisibility || (b.visibility ?? 0) < minVisibility) continue;

        const pa = toXY(a);
        const pb = toXY(b);
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        ctx.stroke();
      }

      ctx.shadowBlur = 0;

      // Draw landmark dots
      for (let i = 0; i < landmarks.length; i++) {
        const lm = landmarks[i];
        if (!lm || (lm.visibility ?? 0) < minVisibility) continue;
        const p = toXY(lm);
        const isMajor = KEY_JOINTS.has(i);
        ctx.beginPath();
        ctx.arc(p.x, p.y, isMajor ? 5.5 : 3, 0, Math.PI * 2);
        ctx.fillStyle = isMajor ? strokeColor : "#f4f6f8";
        ctx.fill();
        if (isMajor) {
          ctx.lineWidth = 2;
          ctx.strokeStyle = "#090a0c";
          ctx.stroke();
        }
      }
    }
  }

  return { PoseRenderer };
})();
