/* FITAI — Webcam stream manager with explicit permission & error handling */

window.FITAICamera = (function () {
  class CameraManager {
    constructor(videoEl) {
      this.video = videoEl;
      this.stream = null;
      this.active = false;
      this._captureCanvas = document.createElement("canvas");
      this._captureCtx = this._captureCanvas.getContext("2d");
    }

    async start() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error(
          "Your browser does not support webcam capture (getUserMedia). Open http://127.0.0.1:5000 in Chrome, Edge, or Firefox."
        );
      }

      if (this.active && this.stream) {
        return true;
      }

      try {
        const constraints = {
          audio: false,
          video: {
            facingMode: "user",
            width: { ideal: 640, max: 1280 },
            height: { ideal: 480, max: 720 },
          },
        };
        this.stream = await navigator.mediaDevices.getUserMedia(constraints);
        this.video.srcObject = this.stream;
        await this.video.play();
        this.active = true;
        return true;
      } catch (err) {
        this.active = false;
        const name = err && err.name ? err.name : "";
        if (name === "NotAllowedError" || name === "PermissionDeniedError") {
          throw new Error(
            "Webcam permission was denied. Please allow camera access in your browser address bar and try again."
          );
        }
        if (name === "NotFoundError" || name === "DevicesNotFoundError") {
          throw new Error(
            "No webcam was detected on this device. Connect a camera and click Enable Camera again."
          );
        }
        if (name === "NotReadableError" || name === "TrackStartError") {
          throw new Error(
            "Camera is currently in use by another application (e.g., Zoom, Teams, or Camera app). Close it and retry."
          );
        }
        if (name === "OverconstrainedError") {
          throw new Error(
            "Requested webcam resolution is not supported by your device camera."
          );
        }
        throw new Error(`Could not start webcam: ${err.message || "Unknown camera error."}`);
      }
    }

    stop() {
      if (this.stream) {
        this.stream.getTracks().forEach((track) => track.stop());
        this.stream = null;
      }
      if (this.video) {
        this.video.srcObject = null;
      }
      this.active = false;
    }

    captureFrameDataUrl(maxWidth = 640, quality = 0.72) {
      if (!this.active || !this.video || this.video.readyState < 2) {
        return null;
      }
      const vw = this.video.videoWidth;
      const vh = this.video.videoHeight;
      if (!vw || !vh) return null;

      const scale = Math.min(1, maxWidth / vw);
      const cw = Math.round(vw * scale);
      const ch = Math.round(vh * scale);

      if (this._captureCanvas.width !== cw || this._captureCanvas.height !== ch) {
        this._captureCanvas.width = cw;
        this._captureCanvas.height = ch;
      }

      this._captureCtx.drawImage(this.video, 0, 0, cw, ch);
      return this._captureCanvas.toDataURL("image/jpeg", quality);
    }
  }

  return { CameraManager };
})();
