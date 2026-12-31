/* FITAI — Live AI Workout Controller */

document.addEventListener("DOMContentLoaded", () => {
  const cfg = window.FITAI_LIVE_CONFIG || {};
  const video = document.getElementById("webcamVideo");
  const canvas = document.getElementById("skeletonCanvas");
  if (!video || !canvas) return;

  const camera = new window.FITAICamera.CameraManager(video);
  const renderer = new window.FITAIPoseRenderer.PoseRenderer(canvas, video);

  // UI elements
  const el = {
    placeholder: document.getElementById("cameraPlaceholder"),
    btnEnableCamera: document.getElementById("btnEnableCamera"),
    btnStart: document.getElementById("btnStart"),
    btnPause: document.getElementById("btnPause"),
    btnResume: document.getElementById("btnResume"),
    btnReset: document.getElementById("btnReset"),
    btnFinish: document.getElementById("btnFinish"),
    btnSkipRest: document.getElementById("btnSkipRest"),
    exerciseSelect: document.getElementById("exerciseSelect"),
    targetReps: document.getElementById("targetRepsInput"),
    targetSets: document.getElementById("targetSetsInput"),
    restSeconds: document.getElementById("restSecondsInput"),
    title: document.getElementById("selectedExerciseTitle"),
    tip: document.getElementById("selectedExerciseTip"),
    cameraDot: document.getElementById("cameraStatusDot"),
    cameraText: document.getElementById("cameraStatusText"),
    aiDot: document.getElementById("aiStatusDot"),
    aiText: document.getElementById("aiStatusText"),
    poseDot: document.getElementById("poseStatusDot"),
    poseText: document.getElementById("poseStatusText"),
    hudRecDot: document.getElementById("hudRecDot"),
    hudPhase: document.getElementById("hudPhaseText"),
    hudTimer: document.getElementById("hudTimer"),
    repCount: document.getElementById("liveRepCount"),
    repTarget: document.getElementById("liveRepTarget"),
    repRingFg: document.getElementById("repRingFg"),
    currentSet: document.getElementById("liveCurrentSet"),
    totalReps: document.getElementById("liveTotalReps"),
    duration: document.getElementById("liveDuration"),
    statusText: document.getElementById("liveStatusText"),
    cyclePct: document.getElementById("cycleProgressPct"),
    cycleBar: document.getElementById("cycleProgressBar"),
    setLabel: document.getElementById("setProgressLabel"),
    setBar: document.getElementById("setProgressBar"),
    anglesContainer: document.getElementById("anglesContainer"),
    sideUsedBadge: document.getElementById("sideUsedBadge"),
    feedbackBox: document.getElementById("feedbackBox"),
    feedbackList: document.getElementById("feedbackList"),
    restOverlay: document.getElementById("restOverlay"),
    restCountdown: document.getElementById("restCountdown"),
    restNextLabel: document.getElementById("restNextLabel"),
    errorBanner: document.getElementById("liveErrorBanner"),
    errorText: document.getElementById("liveErrorText"),
    saveModal: document.getElementById("saveModal"),
    modalExerciseName: document.getElementById("modalExerciseName"),
    modalTotalReps: document.getElementById("modalTotalReps"),
    modalTotalSets: document.getElementById("modalTotalSets"),
    modalDuration: document.getElementById("modalDuration"),
    sessionNotes: document.getElementById("sessionNotes"),
    btnCancelSave: document.getElementById("btnCancelSave"),
    btnConfirmSave: document.getElementById("btnConfirmSave"),
  };

  const RING_CIRCUMFERENCE = 2 * Math.PI * 50;
  let aiReady = Boolean(cfg.detectorStatus && cfg.detectorStatus.ready);
  let analysisLoopRunning = false;
  let inFlight = false;
  let currentWorkoutState = {
    exercise_key: cfg.exerciseKey || "squats",
    exercise_name: cfg.exerciseName || "Squats",
    workout_status: "idle",
    reps: 0,
    total_reps: 0,
    current_set: 1,
    completed_sets: 0,
    target_reps: Number(cfg.defaultReps) || 10,
    target_sets: Number(cfg.defaultSets) || 3,
    rest_seconds: Number(cfg.defaultRest) || 30,
    rest_remaining: 0,
    duration_seconds: 0,
    workout_complete: false,
  };
  let timerInterval = null;
  let localElapsedBase = 0;
  let localElapsedStartMs = null;

  function showError(msg) {
    el.errorText.textContent = msg;
    el.errorBanner.style.display = "flex";
  }

  function clearError() {
    el.errorBanner.style.display = "none";
    el.errorText.textContent = "";
  }

  function setCameraStatus(state, text) {
    el.cameraDot.className = "status-dot";
    if (state === "online") el.cameraDot.classList.add("online");
    else if (state === "error") el.cameraDot.classList.add("error");
    else if (state === "warn") el.cameraDot.classList.add("warn");
    el.cameraText.textContent = text;
  }

  function setAiStatus(ready, label) {
    aiReady = ready;
    el.aiDot.className = "status-dot";
    el.aiDot.classList.add(ready ? "online" : "error");
    el.aiText.textContent = label;
  }

  function setPoseStatus(detected, text) {
    el.poseDot.className = "status-dot";
    if (detected === true) el.poseDot.classList.add("online");
    else if (detected === false) el.poseDot.classList.add("warn");
    el.poseText.textContent = text;
  }

  function setFeedback(messages, level = "info") {
    el.feedbackBox.className = `feedback-box ${level}`;
    el.feedbackList.innerHTML = "";
    const list = Array.isArray(messages) && messages.length ? messages : ["Ready."];
    for (const msg of list) {
      const li = document.createElement("li");
      li.textContent = msg;
      el.feedbackList.appendChild(li);
    }
  }

  function renderAngles(anglesObj, sideUsed) {
    el.sideUsedBadge.textContent = sideUsed ? `Side: ${sideUsed}` : "Side: —";
    const entries = Object.entries(anglesObj || {}).filter(
      ([k, v]) => v !== null && v !== undefined && !k.endsWith("_reps")
    );
    if (!entries.length) {
      el.anglesContainer.innerHTML = `
        <div class="angle-chip"><span>Primary</span><strong>—°</strong></div>
        <div class="angle-chip"><span>Secondary</span><strong>—°</strong></div>
      `;
      return;
    }
    el.anglesContainer.innerHTML = entries
      .map(([key, val]) => {
        const label = key.replace(/_/g, " ");
        const unit = key === "wrist_elevation" ? "%" : key === "separation_ratio" ? "x" : "°";
        return `<div class="angle-chip"><span>${label}</span><strong>${val}${unit}</strong></div>`;
      })
      .join("");

    // Display left/right rep split when tracking lunges
    if (anglesObj.left_reps !== undefined && anglesObj.right_reps !== undefined) {
      el.anglesContainer.innerHTML += `
        <div class="angle-chip"><span>L / R Reps</span><strong>${anglesObj.left_reps} / ${anglesObj.right_reps}</strong></div>
      `;
    }
  }

  function updateUIState(state) {
    currentWorkoutState = Object.assign({}, currentWorkoutState, state);
    const s = currentWorkoutState;

    const targetReps = Math.max(1, Number(s.target_reps) || 1);
    const targetSets = Math.max(1, Number(s.target_sets) || 1);

    el.repCount.textContent = String(s.reps);
    el.repTarget.textContent = `/ ${targetReps} reps`;
    const repRatio = Math.min(1, Math.max(0, s.reps / targetReps));
    el.repRingFg.style.strokeDashoffset = String(RING_CIRCUMFERENCE * (1 - repRatio));

    el.currentSet.textContent = `${s.current_set} / ${targetSets}`;
    el.totalReps.textContent = String(s.total_reps);
    el.statusText.textContent = String(s.workout_status || "idle").toUpperCase();

    const setRatio = Math.min(100, Math.round((s.completed_sets / targetSets) * 100));
    el.setLabel.textContent = `${s.completed_sets} / ${targetSets} sets`;
    el.setBar.style.width = `${setRatio}%`;

    // Sync local timer baseline from authoritative backend duration
    localElapsedBase = Number(s.duration_seconds) || 0;
    if (s.workout_status === "active" || s.workout_status === "resting") {
      localElapsedStartMs = Date.now();
    } else {
      localElapsedStartMs = null;
    }
    const formatted = window.FITAI.formatMMSS(localElapsedBase);
    el.duration.textContent = formatted;
    el.hudTimer.textContent = formatted;

    // Button states
    const st = s.workout_status;
    el.hudRecDot.className = "status-dot";
    if (st === "active" || st === "resting") el.hudRecDot.classList.add("online");
    else if (st === "paused") el.hudRecDot.classList.add("warn");

    const configLocked = st === "active" || st === "resting" || st === "paused";
    el.exerciseSelect.disabled = configLocked;
    el.targetReps.disabled = configLocked;
    el.targetSets.disabled = configLocked;
    el.restSeconds.disabled = configLocked;

    if (st === "idle" || st === "completed") {
      el.btnStart.disabled = false;
      el.btnStart.textContent = st === "completed" ? "Start New" : "Start";
      el.btnPause.disabled = true;
      el.btnPause.style.display = "inline-flex";
      el.btnResume.disabled = true;
      el.btnResume.style.display = "none";
    } else if (st === "active" || st === "resting") {
      el.btnStart.disabled = true;
      el.btnPause.disabled = false;
      el.btnPause.style.display = "inline-flex";
      el.btnResume.disabled = true;
      el.btnResume.style.display = "none";
    } else if (st === "paused") {
      el.btnStart.disabled = true;
      el.btnPause.disabled = true;
      el.btnPause.style.display = "none";
      el.btnResume.disabled = false;
      el.btnResume.style.display = "inline-flex";
    }

    // Rest overlay
    if (st === "resting" && s.rest_remaining > 0) {
      el.restOverlay.classList.add("active");
      el.restCountdown.textContent = String(s.rest_remaining);
      el.restNextLabel.textContent = `Get ready for Set ${s.current_set} of ${targetSets}`;
    } else {
      el.restOverlay.classList.remove("active");
    }
  }

  function startUiClock() {
    if (timerInterval) clearInterval(timerInterval);
    timerInterval = window.setInterval(() => {
      if (localElapsedStartMs !== null) {
        const secs = localElapsedBase + (Date.now() - localElapsedStartMs) / 1000;
        const txt = window.FITAI.formatMMSS(secs);
        el.duration.textContent = txt;
        el.hudTimer.textContent = txt;
      }
    }, 500);
  }

  async function checkAiStatus() {
    try {
      const res = await fetch("/api/ai/status");
      const data = await res.json();
      if (!res.ok || !data.ok) {
        setAiStatus(false, "AI Status Error");
        return;
      }
      const det = data.detector || {};
      if (det.ready) {
        setAiStatus(true, "AI Pose Ready");
      } else {
        setAiStatus(false, "AI Model Unavailable");
        if (det.error) showError(det.error);
      }
    } catch (err) {
      setAiStatus(false, "Server Offline");
      showError("Could not reach the FITAI backend to verify AI pose status.");
    }
  }

  async function initBackendSession() {
    const payload = {
      exercise_key: el.exerciseSelect.value,
      target_reps: Number(el.targetReps.value) || 10,
      target_sets: Number(el.targetSets.value) || 3,
      rest_seconds: Number(el.restSeconds.value) || 30,
    };
    try {
      const res = await fetch("/api/workout/session/init", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        showError(data.error || "Failed to initialize workout session.");
        return null;
      }
      updateUIState(data.state);
      return data.state;
    } catch (err) {
      showError("Network error initializing workout session.");
      return null;
    }
  }

  async function sendControl(action) {
    const payload = {
      action,
      exercise_key: el.exerciseSelect.value,
      target_reps: Number(el.targetReps.value) || 10,
      target_sets: Number(el.targetSets.value) || 3,
      rest_seconds: Number(el.restSeconds.value) || 30,
    };
    try {
      const res = await fetch("/api/workout/session/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        showError(data.error || `Failed to execute action: ${action}`);
        return null;
      }
      updateUIState(data.state);
      return data.state;
    } catch (err) {
      showError("Network error communicating with workout controller.");
      return null;
    }
  }

  async function ensureCameraEnabled() {
    if (camera.active) return true;
    try {
      setCameraStatus("warn", "Requesting Camera...");
      await camera.start();
      el.placeholder.classList.add("hidden");
      setCameraStatus("online", "Camera Connected");
      clearError();
      startAnalysisLoop();
      return true;
    } catch (err) {
      setCameraStatus("error", "Camera Unavailable");
      setPoseStatus(false, "Camera Required");
      showError(err.message);
      setFeedback([err.message], "error");
      return false;
    }
  }

  async function analyzeOneFrame() {
    if (!camera.active || inFlight) return;
    if (!aiReady) {
      setPoseStatus(false, "AI Model Not Loaded");
      return;
    }

    const frameUrl = camera.captureFrameDataUrl(640, 0.72);
    if (!frameUrl) return;

    inFlight = true;
    try {
      const res = await fetch("/api/workout/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image: frameUrl,
          exercise_key: el.exerciseSelect.value,
          target_reps: Number(el.targetReps.value) || 10,
          target_sets: Number(el.targetSets.value) || 3,
          rest_seconds: Number(el.restSeconds.value) || 30,
        }),
      });
      const data = await res.json();

      if (!res.ok || !data.ok) {
        if (res.status === 503) {
          setAiStatus(false, "AI Model Error");
        }
        renderer.clear();
        setPoseStatus(false, "Detection Error");
        showError(data.error || "Pose analysis failed on server.");
        return;
      }

      if (data.state) {
        const wasComplete = currentWorkoutState.workout_complete;
        updateUIState(data.state);
        if (!wasComplete && data.state.workout_complete) {
          window.FITAI.toast("All sets completed! Review and save your workout.", "success", 5000);
          openSaveModal();
        }
      }

      const tracking = data.tracking || {};
      const phaseLabel = String(tracking.phase || "ready").toUpperCase();
      el.hudPhase.textContent = `PHASE: ${phaseLabel}`;

      const pct = Math.round(Math.max(0, Math.min(1, Number(tracking.progress) || 0)) * 100);
      el.cyclePct.textContent = `${pct}%`;
      el.cycleBar.style.width = `${pct}%`;

      if (data.pose_detected && Array.isArray(data.landmarks) && data.landmarks.length) {
        setPoseStatus(true, "Pose Detected");
        renderer.draw(data.landmarks, data.connections, tracking.feedback_level || "info");
        renderAngles(tracking.angles, tracking.side_used);
      } else {
        setPoseStatus(false, "No Pose Detected");
        renderer.clear();
        renderAngles({}, null);
      }

      if (tracking.feedback && tracking.feedback.length) {
        setFeedback(tracking.feedback, tracking.feedback_level || "info");
      }
      if (tracking.rep_completed) {
        window.FITAI.toast(`Rep ${data.state.reps} counted!`, "success", 1800);
      }
    } catch (err) {
      setPoseStatus(false, "Connection Lost");
      showError("Lost connection to FITAI pose analysis endpoint.");
    } finally {
      inFlight = false;
    }
  }

  function startAnalysisLoop() {
    if (analysisLoopRunning) return;
    analysisLoopRunning = true;

    const tick = async () => {
      if (!camera.active) {
        analysisLoopRunning = false;
        return;
      }
      await analyzeOneFrame();
      window.setTimeout(tick, 95); // ~10 FPS adaptive non-overlapping loop
    };
    tick();
  }

  function openSaveModal() {
    el.modalExerciseName.textContent = currentWorkoutState.exercise_name;
    el.modalTotalReps.textContent = String(currentWorkoutState.total_reps);
    const setsDisplay =
      currentWorkoutState.completed_sets > 0
        ? `${currentWorkoutState.completed_sets} / ${currentWorkoutState.target_sets}`
        : currentWorkoutState.total_reps > 0
        ? `1 (partial)`
        : `0`;
    el.modalTotalSets.textContent = setsDisplay;
    el.modalDuration.textContent = window.FITAI.formatMMSS(currentWorkoutState.duration_seconds);
    el.saveModal.classList.add("open");
  }

  function closeSaveModal() {
    el.saveModal.classList.remove("open");
  }

  // Event listeners
  el.btnEnableCamera.addEventListener("click", ensureCameraEnabled);

  el.btnStart.addEventListener("click", async () => {
    const camOk = await ensureCameraEnabled();
    if (!camOk) {
      window.FITAI.toast("Enable your webcam to start AI rep counting.", "warning");
      return;
    }
    if (!aiReady) {
      window.FITAI.toast("AI pose detector is not ready yet. Check the warning banner above.", "error");
      return;
    }
    clearError();
    await sendControl("start");
    setFeedback(["Workout started! Get into your starting position in view of the camera."], "good");
    window.FITAI.toast("Workout started!", "success", 2000);
  });

  el.btnPause.addEventListener("click", async () => {
    await sendControl("pause");
    setFeedback(["Workout paused. Timer and rep counting are paused."], "info");
  });

  el.btnResume.addEventListener("click", async () => {
    await sendControl("resume");
    setFeedback(["Workout resumed. Continue your set!"], "good");
  });

  el.btnReset.addEventListener("click", async () => {
    await sendControl("reset");
    el.cyclePct.textContent = "0%";
    el.cycleBar.style.width = "0%";
    el.hudPhase.textContent = "PHASE: READY";
    setFeedback(["Counters and timer reset. Press Start when ready."], "info");
    window.FITAI.toast("Workout reset.", "info", 2000);
  });

  el.btnSkipRest.addEventListener("click", async () => {
    await sendControl("skip_rest");
    setFeedback([`Starting Set ${currentWorkoutState.current_set}.`], "good");
  });

  el.btnFinish.addEventListener("click", async () => {
    if (
      currentWorkoutState.workout_status === "active" ||
      currentWorkoutState.workout_status === "resting"
    ) {
      await sendControl("pause");
    }
    openSaveModal();
  });

  el.btnCancelSave.addEventListener("click", closeSaveModal);

  el.btnConfirmSave.addEventListener("click", async () => {
    el.btnConfirmSave.disabled = true;
    try {
      const res = await fetch("/api/workout/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          notes: el.sessionNotes.value.trim(),
        }),
      });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        window.FITAI.toast(data.error || "Could not save workout.", "error");
        closeSaveModal();
        return;
      }
      window.FITAI.toast(data.message || "Workout saved!", "success");
      camera.stop();
      window.location.href = "/dashboard";
    } catch (err) {
      window.FITAI.toast("Network error saving workout.", "error");
    } finally {
      el.btnConfirmSave.disabled = false;
    }
  });

  el.exerciseSelect.addEventListener("change", async () => {
    const selectedOpt = el.exerciseSelect.options[el.exerciseSelect.selectedIndex];
    const exName = selectedOpt.textContent.split("—")[0].trim();
    el.title.textContent = exName;
    el.tip.textContent = selectedOpt.getAttribute("data-tip") || "";
    renderer.clear();
    await initBackendSession();
    setFeedback([`Switched to ${exName}. Configure your targets and press Start.`], "info");
  });

  [el.targetReps, el.targetSets, el.restSeconds].forEach((input) => {
    input.addEventListener("change", () => {
      if (currentWorkoutState.workout_status === "idle") {
        initBackendSession();
      }
    });
  });

  window.addEventListener("beforeunload", () => {
    camera.stop();
    if (timerInterval) clearInterval(timerInterval);
  });

  // Boot sequence
  startUiClock();
  checkAiStatus();
  initBackendSession();
});
