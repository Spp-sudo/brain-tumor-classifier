"use strict";

(() => {
  const MAX_UPLOAD_MB = Number(document.body.dataset.maxUploadMb || 10);
  const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;
  const ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png", "bmp", "webp"];
  const MODEL_LABELS = { cnn: "Custom CNN", siglip: "SigLIP", both: "Both models" };
  const LOW_CONFIDENCE = 0.7;

  const state = {
    file: null,
    previewUrl: null,
    loading: false,
  };

  const els = {
    dropZone: document.getElementById("drop-zone"),
    fileInput: document.getElementById("file-input"),
    dropPrompt: document.getElementById("drop-prompt"),
    previewWrap: document.getElementById("preview-wrap"),
    previewImage: document.getElementById("preview-image"),
    previewName: document.getElementById("preview-name"),
    previewDetails: document.getElementById("preview-details"),
    analyzeBtn: document.getElementById("analyze-btn"),
    analyzeLabel: document.querySelector("#analyze-btn .btn-label"),
    clearBtn: document.getElementById("clear-btn"),
    healthPill: document.getElementById("health-pill"),
    healthText: document.getElementById("health-text"),
    modelMeta: document.getElementById("model-meta"),
    loadingState: document.getElementById("loading-state"),
    loadingDetail: document.getElementById("loading-detail"),
    errorBox: document.getElementById("error-box"),
    resultsSection: document.getElementById("results-section"),
    resultsSubtitle: document.getElementById("results-subtitle"),
    resultsGrid: document.getElementById("results-grid"),
    agreementBanner: document.getElementById("agreement-banner"),
    lowConfidenceBadge: document.getElementById("low-confidence-badge"),
  };

  function createElement(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes)) return "";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function showError(message) {
    els.errorBox.textContent = message;
    els.errorBox.hidden = false;
  }

  function clearError() {
    els.errorBox.textContent = "";
    els.errorBox.hidden = true;
  }

  function setLoading(loading, model) {
    state.loading = loading;
    els.loadingState.hidden = !loading;
    els.analyzeBtn.classList.toggle("is-loading", loading);
    els.analyzeBtn.disabled = loading || !state.file;
    els.clearBtn.disabled = loading || !state.file;
    els.analyzeLabel.textContent = loading ? "Analyzing…" : "Analyze image";
    if (loading) {
      els.loadingDetail.textContent = `Running ${MODEL_LABELS[model] || "model"} inference. This can take a moment on CPU.`;
    }
  }

  function resetPreview() {
    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = null;
    }
    els.previewImage.removeAttribute("src");
    els.previewWrap.hidden = true;
    els.dropPrompt.hidden = false;
    els.dropZone.classList.remove("has-image");
  }

  function resetResults() {
    els.resultsSection.hidden = true;
    els.resultsGrid.replaceChildren();
    els.resultsGrid.classList.remove("single");
    els.agreementBanner.hidden = true;
    els.agreementBanner.replaceChildren();
    els.agreementBanner.classList.remove("disagree");
    els.lowConfidenceBadge.hidden = true;
    els.resultsSubtitle.textContent = "";
  }

  function clearAll() {
    state.file = null;
    els.fileInput.value = "";
    resetPreview();
    resetResults();
    clearError();
    setLoading(false, "both");
    els.analyzeBtn.disabled = true;
    els.clearBtn.disabled = true;
  }

  function selectFile(file) {
    if (!file) return;
    clearError();
    resetResults();

    const name = file.name || "";
    const extension = name.includes(".") ? name.split(".").pop().toLowerCase() : "";
    if (!ALLOWED_EXTENSIONS.includes(extension)) {
      showError(`Unsupported file type. Please choose a JPG, JPEG, PNG, BMP, or WebP image.`);
      els.fileInput.value = "";
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      showError(`That image is ${formatBytes(file.size)}. The maximum upload size is ${MAX_UPLOAD_MB} MB.`);
      els.fileInput.value = "";
      return;
    }
    if (file.size === 0) {
      showError("That file is empty. Please choose a different image.");
      els.fileInput.value = "";
      return;
    }
    if (file.type && !file.type.startsWith("image/") && file.type !== "application/octet-stream") {
      showError("That file does not look like an image. Please choose an image file.");
      els.fileInput.value = "";
      return;
    }

    state.file = file;
    els.fileInput.value = "";
    resetPreview();

    state.previewUrl = URL.createObjectURL(file);
    els.previewImage.onload = () => {
      const width = els.previewImage.naturalWidth;
      const height = els.previewImage.naturalHeight;
      els.previewDetails.textContent = `${width} × ${height} px · ${formatBytes(file.size)}`;
    };
    els.previewImage.onerror = () => {
      showError("This file could not be displayed as an image. It may be corrupt.");
      clearAll();
    };
    els.previewImage.src = state.previewUrl;
    els.previewName.textContent = name;
    els.previewDetails.textContent = formatBytes(file.size);
    els.previewWrap.hidden = false;
    els.dropPrompt.hidden = true;
    els.dropZone.classList.add("has-image");
    els.analyzeBtn.disabled = false;
    els.clearBtn.disabled = false;
  }

  function formatApiError(payload, status) {
    if (payload && typeof payload.detail === "string") return payload.detail;
    if (payload && Array.isArray(payload.detail)) {
      const messages = payload.detail
        .map((item) => {
          if (typeof item === "string") return item;
          if (item && item.msg) {
            const location = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : "";
            return location ? `${location}: ${item.msg}` : item.msg;
          }
          return null;
        })
        .filter(Boolean);
      if (messages.length) return messages.join("\n");
    }
    if (status === 413) return `The image is too large. Maximum size is ${MAX_UPLOAD_MB} MB.`;
    if (status === 503) return "That model is not available right now. Check the server logs.";
    if (status === 422) return "Please choose a valid model and image.";
    return `The request failed (HTTP ${status}). Please try again.`;
  }

  async function analyze() {
    if (!state.file || state.loading) return;
    const selected = document.querySelector('input[name="model"]:checked');
    const model = selected ? selected.value : "both";

    clearError();
    setLoading(true, model);

    const formData = new FormData();
    formData.append("file", state.file, state.file.name);
    formData.append("model", model);

    try {
      const response = await fetch("/api/predict", { method: "POST", body: formData });
      let payload = null;
      try {
        payload = await response.json();
      } catch {
        payload = null;
      }
      if (!response.ok) {
        throw new Error(formatApiError(payload, response.status));
      }
      renderResults(payload, model);
    } catch (error) {
      showError(error instanceof Error ? error.message : "Something went wrong. Please try again.");
      resetResults();
    } finally {
      setLoading(false, model);
    }
  }

  function resultCard(modelName, displayName, result) {
    const card = createElement("article", "result-card");
    const header = createElement("div", "result-card-header");
    const titleWrap = createElement("div");
    titleWrap.append(
      createElement("h3", "", displayName),
      createElement("span", "model-badge", modelName === "cnn" ? "CNN" : "SigLIP")
    );
    const timing = createElement(
      "span",
      "inference-time",
      `${Number(result.inference_ms).toFixed(1)} ms`
    );
    header.append(titleWrap, timing);

    const body = createElement("div", "result-body");
    const main = createElement("div", "prediction-main");
    const predictionWrap = createElement("div");
    predictionWrap.append(
      createElement("p", "prediction-caption", "Top prediction"),
      createElement("h3", "prediction-label", result.label)
    );
    const confidence = createElement(
      "div",
      "prediction-confidence",
      `${(Number(result.confidence) * 100).toFixed(1)}%`
    );
    main.append(predictionWrap, confidence);

    body.append(main);

    if (Number(result.confidence) < LOW_CONFIDENCE) {
      body.append(
        createElement(
          "p",
          "low-conf-warning",
          `Low confidence (below ${Math.round(LOW_CONFIDENCE * 100)}%). Interpret this result with caution.`
        )
      );
    }

    const scoreList = createElement("div", "score-list");
    const scores = Object.entries(result.scores || {}).sort((a, b) => b[1] - a[1]);
    for (const [label, probability] of scores) {
      const isTop = label === result.label;
      const row = createElement("div", `score-row${isTop ? " top" : ""}`);
      const labelNode = createElement("span", "score-label", label);
      if (isTop) {
        const dot = createElement("span", "top-dot");
        dot.setAttribute("aria-hidden", "true");
        labelNode.prepend(dot);
      }

      const track = createElement("div", "score-bar-track");
      track.setAttribute("role", "progressbar");
      track.setAttribute("aria-label", `${label} probability`);
      track.setAttribute("aria-valuemin", "0");
      track.setAttribute("aria-valuemax", "100");
      track.setAttribute("aria-valuenow", (Number(probability) * 100).toFixed(1));
      const fill = createElement("span", "score-bar-fill");
      track.append(fill);

      const value = createElement(
        "span",
        "score-value",
        `${(Number(probability) * 100).toFixed(1)}%`
      );
      row.append(labelNode, track, value);
      scoreList.append(row);

      requestAnimationFrame(() => {
        fill.style.width = `${Math.max(0, Math.min(100, Number(probability) * 100))}%`;
      });
    }

    body.append(scoreList);
    card.append(header, body);
    return card;
  }

  function renderResults(payload, model) {
    const entries = [];
    if (payload.cnn) entries.push(["cnn", "Custom CNN", payload.cnn]);
    if (payload.siglip) entries.push(["siglip", "SigLIP", payload.siglip]);

    if (!entries.length) {
      showError("The server returned no predictions. Please try again.");
      return;
    }

    els.resultsGrid.replaceChildren();
    els.resultsGrid.classList.toggle("single", entries.length === 1);
    for (const [name, displayName, result] of entries) {
      els.resultsGrid.append(resultCard(name, displayName, result));
    }

    const anyLow = entries.some(([, , result]) => Number(result.confidence) < LOW_CONFIDENCE);
    els.lowConfidenceBadge.hidden = !anyLow;

    const fileName = state.file ? state.file.name : "the uploaded image";
    els.resultsSubtitle.textContent = `Analysis of ${fileName} using ${MODEL_LABELS[model] || model}.`;

    if (model === "both" && typeof payload.agreement === "boolean") {
      els.agreementBanner.replaceChildren();
      els.agreementBanner.hidden = false;
      if (payload.agreement) {
        els.agreementBanner.classList.remove("disagree");
        const first = entries[0][2];
        const content = createElement("div");
        content.append(
          createElement("strong", "", "Models agree"),
          createElement("span", "", `Both models predicted ${first.label}. Agreement does not guarantee correctness.`)
        );
        els.agreementBanner.replaceChildren(content);
      } else {
        els.agreementBanner.classList.add("disagree");
        const content = createElement("div");
        content.append(
          createElement("strong", "", "Models disagree"),
          createElement(
            "span",
            "",
            payload.note || "The two models predicted different classes. Treat this result with extra caution."
          )
        );
        els.agreementBanner.replaceChildren(content);
      }
    } else {
      els.agreementBanner.hidden = true;
      els.agreementBanner.replaceChildren();
    }

    els.resultsSection.hidden = false;
    if (!window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      els.resultsSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  async function loadHealth() {
    try {
      const response = await fetch("/api/health", { headers: { Accept: "application/json" } });
      if (!response.ok) throw new Error("health request failed");
      const payload = await response.json();
      const loadedCount = Object.values(payload.models_loaded || {}).filter(Boolean).length;
      const total = Object.keys(payload.models_loaded || {}).length;
      els.healthText.textContent = `${String(payload.device).toUpperCase()} · ${loadedCount}/${total} models ready`;
      els.healthPill.classList.remove("ok", "degraded", "error");
      els.healthPill.classList.add(payload.status === "ok" ? "ok" : "degraded");
      const errors = Object.entries(payload.errors || {});
      els.healthPill.title = errors.length
        ? errors.map(([name, message]) => `${name}: ${message}`).join("\n")
        : `Device: ${payload.device}. All requested models are loaded.`;
    } catch {
      els.healthPill.classList.remove("ok", "degraded");
      els.healthPill.classList.add("error");
      els.healthText.textContent = "Status unavailable";
    }
  }

  async function loadModelDetails() {
    try {
      const response = await fetch("/api/models", { headers: { Accept: "application/json" } });
      if (!response.ok) throw new Error("models request failed");
      const payload = await response.json();
      els.modelMeta.replaceChildren();
      for (const model of payload.models || []) {
        const row = createElement("div", "meta-row");
        row.append(createElement("span", "meta-label", model.display_name));
        const status = model.loaded ? `${model.input_size}px · ${model.labels.length} classes` : "unavailable";
        const value = createElement("span", "meta-value", status);
        value.title = `Classes: ${(model.labels || []).join(", ")}`;
        row.append(value);
        els.modelMeta.append(row);
      }
    } catch {
      els.modelMeta.replaceChildren(
        createElement("div", "meta-row", "Model details unavailable.")
      );
    }
  }

  function bindEvents() {
    els.dropZone.addEventListener("click", () => els.fileInput.click());
    els.dropZone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        els.fileInput.click();
      }
    });

    els.fileInput.addEventListener("change", () => {
      const file = els.fileInput.files && els.fileInput.files[0];
      if (file) selectFile(file);
    });

    let dragDepth = 0;
    els.dropZone.addEventListener("dragenter", (event) => {
      event.preventDefault();
      dragDepth += 1;
      els.dropZone.classList.add("drag-over");
    });
    els.dropZone.addEventListener("dragover", (event) => {
      event.preventDefault();
      if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
    });
    els.dropZone.addEventListener("dragleave", (event) => {
      event.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) els.dropZone.classList.remove("drag-over");
    });
    els.dropZone.addEventListener("drop", (event) => {
      event.preventDefault();
      event.stopPropagation();
      dragDepth = 0;
      els.dropZone.classList.remove("drag-over");
      const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (file) selectFile(file);
    });

    window.addEventListener("dragover", (event) => event.preventDefault());
    window.addEventListener("drop", (event) => {
      if (!els.dropZone.contains(event.target)) event.preventDefault();
    });

    els.analyzeBtn.addEventListener("click", analyze);
    els.clearBtn.addEventListener("click", clearAll);

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && state.file && !state.loading) clearAll();
    });
  }

  bindEvents();
  loadHealth();
  loadModelDetails();
})();
