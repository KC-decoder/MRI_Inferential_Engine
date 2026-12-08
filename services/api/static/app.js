const PIPELINE_STATES = [
  "QUEUED",
  "VALIDATING",
  "PREPROCESSING",
  "INFERENCING",
  "POSTPROCESSING",
  "MEASURING",
  "EXPORTING",
  "REVIEW_REQUIRED",
];

const TERMINAL_SUCCESS = new Set(["REVIEW_REQUIRED", "COMPLETED"]);
const TERMINAL_FAILURE = new Set(["FAILED", "CANCELLED"]);
const state = {
  jobId: null,
  studyId: null,
  modelId: null,
  pollTimer: null,
  validationTimer: null,
  evidence: null,
  datasetRecognition: null,
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

function showView(name) {
  $$(".view").forEach((view) => view.classList.toggle("active", view.id === `${name}-view`));
  $$(".step").forEach((step) => step.classList.toggle("active", step.dataset.view === name));
  const step = $(`.step[data-view="${name}"]`);
  if (step) step.disabled = false;
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function setBusy(busy, label = "Working…") {
  const button = $("#submit-button");
  button.disabled = busy;
  button.textContent = busy ? label : "Upload and start inference";
}

function errorMessage(error) {
  if (error?.detail?.message) return error.detail.message;
  if (typeof error?.detail === "string") return error.detail;
  return error?.message || "The request could not be completed.";
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("application/json") ? await response.json() : await response.text();
  if (!response.ok) {
    const failure = typeof payload === "object" ? payload : { message: payload };
    throw failure;
  }
  return payload;
}

function selectedWorkflow() {
  return $("input[name='workflow']:checked").value;
}

function updateWorkflow() {
  const workflow = selectedWorkflow();
  $("#brats-inputs").hidden = workflow !== "brats";
  $("#totalseg-inputs").hidden = workflow !== "totalseg";
  $$(".workflow-card").forEach((card) => {
    card.classList.toggle("selected", card.querySelector("input").checked);
  });
}

function niftiStem(filename) {
  return filename.toLowerCase().replace(/\.nii(\.gz)?$/, "").replace(/[^a-z0-9]+/g, "_");
}

function inferBratsSequence(filename) {
  const tokens = new Set(niftiStem(filename).split("_").filter(Boolean));
  const aliases = [
    ["FLAIR", ["flair", "t2flair"]],
    ["T1c", ["t1c", "t1ce", "t1gd", "t1post", "postcontrast"]],
    ["T2", ["t2"]],
    ["T1", ["t1"]],
  ];
  return aliases.find(([, names]) => names.some((name) => tokens.has(name)))?.[0] || null;
}

function isReferenceLabel(filename) {
  const tokens = new Set(niftiStem(filename).split("_").filter(Boolean));
  return ["label", "labels", "seg", "segmentation", "mask", "reference"]
    .some((name) => tokens.has(name));
}

function resolveBratsFolder() {
  const files = [...$("#brats-folder").files]
    .filter((file) => /\.nii(\.gz)?$/i.test(file.name));
  if (!files.length) throw new Error("Choose a subject folder containing NIfTI volumes.");

  const resolved = new Map();
  const unknown = [];
  files.forEach((file) => {
    if (isReferenceLabel(file.name)) return;
    const sequence = inferBratsSequence(file.name);
    if (!sequence) {
      unknown.push(file.name);
      return;
    }
    if (resolved.has(sequence)) {
      throw new Error(`Multiple files resolve to ${sequence}: ${resolved.get(sequence).name}, ${file.name}.`);
    }
    resolved.set(sequence, file);
  });
  if (unknown.length) throw new Error(`Could not resolve sequence names for: ${unknown.join(", ")}.`);
  const missing = ["T1", "T1c", "T2", "FLAIR"].filter((name) => !resolved.has(name));
  if (missing.length) throw new Error(`Subject folder is missing: ${missing.join(", ")}.`);
  return resolved;
}

function renderBratsResolution() {
  const notice = $("#form-error");
  notice.hidden = true;
  $$("#brats-resolution [data-sequence]").forEach((item) => {
    item.classList.remove("resolved");
    item.querySelector("small").textContent = "Not resolved";
  });
  if (!$("#brats-folder").files.length) return;
  try {
    const resolved = resolveBratsFolder();
    resolved.forEach((file, sequence) => {
      const item = $(`#brats-resolution [data-sequence="${sequence}"]`);
      item.classList.add("resolved");
      item.querySelector("small").textContent = file.name;
    });
  } catch (error) {
    notice.textContent = errorMessage(error);
    notice.hidden = false;
  }
}

function uploadPayload() {
  const workflow = selectedWorkflow();
  const form = new FormData();
  if (workflow === "brats") {
    const resolved = resolveBratsFolder();
    resolved.forEach((file) => {
      form.append("files", file, file.name);
    });
  } else {
    const files = [...$("#totalseg-files").files];
    if (!files.length) throw new Error("Select a 3D NIfTI, DICOM instances, or DICOM ZIP.");
    files.forEach((file) => form.append("files", file, file.name));
  }
  return form;
}

async function submitAnalysis(event) {
  event.preventDefault();
  const notice = $("#form-error");
  notice.hidden = true;
  try {
    setBusy(true, "Uploading…");
    const workflow = selectedWorkflow();
    const study = await api("/studies/upload", { method: "POST", body: uploadPayload() });
    state.datasetRecognition = study.meta?.dataset_recognition || null;
    const modelId = workflow === "brats" ? "monai_brats_mri" : "totalsegmentator_mri";
    setBusy(true, "Creating job…");
    const job = await api("/inference/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        study_id: study.study_id,
        model_id: modelId,
        export_dicom_seg: workflow === "totalseg" && study.source_format === "dicom",
        push_to_orthanc: workflow === "totalseg" && study.source_format === "dicom",
        force: $("#force-run").checked,
      }),
    });
    beginJob(job);
  } catch (error) {
    notice.textContent = errorMessage(error);
    notice.hidden = false;
    setBusy(false);
  }
}

function beginJob(job) {
  clearTimeout(state.validationTimer);
  state.jobId = job.job_id;
  state.studyId = job.study_id;
  state.modelId = job.model_id;
  $("#job-id").textContent = state.jobId;
  $("#study-id").textContent = state.studyId;
  $("#model-id").textContent = state.modelId;
  renderPipeline(job);
  showView("progress");
  pollJob();
}

function renderPipeline(job) {
  const currentIndex = PIPELINE_STATES.indexOf(job.status);
  $("#job-status").textContent = job.status;
  $("#pipeline").innerHTML = PIPELINE_STATES.map((stage, index) => {
    let className = "";
    if (TERMINAL_SUCCESS.has(job.status) || index < currentIndex) className = "done";
    if (index === currentIndex && !TERMINAL_SUCCESS.has(job.status)) className = "current";
    if (stage === "REVIEW_REQUIRED" && TERMINAL_SUCCESS.has(job.status)) className = "done";
    return `<li class="${className}"><span>${stage.replaceAll("_", " ")}</span></li>`;
  }).join("");
  const latest = job.events?.at(-1);
  const recognition = state.datasetRecognition;
  const evidenceMessage = recognition?.status === "server_verified"
    ? `Server verified ${recognition.dataset_id} / ${recognition.subject}.`
    : recognition?.status === "unregistered_input"
      ? "New input: inference will run without protected-reference validation."
      : null;
  $("#job-message").textContent = [
    evidenceMessage,
    latest?.message || `Current state: ${job.status}`,
  ].filter(Boolean).join(" ");
}

async function pollJob() {
  clearTimeout(state.pollTimer);
  try {
    const job = await api(`/inference/jobs/${state.jobId}`);
    renderPipeline(job);
    if (TERMINAL_SUCCESS.has(job.status)) {
      await loadResults();
      return;
    }
    if (TERMINAL_FAILURE.has(job.status)) {
      $("#progress-title").textContent = "Inference did not complete";
      $("#job-message").textContent = errorMessage(job.error || { message: `Job ${job.status.toLowerCase()}.` });
      return;
    }
    state.pollTimer = setTimeout(pollJob, 1500);
  } catch (error) {
    $("#job-message").textContent = `Status check failed: ${errorMessage(error)}. Retrying…`;
    state.pollTimer = setTimeout(pollJob, 3000);
  }
}

async function openExisting(event) {
  event.preventDefault();
  const jobId = $("#existing-job-id").value.trim();
  if (!jobId) return;
  try {
    const job = await api(`/inference/jobs/${encodeURIComponent(jobId)}`);
    beginJob(job);
  } catch (error) {
    const notice = $("#form-error");
    notice.textContent = errorMessage(error);
    notice.hidden = false;
  }
}

async function cancelJob() {
  if (!state.jobId) return;
  try {
    const job = await api(`/inference/jobs/${state.jobId}/cancel`, { method: "POST" });
    renderPipeline(job);
  } catch (error) {
    $("#job-message").textContent = errorMessage(error);
  }
}

function formatNumber(value, digits = 2) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toLocaleString(undefined, { maximumFractionDigits: digits }) : "—";
}

function renderMeasurements(payload) {
  const rows = payload.model_output || [];
  $("#measurements-body").innerHTML = rows.length ? rows.map((row) => `
    <tr>
      <td>${escapeHtml(row.structure || `Label ${row.label_id}`)}</td>
      <td>${formatNumber(row.volume_ml, 3)} mL</td>
      <td>${formatNumber(row.voxel_count, 0)}</td>
      <td>${row.largest_component_ml == null ? "—" : `${formatNumber(row.largest_component_ml, 3)} mL`}</td>
    </tr>`).join("") : '<tr><td colspan="4">No measurements were produced.</td></tr>';
}

function renderValidation(payload) {
  const status = $("#validation-status");
  const caption = $("#validation-caption");
  const content = $("#validation-content");
  if (!payload.available) {
    status.textContent = "Not registered";
    caption.textContent = "No protected reference";
    content.innerHTML = '<div class="message info">This study has input integrity evidence, but it is not registered as a governed reference case. Automatic reference validation is therefore not available.</div>';
    return;
  }
  status.textContent = payload.status;
  const result = payload.result || {};
  const gate = result.integration_gate || {};
  caption.textContent = gate.passed === true ? "Engineering gate passed" : gate.passed === false ? "Engineering gate did not pass" : "Validation queued or running";
  const metrics = result.metrics || {};
  const cards = ["TC", "WT", "ET"].filter((name) => metrics[name]).map((name) => `
    <div class="metric"><span>${name} Dice</span><strong>${formatNumber(metrics[name].dice, 4)}</strong><small>Precision ${formatNumber(metrics[name].precision, 3)} · Recall ${formatNumber(metrics[name].recall, 3)}</small></div>`).join("");
  content.innerHTML = `${cards ? `<div class="metric-grid">${cards}</div>` : '<div class="empty-state">Validation is queued or running.</div>'}
    <div class="message ${gate.passed === false ? "error" : "info"}">${escapeHtml(gate.scope || "Engineering validation")} · ${escapeHtml(result.clinical_review_status || "Clinical review unknown")}</div>`;
}

function evidenceItem(label, value) {
  return `<div><dt>${escapeHtml(label)}</dt><dd>${escapeHtml(value || "Not recorded")}</dd></div>`;
}

function gpuEvidence(gpu) {
  if (!gpu) return null;
  if (typeof gpu !== "object") return gpu;
  return [
    gpu.name,
    gpu.compute_capability ? `sm_${String(gpu.compute_capability).replace(".", "")}` : null,
    gpu.total_memory_gib == null ? null : `${formatNumber(gpu.total_memory_gib, 2)} GiB`,
  ].filter(Boolean).join(" · ");
}

function renderProvenance(results) {
  const provenance = results.provenance || {};
  const release = provenance.model_release || {};
  const environment = provenance.environment || {};
  const params = provenance.job_params || {};
  const dataset = params.dataset_evidence || {};
  const tracking = provenance.experiment_tracking || {};
  $("#result-model").textContent = provenance.model_id || state.modelId || "—";
  $("#result-release").textContent = release.release_id || "Release not recorded";
  $("#result-duration").textContent = provenance.timings_s?.end_to_end == null ? "—" : `${formatNumber(provenance.timings_s.end_to_end, 2)} s`;
  $("#tracking-status").textContent = tracking.status || "Not configured";
  $("#tracking-caption").textContent = tracking.run_id ? `Run ${tracking.run_id.slice(0, 12)}…` : "MLflow evidence";
  $("#review-status").textContent = results.review?.status || "Review pending";
  $("#provenance-grid").innerHTML = [
    evidenceItem("Model release", release.release_id),
    evidenceItem("Lifecycle", release.lifecycle_state),
    evidenceItem("Model config hash", provenance.model_config_hash),
    evidenceItem("Platform Git commit", environment.platform_git_commit),
    evidenceItem("Container image", environment.container_image),
    evidenceItem("Container image ID", environment.container_image_id),
    evidenceItem("GPU", gpuEvidence(provenance.gpu)),
    evidenceItem("Segmentation array SHA-256", provenance.segmentation_sha256),
    evidenceItem("Dataset", dataset.dataset_id),
    evidenceItem("DVC hash", dataset.dvc_hash),
    evidenceItem("Dataset Git commit", dataset.git_commit),
    evidenceItem("MLflow run", tracking.run_id),
  ].join("");
  $("#dataset-notice").textContent = dataset.dataset_id
    ? dataset.verification_status === "server_verified"
      ? `Dataset evidence is server_verified. Uploaded sequence hashes matched the protected ${dataset.dataset_id} registry.`
      : `Dataset evidence is ${dataset.verification_status || "declared"}; it is not server-verified.`
    : "Input checksums are verified. This study is not registered as a governed DVC dataset.";
}

function renderDownloads(result) {
  const available = [
    ["Segmentation NIfTI", "segmentation.nii.gz", result.nifti],
    ["Measurements JSON", "measurements.json", result.measurements],
    ["Provenance JSON", "provenance.json", result.provenance],
    ["DICOM SEG", "seg.dcm", result.dicom_seg],
    ["DICOM SR", "sr.dcm", result.dicom_sr],
  ].filter(([, , exists]) => exists);
  $("#downloads").innerHTML = available.map(([label, file]) => `<a href="/inference/jobs/${state.jobId}/results?file=${encodeURIComponent(file)}" download>${escapeHtml(label)}</a>`).join("") || "No downloadable artifacts were produced.";
}

async function loadResults() {
  try {
    const [results, measurements] = await Promise.all([
      api(`/inference/jobs/${state.jobId}/results`),
      api(`/inference/jobs/${state.jobId}/measurements`),
    ]);
    state.evidence = { results, validation: null };
    state.studyId = results.provenance?.inputs?.study_id || state.studyId;
    renderMeasurements(measurements);
    renderProvenance(results);
    renderDownloads(results.result || {});
    $("#raw-evidence").textContent = JSON.stringify(state.evidence, null, 2);
    showView("results");
    await pollValidationEvidence();
  } catch (error) {
    $("#job-message").textContent = `Results could not be loaded: ${errorMessage(error)}`;
  }
}

async function pollValidationEvidence() {
  clearTimeout(state.validationTimer);
  try {
    const validation = await api(`/inference/jobs/${state.jobId}/validation`);
    renderValidation(validation);
    state.evidence.validation = validation;
    $("#raw-evidence").textContent = JSON.stringify(state.evidence, null, 2);
    if (validation.available && ["QUEUED", "VALIDATING"].includes(validation.status)) {
      state.validationTimer = setTimeout(pollValidationEvidence, 2000);
    }
  } catch (error) {
    $("#validation-content").innerHTML = `<div class="message error">Validation status could not be loaded: ${escapeHtml(errorMessage(error))}</div>`;
    state.validationTimer = setTimeout(pollValidationEvidence, 4000);
  }
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>'"]/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;",
  })[character]);
}

function resetPage() {
  clearTimeout(state.pollTimer);
  clearTimeout(state.validationTimer);
  state.jobId = null;
  state.studyId = null;
  state.modelId = null;
  state.evidence = null;
  state.datasetRecognition = null;
  $("#upload-form").reset();
  updateWorkflow();
  setBusy(false);
  showView("submit");
}

$$('input[name="workflow"]').forEach((input) => input.addEventListener("change", updateWorkflow));
$("#brats-folder").addEventListener("change", renderBratsResolution);
$("#upload-form").addEventListener("submit", submitAnalysis);
$("#existing-form").addEventListener("submit", openExisting);
$("#cancel-job").addEventListener("click", cancelJob);
$("#new-analysis").addEventListener("click", resetPage);
updateWorkflow();
