"use strict";

const actionInfo = {
  inspect_image_metadata: ["Inspect image", "ScanSearch"],
  crop_image: ["Crop", "Crop"],
  zoom_image: ["Zoom in", "ZoomIn"],
  draw_bounding_box: ["Mark region", "ScanSearch"],
  identify_disease: ["Find evidence", "Search"],
  search_knowledge_base: ["Search the KB", "BookOpen"],
  triage_agri_issue: ["Triage", "ScanSearch"],
  get_management_advice: ["Get advice", "Leaf"],
  retrieve_multimodal_evidence: ["Compare evidence", "Layers"],
  visual_retrieve: ["Visual search", "Image"],
  submit_answer: ["Answer", "Send"]
};
const caseInfo = {
  tomato: ["Tomato leaves", "Leaf"],
  pantry: ["Pantry moths", "Bug"],
  mallow: ["Pink flowers", "Flower2"]
};
const dimensions = [
  ["evidence_grounding", "Grounding", 2],
  ["trajectory_quality", "Trajectory", 2],
  ["tool_efficiency", "Tool use", 1],
  ["visual_reasoning", "Visual evidence", 1]
];
const byId = (id) => document.getElementById(id);
const text = (id, value) => {
  const target = byId(id);
  if (target.textContent !== String(value)) target.textContent = value;
};
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const STEP_DURATION = 7200;
let episodes = [];
let activeEpisode;
let activeStep = 0;
let progress = 0;
let playing = false;
let speed = 1;
let lastFrame = null;
let phase = "";
let frame = null;
let manualImage = false;
let selectedImage = "";
let imageOptions = [];
let observer;

function node(tag, content, className) {
  const result = document.createElement(tag);
  if (content !== undefined) result.textContent = content;
  if (className) result.className = className;
  return result;
}

function icon(name) {
  const library = window.agriIcons;
  if (!library || !library.icons[name]) return node("span", "", "icon-fallback");
  return library.createElement(library.icons[name], { "aria-hidden": "true", focusable: "false" });
}

function fillIcons() {
  document.querySelectorAll("[data-icon]").forEach((placeholder) => {
    placeholder.replaceWith(icon(placeholder.dataset.icon));
  });
}

function animateIn(target, distance = 6) {
  if (reduceMotion.matches || !target.animate) return;
  target.getAnimations().forEach((animation) => animation.cancel());
  target.animate([
    { opacity: .3, translate: "0 " + distance + "px" },
    { opacity: 1, translate: "0 0" }
  ], { duration: 330, easing: "cubic-bezier(.2,.7,.2,1)" });
}

function updateLocation() {
  const parameters = new URLSearchParams({ case: activeEpisode.key, step: String(activeStep + 1) });
  history.replaceState(null, "", "#" + parameters.toString());
}

function sourceImage(step) {
  const paths = [...activeEpisode.images, ...activeEpisode.steps.map((entry) => entry.image).filter(Boolean)];
  return paths.includes(step.params.image_path) ? step.params.image_path : activeEpisode.images[0];
}

function showImage(path) {
  const image = byId("step-image");
  const option = imageOptions.find((entry) => entry.path === path);
  if (!option) return;
  const changed = selectedImage !== path;
  selectedImage = path;
  image.alt = activeEpisode.title + ": " + option.caption;
  if (changed) {
    image.src = path;
    animateIn(image, 2);
  }
  text("image-caption", option.caption);
  byId("crop-region").hidden = true;
  byId("image-picker").querySelectorAll("button").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.path === path));
  });
  if (byId("image-dialog").open) {
    byId("dialog-image").src = path;
    byId("dialog-image").alt = image.alt;
    text("dialog-caption", option.caption);
  }
}

function renderImages(step) {
  imageOptions = activeEpisode.images.map((path, index) => ({
    path, caption: "Original image " + (index + 1), label: "Original consultation image " + (index + 1)
  }));
  const source = sourceImage(step);
  if (!imageOptions.some((entry) => entry.path === source)) {
    imageOptions.push({ path: source, caption: "Previous tool output", label: "Image supplied to this tool" });
  }
  if (step.image && !imageOptions.some((entry) => entry.path === step.image)) {
    imageOptions.push({
      path: step.image,
      caption: step.action === "zoom_image" ? "Recorded zoom output" : "Recorded crop output",
      label: "Recorded tool output"
    });
  }
  byId("image-picker").replaceChildren(...imageOptions.map((option) => {
    const button = node("button");
    button.type = "button";
    button.dataset.path = option.path;
    button.setAttribute("aria-label", option.label);
    button.dataset.tooltip = option.label;
    const thumbnail = node("img");
    thumbnail.src = option.path;
    thumbnail.alt = "";
    thumbnail.width = 18;
    thumbnail.height = 21;
    button.append(thumbnail);
    button.addEventListener("click", () => {
      pause();
      manualImage = true;
      showImage(option.path);
    });
    return button;
  }));
  showImage(source);
}

function positionCrop() {
  const step = activeEpisode?.steps[activeStep];
  const region = byId("crop-region");
  if (!step || phase !== "act" || manualImage || selectedImage !== sourceImage(step)) {
    region.hidden = true;
    return;
  }
  let box = step.params.bbox;
  if (step.action === "zoom_image") {
    const [x, y] = step.params.center || [.5, .5];
    const half = .5 / (step.params.scale || 2);
    box = [x - half, y - half, x + half, y + half];
  }
  const image = byId("step-image");
  if (!box || !image.naturalWidth) { region.hidden = true; return; }
  const viewport = byId("image-viewport");
  const ratio = Math.min(viewport.clientWidth / image.naturalWidth, viewport.clientHeight / image.naturalHeight);
  const width = image.naturalWidth * ratio;
  const height = image.naturalHeight * ratio;
  const values = step.params.normalized === false
    ? [box[0] / image.naturalWidth, box[1] / image.naturalHeight, box[2] / image.naturalWidth, box[3] / image.naturalHeight]
    : box;
  const [x1, y1, x2, y2] = values.map((value) => Math.max(0, Math.min(1, value)));
  Object.assign(region.style, {
    left: ((viewport.clientWidth - width) / 2 + x1 * width) + "px",
    top: ((viewport.clientHeight - height) / 2 + y1 * height) + "px",
    width: ((x2 - x1) * width) + "px",
    height: ((y2 - y1) * height) + "px"
  });
  region.hidden = false;
}

function observation(step) {
  if (step.action === "submit_answer") return "Final answer submitted to the environment.";
  if (step.feedback.evidence_summary) {
    const count = step.feedback.evidence_summary.total_rows;
    return count + " candidate evidence rows returned.";
  }
  if (step.feedback.result_count === 0) return "No matching knowledge-base entries returned.";
  if (step.feedback.visual_evidence) {
    const info = step.feedback.visual_evidence;
    const size = info.width && info.height ? " (" + info.width + " x " + info.height + " px)" : "";
    return (step.action === "zoom_image" ? "Magnified image returned" : "Cropped image returned") + size + ".";
  }
  if (step.action === "inspect_image_metadata") return "Image inspection recorded.";
  if (step.action === "triage_agri_issue") return "Triage returned for " + (step.feedback.species || "the consultation") + ".";
  return "Tool feedback returned to the agent.";
}

function renderFeedback(step, returned) {
  const output = byId("evidence-output");
  output.replaceChildren();
  byId("observation-icon").replaceChildren(icon(returned
    ? (step.feedback.result_count === 0 ? "CircleAlert" : "Check") : "Layers"));
  if (!returned) {
    text("observation-text", phase === "think" ? "Awaiting the agent's action." : "Tool call in progress.");
    return;
  }
  text("observation-text", observation(step));
  const summary = step.feedback.evidence_summary;
  if (summary) {
    const seen = new Set();
    for (const row of summary.top_rows || []) {
      const label = (row.species || row.field || "KB #" + row.faq_id).split(",")[0];
      if (seen.has(label)) continue;
      seen.add(label);
      const result = node("span", label, row.relevance?.use_as === "recall_only" ? "rejected" : "");
      result.title = "KB #" + row.faq_id + (row.relevance?.mismatch_reason ? ": " + row.relevance.mismatch_reason : "");
      output.append(result);
    }
  }
  const accepted = step.ledger?.accepted_total || 0;
  const rejected = step.ledger?.rejected_total || 0;
  text("ledger-text", accepted + " accepted / " + rejected + " rejected");
}

function renderPhase(nextPhase) {
  if (nextPhase === phase) return;
  phase = nextPhase;
  const step = activeEpisode.steps[activeStep];
  byId("stage").dataset.phase = phase;
  const isAnswer = step.action === "submit_answer";
  byId("stage").dataset.answer = String(isAnswer);
  const returned = phase === "observe";
  text("agent-status", returned ? (isAnswer ? "Submitted" : "Evidence received") : phase === "act" ? "Tool call" : "Considering");
  text("env-status", returned ? "Returned" : phase === "act" ? "Working" : "Ready");
  text("thought-label", isAnswer ? (returned ? "Answer excerpt" : "Final answer") : "Working hypothesis");
  const answerExcerpt = activeEpisode.answer.match(/^[\s\S]*?[.!?](?:\s|$)/)?.[0].trim() || activeEpisode.answer;
  text("agent-thought", isAnswer
    ? (returned ? answerExcerpt : "Preparing the final recommendation from the recorded evidence.")
    : (step.reason.working_hypothesis || step.reason.why_this_tool || "Considering the available evidence."));
  if (!manualImage) showImage(returned && step.image ? step.image : sourceImage(step));
  renderFeedback(step, returned);
  positionCrop();
  if (returned) {
    animateIn(byId("observation-text"), 4);
    if (isAnswer) {
      byId("episode-details").open = true;
      animateIn(byId("agent-thought"));
    }
  }
}

function updateTransport() {
  byId("stage").dataset.playing = String(playing);
  const label = playing ? "Pause playback" : "Play episode";
  byId("play").setAttribute("aria-label", label);
  byId("play").dataset.tooltip = label;
  byId("play").replaceChildren(icon(playing ? "Pause" : "Play"));
  byId("previous").disabled = activeStep === 0;
  byId("next").disabled = activeStep === activeEpisode.steps.length - 1;
}

function updateProgress() {
  const total = (activeStep + progress) / activeEpisode.steps.length;
  byId("seek").value = String(Math.round(total * 1000));
  byId("seek").style.setProperty("--played", (total * 100).toFixed(2) + "%");
  const state = progress >= 1 && activeStep === activeEpisode.steps.length - 1
    ? "Episode complete"
    : playing ? (phase === "think" ? "Agent considers" : phase === "act" ? "Action sent" : "Observation returned") : "Paused";
  text("playback-status", state + " / " + actionInfo[activeEpisode.steps[activeStep].action]?.[0]);
  text("step-count", (activeStep + 1) + " / " + activeEpisode.steps.length);
  byId("seek").setAttribute("aria-valuetext", "Step " + (activeStep + 1) + " of " + activeEpisode.steps.length);
}

function pause() {
  playing = false;
  lastFrame = null;
  cancelAnimationFrame(frame);
  frame = null;
  if (activeEpisode) { updateTransport(); updateProgress(); }
}

function play() {
  if (!activeEpisode || playing) return;
  if (activeStep === activeEpisode.steps.length - 1 && progress >= 1) selectStep(0, 0);
  playing = true;
  lastFrame = null;
  updateTransport();
  frame = requestAnimationFrame(tick);
}

function tick(time) {
  if (!playing) return;
  if (lastFrame !== null) progress += Math.min(time - lastFrame, 100) * speed / STEP_DURATION;
  lastFrame = time;
  if (progress >= 1) {
    if (activeStep < activeEpisode.steps.length - 1) selectStep(activeStep + 1, 0);
    else {
      progress = 1;
      renderPhase("observe");
      pause();
      return;
    }
  }
  renderPhase(progress < .27 ? "think" : progress < .53 ? "act" : "observe");
  updateProgress();
  frame = requestAnimationFrame(tick);
}

function selectStep(index, initialProgress = .6, writeLocation = true) {
  if (!activeEpisode || !Number.isInteger(index)) return;
  activeStep = Math.max(0, Math.min(index, activeEpisode.steps.length - 1));
  progress = Math.max(0, Math.min(initialProgress, 1));
  manualImage = false;
  selectedImage = "";
  phase = "";
  const step = activeEpisode.steps[activeStep];
  const [label, iconName] = actionInfo[step.action] || [step.action, "Layers"];
  byId("action-icon").replaceChildren(icon(iconName));
  text("action-name", step.action + "()");
  text("agent-reason", step.reason.why_this_tool || step.params.remaining_uncertainty || "Final recommendation submitted.");
  const previousLedger = activeStep ? activeEpisode.steps[activeStep - 1].ledger : null;
  text("ledger-text", (previousLedger?.accepted_total || 0) + " accepted / " + (previousLedger?.rejected_total || 0) + " rejected");
  text("raw-output", JSON.stringify({
    step: step.step, action: step.action, params: step.params, agent_reason: step.reason,
    returned_feedback: step.feedback, evidence_ledger: step.ledger,
    ...(step.step_score === undefined ? {} : { saved_step_score: step.step_score })
  }, null, 2));
  byId("step-list").querySelectorAll("button").forEach((button, buttonIndex) => {
    if (buttonIndex === activeStep) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
    button.dataset.complete = String(buttonIndex < activeStep);
  });
  byId("record-details").open = false;
  renderImages(step);
  renderPhase(progress < .27 ? "think" : progress < .53 ? "act" : "observe");
  updateTransport();
  updateProgress();
  if (writeLocation) updateLocation();
  animateIn(byId("action-name"), 3);
}

function setScore(name, value, maximum) {
  text(name + "-score", Number(value).toFixed(2) + " / " + maximum);
  byId(name + "-bar").value = value;
}

function selectCase(key, stepIndex = 0, writeLocation = true, autoplay = false) {
  const episode = episodes.find((entry) => entry.key === key);
  if (!episode) return;
  pause();
  activeEpisode = episode;
  byId("image-dialog").dataset.resume = "false";
  byId("image-dialog").close();
  byId("replay").setAttribute("aria-labelledby", "tab-" + key);
  byId("case-picker").querySelectorAll("button").forEach((button) => {
    const selected = button.dataset.case === key;
    button.setAttribute("aria-selected", String(selected));
    button.tabIndex = selected ? 0 : -1;
  });
  text("case-question", episode.question_short);
  text("case-id", episode.task_id);
  text("case-note", episode.note);
  text("agent-answer", episode.answer);
  text("reference-answer", episode.reference);
  text("full-question", episode.question);
  text("answer-summary", "Answer " + episode.scores.answer + "/4");
  text("process-summary", "Process " + episode.scores.process + "/6");
  setScore("answer", episode.scores.answer, 4);
  setScore("process", episode.scores.process, 6);
  byId("subscore-list").replaceChildren(...dimensions.flatMap(([keyName, label, maximum]) => [
    node("dt", label), node("dd", Number(episode.subscores[keyName]).toFixed(2) + "/" + maximum)
  ]));
  byId("episode-details").open = false;
  byId("step-list").replaceChildren(...episode.steps.map((step, index) => {
    const [label, iconName] = actionInfo[step.action] || [step.action, "Layers"];
    const item = node("li");
    const button = node("button");
    button.type = "button";
    button.setAttribute("aria-label", "Step " + (index + 1) + ": " + label);
    const stepNode = node("span", undefined, "step-node");
    stepNode.append(icon(iconName));
    button.append(stepNode, node("span", label));
    button.addEventListener("click", () => { pause(); selectStep(index); });
    item.append(button);
    return item;
  }));
  selectStep(stepIndex, autoplay ? 0 : .6, writeLocation);
  if (autoplay) play();
  for (const path of new Set([...episode.images, ...episode.steps.map((step) => step.image).filter(Boolean)])) {
    const preload = new window.Image();
    preload.src = path;
  }
}

function readLocation() {
  const parameters = new URLSearchParams(location.hash.slice(1));
  const key = parameters.get("case");
  if (!episodes.some((episode) => episode.key === key)) return false;
  const raw = Number(parameters.get("step") || 1);
  selectCase(key, Number.isInteger(raw) ? raw - 1 : 0, false);
  return true;
}

function openImage() {
  if (!selectedImage) return;
  const wasPlaying = playing;
  pause();
  byId("image-dialog").dataset.resume = String(wasPlaying);
  byId("dialog-image").src = selectedImage;
  byId("dialog-image").alt = byId("step-image").alt;
  text("dialog-caption", byId("image-caption").textContent);
  byId("image-dialog").showModal();
}

async function initialize() {
  fillIcons();
  try {
    const response = await fetch("data/trajectories.json");
    if (!response.ok) throw new Error("Records unavailable");
    const payload = await response.json();
    episodes = payload.cases;
    if (!Array.isArray(episodes) || !episodes.length) throw new Error("No records");
    byId("case-picker").replaceChildren(...episodes.map((episode) => {
      const [label, iconName] = caseInfo[episode.key] || [episode.title, "Leaf"];
      const button = node("button");
      button.type = "button";
      button.id = "tab-" + episode.key;
      button.dataset.case = episode.key;
      button.setAttribute("role", "tab");
      button.setAttribute("aria-controls", "replay");
      button.append(icon(iconName), node("span", label));
      button.addEventListener("click", () => {
        if (activeEpisode?.key !== episode.key) selectCase(episode.key, 0, true, !reduceMotion.matches);
      });
      button.addEventListener("keydown", (event) => {
        const keys = { ArrowRight: 1, ArrowLeft: -1 };
        const index = episodes.indexOf(episode);
        if (!(event.key in keys) && event.key !== "Home" && event.key !== "End") return;
        event.preventDefault();
        const target = event.key === "Home" ? 0 : event.key === "End" ? episodes.length - 1
          : (index + keys[event.key] + episodes.length) % episodes.length;
        selectCase(episodes[target].key, 0, true, false);
        byId("tab-" + episodes[target].key).focus();
      });
      return button;
    }));
    byId("load-state").hidden = true;
    byId("replay").hidden = false;
    if (!readLocation()) selectCase(episodes[0].key, 0, true, !reduceMotion.matches);
    observer = new ResizeObserver(positionCrop);
    observer.observe(byId("image-viewport"));
  } catch (error) {
    pause();
    byId("replay").hidden = true;
    byId("load-state").replaceChildren(icon("CircleAlert"), node("p", "The saved episode could not be loaded."));
    const retry = node("button", "Try again", "retry-button");
    retry.type = "button";
    retry.addEventListener("click", () => location.reload());
    byId("load-state").append(retry);
  }
}

byId("play").addEventListener("click", () => { if (playing) pause(); else play(); });
byId("restart").addEventListener("click", () => {
  pause();
  if (!activeEpisode) return;
  byId("episode-details").open = false;
  selectStep(0, reduceMotion.matches ? .6 : 0);
  if (!reduceMotion.matches) play();
});
byId("previous").addEventListener("click", () => { pause(); selectStep(activeStep - 1); });
byId("next").addEventListener("click", () => { pause(); selectStep(activeStep + 1); });
byId("speed").addEventListener("change", (event) => { speed = Number(event.target.value); });
byId("seek").addEventListener("input", (event) => {
  if (!activeEpisode) return;
  const position = Number(event.target.value) / 1000 * activeEpisode.steps.length;
  pause();
  const index = Math.min(Math.floor(position), activeEpisode.steps.length - 1);
  selectStep(index, position - index);
});
byId("expand-image").addEventListener("click", openImage);
byId("close-dialog").addEventListener("click", () => byId("image-dialog").close());
byId("image-dialog").addEventListener("click", (event) => {
  if (event.target !== event.currentTarget) return;
  const bounds = event.currentTarget.getBoundingClientRect();
  if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) event.currentTarget.close();
});
byId("image-dialog").addEventListener("close", () => {
  if (byId("image-dialog").dataset.resume === "true") {
    byId("image-dialog").dataset.resume = "false";
    if (!document.hidden && !reduceMotion.matches) play();
  }
});
byId("step-image").addEventListener("load", positionCrop);
window.addEventListener("hashchange", readLocation);
document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
reduceMotion.addEventListener("change", () => { if (reduceMotion.matches) pause(); });
window.addEventListener("pagehide", () => { pause(); observer?.disconnect(); });
initialize();
