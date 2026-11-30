const actionLabels = {
  inspect_image_metadata: "Inspect image",
  crop_image: "Crop symptoms",
  zoom_image: "Magnify the crop",
  draw_bounding_box: "Mark a region",
  identify_disease: "Retrieve diagnostic evidence",
  search_knowledge_base: "Search knowledge base",
  triage_agri_issue: "Triage the issue",
  get_management_advice: "Retrieve management advice",
  retrieve_multimodal_evidence: "Retrieve multimodal evidence",
  visual_retrieve: "Retrieve similar images",
  submit_answer: "Submit answer"
};
const dimensions = [
  ["evidence_grounding", "Grounding", 2],
  ["trajectory_quality", "Trajectory", 2],
  ["tool_efficiency", "Tool efficiency", 1],
  ["visual_reasoning", "Visual evidence", 1]
];
const byId = (identifier) => document.getElementById(identifier);
const setText = (identifier, value) => { byId(identifier).textContent = value; };
let episodes = [];
let activeEpisode;
let activeStep = 0;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function setScore(name, value, maximum) {
  byId(name + "-score").replaceChildren(
    document.createTextNode(Number(value).toFixed(2)),
    element("small", " / " + maximum)
  );
  byId(name + "-bar").value = Number(value);
}

function updateLocation() {
  const hash = new URLSearchParams({ case: activeEpisode.key, step: String(activeStep + 1) });
  history.replaceState(null, "", "#" + hash.toString());
}

function showImage(path, caption, isOutput) {
  byId("step-image").src = path;
  byId("step-image").alt = activeEpisode.title + ": " + caption;
  byId("image-link").href = path;
  setText("image-caption", caption);
  setText("media-type", isOutput ? "Saved tool output" : "MIRAGE source image");
  for (const button of byId("image-picker").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.path === path));
  }
}

function renderImages(step) {
  const picker = byId("image-picker");
  const options = activeEpisode.images.map((path, index) => ({
    path, label: "Original " + (index + 1), caption: "Original consultation image " + (index + 1) + " · MIRAGE-MMST"
  }));
  if (step.image) options.push({
    path: step.image, label: "Tool output", caption: "Recorded " + step.action.replaceAll("_", " ") + " output · step " + step.step,
    isOutput: true
  });
  picker.replaceChildren(...options.map((option) => {
    const button = element("button", option.label);
    button.type = "button";
    button.dataset.path = option.path;
    button.addEventListener("click", () => showImage(option.path, option.caption, option.isOutput));
    return button;
  }));
  picker.hidden = options.length < 2;
  const selected = options.find((option) => option.path === step.image) || options[0];
  showImage(selected.path, selected.caption, selected.isOutput);
}

function renderFeedback(step) {
  const output = byId("evidence-output");
  output.replaceChildren();
  const summary = step.feedback.evidence_summary;
  if (summary) {
    output.append(element("p", "Returned candidates · " + summary.total_rows + " evidence rows", "feedback-stat"));
    for (const row of summary.top_rows || []) {
      const item = element("div", undefined, "feedback-row");
      item.append(element("span", row.species || row.field || "Evidence candidate"), element("small", "KB #" + row.faq_id));
      output.append(item);
    }
  }
  const ledger = step.ledger;
  if (ledger && (ledger.accepted_total || ledger.rejected_total)) {
    output.append(element("p", "Evidence ledger: " + ledger.accepted_total + " accepted · " + ledger.rejected_total + " rejected", "feedback-stat"));
  }
  if (step.action === "submit_answer") {
    output.append(element("p", "Final answer submitted · saved step score " + step.step_score + " / 1", "feedback-stat"));
  }
}

function selectStep(index, writeLocation = true) {
  if (!activeEpisode || index < 0 || index >= activeEpisode.steps.length) return;
  activeStep = index;
  const step = activeEpisode.steps[index];
  for (const [stepIndex, button] of Array.from(byId("step-list").querySelectorAll("button")).entries()) {
    if (stepIndex === index) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
  }
  setText("step-count", (index + 1) + " / " + activeEpisode.steps.length);
  setText("step-title", actionLabels[step.action] || step.action.replaceAll("_", " "));
  setText("step-reason", step.reason.why_this_tool || step.reason.working_hypothesis || "No separate rationale was recorded for this submission.");
  setText("raw-output", JSON.stringify({
    action: step.action,
    params: step.params,
    agent_reason: step.reason,
    returned_feedback: step.feedback,
    evidence_ledger: step.ledger,
    saved_step_score: step.step_score
  }, null, 2));
  byId("raw-details").open = false;
  byId("reference-details").open = step.action === "submit_answer";
  byId("previous").disabled = index === 0;
  byId("next").disabled = index === activeEpisode.steps.length - 1;
  renderImages(step);
  renderFeedback(step);
  if (writeLocation) updateLocation();
}

function selectCase(key, stepIndex = 0, writeLocation = true) {
  const episode = episodes.find((entry) => entry.key === key);
  if (!episode) return;
  activeEpisode = episode;
  for (const button of byId("case-picker").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.case === key));
  }
  setText("case-question", episode.question_short);
  setText("case-id", episode.task_id);
  setText("case-note", episode.note);
  setText("agent-answer", episode.answer);
  setText("reference-answer", episode.reference);
  setText("full-question", episode.question);
  setScore("answer", episode.scores.answer, 4);
  setScore("process", episode.scores.process, 6);
  setText("total-score", Number(episode.scores.total).toFixed(2) + " / 10");
  const mismatch = (episode.scores.answer >= 3) !== (episode.scores.process >= 4);
  setText("verdict", mismatch ? "Mismatch" : "Saved scores");
  byId("verdict").dataset.status = mismatch ? "mismatch" : "recorded";
  byId("subscore-list").replaceChildren(...dimensions.flatMap(([keyName, label, maximum]) => [
    element("dt", label),
    element("dd", Number(episode.subscores[keyName]).toFixed(2) + " / " + maximum)
  ]));
  byId("step-list").replaceChildren(...episode.steps.map((step, index) => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-label", "Step " + (index + 1) + ": " + (actionLabels[step.action] || step.action));
    const number = element("span", index + 1, "step-number");
    number.setAttribute("aria-hidden", "true");
    button.append(number, element("span", actionLabels[step.action] || step.action));
    button.addEventListener("click", () => selectStep(index));
    item.append(button);
    return item;
  }));
  selectStep(Math.max(0, Math.min(stepIndex, episode.steps.length - 1)), writeLocation);
}

function readLocation() {
  const parameters = new URLSearchParams(location.hash.slice(1));
  const key = parameters.get("case");
  if (!episodes.some((episode) => episode.key === key)) return false;
  const parsedStep = Number(parameters.get("step") || 1);
  selectCase(key, Number.isInteger(parsedStep) ? parsedStep - 1 : 0, false);
  return true;
}

async function initialize() {
  try {
    const response = await fetch("data/trajectories.json");
    if (!response.ok) throw new Error("Could not load saved trajectories");
    const payload = await response.json();
    episodes = payload.cases;
    if (!Array.isArray(episodes) || !episodes.length) throw new Error("No trajectories available");
    byId("case-picker").replaceChildren(...episodes.map((episode) => {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.case = episode.key;
      button.append(element("strong", episode.title), element("span", episode.theme));
      button.addEventListener("click", () => selectCase(episode.key));
      return button;
    }));
    byId("load-state").hidden = true;
    byId("replay").hidden = false;
    if (!readLocation()) selectCase(episodes[0].key);
  } catch (error) {
    setText("load-state", "The saved records could not be loaded. Open this demo through its hosted URL or a local HTTP server.");
    const link = element("a", " Download the records.");
    link.href = "data/trajectories.json";
    byId("load-state").append(link);
  }
}

byId("previous").addEventListener("click", () => {
  selectStep(activeStep - 1);
  if (byId("previous").disabled) byId("next").focus();
});
byId("next").addEventListener("click", () => {
  selectStep(activeStep + 1);
  if (byId("next").disabled) byId("previous").focus();
});
window.addEventListener("hashchange", readLocation);
initialize();
