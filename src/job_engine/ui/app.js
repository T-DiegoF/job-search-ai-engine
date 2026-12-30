const state = {
  jobs: [],
  selectedJobId: null,
  selectedPackage: null,
  workflowRunId: null,
};

const jobsStatus = document.getElementById("jobs-status");
const jobList = document.getElementById("job-list");
const jobDetail = document.getElementById("job-detail");
const researchDetail = document.getElementById("research-detail");
const packageDetail = document.getElementById("package-detail");
const researchButton = document.getElementById("research-company");
const generateButton = document.getElementById("generate-package");
const decisionForm = document.getElementById("decision-form");
const decisionNote = document.getElementById("decision-note");
const workflowStatus = document.getElementById("workflow-status");

function setText(element, value) {
  element.textContent = value == null ? "" : String(value);
}

function clearNode(element) {
  while (element.firstChild) {
    element.removeChild(element.firstChild);
  }
}

function jobPublicId(job) {
  return `${job.source}:${job.external_id}`;
}

async function readJson(response) {
  const payload = await response.json();
  if (!response.ok) {
    const detail = payload && payload.detail ? payload.detail : "Request failed";
    throw new Error(typeof detail === "string" ? detail : "Request failed");
  }
  return payload;
}

function renderJobs() {
  clearNode(jobList);
  if (!state.jobs.length) {
    setText(jobsStatus, "No ranked jobs yet. Load fixture jobs to start.");
    return;
  }
  setText(jobsStatus, `${state.jobs.length} ranked jobs`);
  state.jobs.forEach((item) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "job-card";
    if (jobPublicId(item.job) === state.selectedJobId) {
      button.classList.add("active");
    }
    const title = document.createElement("strong");
    setText(title, item.job.title);
    const meta = document.createElement("div");
    setText(meta, `${item.job.company_name} · rank ${item.rank}`);
    button.append(title, meta);
    button.addEventListener("click", () => {
      state.selectedJobId = jobPublicId(item.job);
      state.selectedPackage = null;
      renderJobs();
      renderJobDetail(item);
      renderResearch(null);
      renderPackage(null);
    });
    const row = document.createElement("li");
    row.append(button);
    jobList.append(row);
  });
}

function appendList(parent, heading, values) {
  const title = document.createElement("h3");
  setText(title, heading);
  parent.append(title);
  const list = document.createElement("ul");
  if (!values.length) {
    const empty = document.createElement("li");
    setText(empty, "None recorded");
    list.append(empty);
  } else {
    values.forEach((value) => {
      const item = document.createElement("li");
      setText(item, value);
      list.append(item);
    });
  }
  parent.append(list);
}

function renderJobDetail(item) {
  clearNode(jobDetail);
  jobDetail.classList.remove("empty");
  const title = document.createElement("h3");
  setText(title, item.job.title);
  const company = document.createElement("p");
  setText(company, item.job.company_name);
  jobDetail.append(title, company);
  appendList(jobDetail, "Fit reasons", item.fit_reasons || []);
  appendList(jobDetail, "Gap reasons", item.gap_reasons || []);
  researchButton.disabled = false;
  generateButton.disabled = false;
}

function appendCitedSection(parent, heading, section) {
  const title = document.createElement("h3");
  setText(title, heading);
  parent.append(title);
  if (!section) {
    const empty = document.createElement("p");
    setText(empty, "Not found in public sources.");
    parent.append(empty);
    return;
  }
  const text = document.createElement("p");
  setText(text, section.text);
  parent.append(text);
  appendSourceLinks(parent, section.source_urls || []);
}

function appendHiringContacts(parent, contacts) {
  const title = document.createElement("h3");
  setText(title, "Public hiring contacts");
  parent.append(title);
  const list = document.createElement("ul");
  if (!contacts.length) {
    const empty = document.createElement("li");
    setText(empty, "None recorded");
    list.append(empty);
    parent.append(list);
    return;
  }
  contacts.forEach((item) => {
    const row = document.createElement("li");
    const label = document.createElement("span");
    const email = item.email ? ` · ${item.email}` : "";
    setText(label, `${item.label}${email}: `);
    row.append(label);
    if (typeof item.url === "string" && (item.url.startsWith("https://") || item.url.startsWith("http://"))) {
      const link = document.createElement("a");
      link.href = item.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      setText(link, item.url);
      row.append(link);
    } else {
      const fallback = document.createElement("span");
      setText(fallback, item.url || "");
      row.append(fallback);
    }
    list.append(row);
  });
  parent.append(list);
}

function appendSourceLinks(parent, urls) {
  const citations = document.createElement("p");
  citations.className = "citations";
  const label = document.createElement("span");
  setText(label, "Citations: ");
  citations.append(label);
  urls.forEach((url, index) => {
    if (index > 0) {
      citations.append(document.createTextNode(", "));
    }
    if (typeof url === "string" && (url.startsWith("https://") || url.startsWith("http://"))) {
      const link = document.createElement("a");
      link.href = url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      setText(link, url);
      citations.append(link);
      return;
    }
    const fallback = document.createElement("span");
    setText(fallback, url);
    citations.append(fallback);
  });
  parent.append(citations);
}

function renderResearch(report) {
  clearNode(researchDetail);
  if (!report) {
    researchDetail.classList.add("empty");
    setText(
      researchDetail,
      "Research a company to see cited public facts, hiring channels, and missing information."
    );
    return;
  }
  researchDetail.classList.remove("empty");
  const status = document.createElement("p");
  setText(
    status,
    `Stop reason: ${report.stop_reason} · steps ${report.steps_taken} · cost USD ${report.total_cost_usd}`
  );
  researchDetail.append(status);
  appendCitedSection(researchDetail, "Summary", report.summary);
  appendCitedSection(researchDetail, "Product and market", report.product_and_market);
  appendCitedSection(researchDetail, "Engineering signals", report.engineering_signals);
  appendCitedSection(researchDetail, "Company size", report.company_size_estimate);
  appendCitedSection(researchDetail, "Funding stage", report.funding_stage);
  appendHiringContacts(researchDetail, report.public_hiring_contacts || []);
  appendList(researchDetail, "Missing information", report.missing_information || []);
  appendList(researchDetail, "Risks and questions", report.risks_and_questions || []);
}

async function researchCompany() {
  const selected = state.jobs.find((item) => jobPublicId(item.job) === state.selectedJobId);
  if (!selected) {
    return;
  }
  setText(researchDetail, "Researching the company with cited public sources...");
  const encoded = encodeURIComponent(selected.job.company_name);
  const payload = await readJson(
    await fetch(`/research/${encoded}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "fixture" }),
    })
  );
  renderResearch(payload);
}

function sourceText(packagePayload, citation) {
  const chunks = packagePayload.retrieved_chunks || [];
  const matches = chunks.filter((chunk) => chunk.source_id === citation);
  if (!matches.length) {
    return "Cited source text is not in the retrieved context.";
  }
  return matches.map((chunk) => chunk.text).join(" ");
}

function appendCitedLines(parent, heading, lines) {
  const title = document.createElement("h3");
  setText(title, heading);
  parent.append(title);
  lines.forEach((line) => {
    const block = document.createElement("div");
    block.className = "cited-line";
    const text = document.createElement("p");
    setText(text, line.text);
    const citations = document.createElement("p");
    citations.className = "citations";
    setText(citations, `Citations: ${line.citations.join(", ")}`);
    block.append(text, citations);
    line.citations.forEach((citation) => {
      const source = document.createElement("p");
      source.className = "chunk";
      setText(source, `${citation}: ${sourceText(state.selectedPackage, citation)}`);
      block.append(source);
    });
    parent.append(block);
  });
}

function renderPackage(packagePayload) {
  clearNode(packageDetail);
  if (!packagePayload) {
    packageDetail.classList.add("empty");
    setText(
      packageDetail,
      "Generate a package to review CV bullets, the cover letter, the outreach email, and FAQ answers with citations."
    );
    decisionForm.hidden = true;
    return;
  }
  packageDetail.classList.remove("empty");
  const status = document.createElement("p");
  setText(status, `Status: ${packagePayload.status}`);
  packageDetail.append(status);
  appendCitedLines(packageDetail, "CV bullets", packagePayload.cv_bullets);
  appendCitedLines(packageDetail, "Cover letter", packagePayload.cover_letter_paragraphs);
  const emailHeading = document.createElement("h3");
  setText(emailHeading, "Outreach email draft");
  const subject = document.createElement("p");
  setText(subject, `Subject: ${packagePayload.outreach_email.subject}`);
  packageDetail.append(emailHeading, subject);
  appendCitedLines(packageDetail, "Email body", packagePayload.outreach_email.body_lines);
  const faqHeading = document.createElement("h3");
  setText(faqHeading, "FAQ answers");
  packageDetail.append(faqHeading);
  packagePayload.faq_answers.forEach((item) => {
    appendCitedLines(packageDetail, item.question, [item.answer]);
  });
  decisionForm.hidden = packagePayload.status !== "pending_review";
}

async function loadRankedJobs() {
  const response = await fetch("/search/ranked?mode=hybrid&top_k=10&apply_hard_filters=true&rerank=true");
  const payload = await readJson(response);
  state.jobs = payload.results || [];
  renderJobs();
}

async function prepareJobs() {
  setText(jobsStatus, "Loading fixture jobs and extracting cards...");
  await readJson(await fetch("/ingest/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode: "fixture" }) }));
  await readJson(await fetch("/extract/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode: "fixture", ingest_first: false }) }));
  await loadRankedJobs();
}

async function generatePackage() {
  if (!state.selectedJobId) {
    return;
  }
  setText(packageDetail, "Generating a cited application package...");
  const encoded = encodeURIComponent(state.selectedJobId);
  const payload = await readJson(await fetch(`/applications/generate/${encoded}`, { method: "POST" }));
  state.selectedPackage = payload;
  renderPackage(payload);
}

async function submitDecision(decision) {
  if (!state.selectedPackage) {
    return;
  }
  const payload = await readJson(
    await fetch(`/applications/${state.selectedPackage.application_id}/decision`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision, note: decisionNote.value }),
    })
  );
  state.selectedPackage = payload;
  renderPackage(payload);
}

function renderWorkflow(payload) {
  if (!payload) {
    setText(
      workflowStatus,
      "Start the durable pipeline to ingest, rank, research, draft, and pause for approval."
    );
    return;
  }
  state.workflowRunId = payload.run_id;
  const pending = (payload.pending_approval_ids || []).length;
  setText(
    workflowStatus,
    `Run ${payload.run_id} · ${payload.status} · node ${payload.current_node} · ` +
      `${payload.llm_call_count} LLM calls · USD ${payload.total_cost_usd} · ` +
      `${pending} pending approvals · sent=${payload.sent}`
  );
}

async function startDailyPipeline() {
  setText(workflowStatus, "Starting the durable daily pipeline...");
  const payload = await readJson(
    await fetch("/workflows/daily/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "fixture", top_k: 5 }),
    })
  );
  renderWorkflow(payload);
  await loadRankedJobs();
}

async function resumeDailyPipeline() {
  if (!state.workflowRunId) {
    setText(workflowStatus, "Start a daily run before resuming.");
    return;
  }
  setText(workflowStatus, "Resuming the durable daily pipeline...");
  const encoded = encodeURIComponent(state.workflowRunId);
  const payload = await readJson(
    await fetch(`/workflows/${encoded}/resume`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    })
  );
  renderWorkflow(payload);
}

document.getElementById("prepare-jobs").addEventListener("click", () => {
  prepareJobs().catch((error) => setText(jobsStatus, error.message));
});
document.getElementById("start-daily").addEventListener("click", () => {
  startDailyPipeline().catch((error) => setText(workflowStatus, error.message));
});
document.getElementById("resume-daily").addEventListener("click", () => {
  resumeDailyPipeline().catch((error) => setText(workflowStatus, error.message));
});
document.getElementById("refresh-jobs").addEventListener("click", () => {
  loadRankedJobs().catch((error) => setText(jobsStatus, error.message));
});
researchButton.addEventListener("click", () => {
  researchCompany().catch((error) => setText(researchDetail, error.message));
});
generateButton.addEventListener("click", () => {
  generatePackage().catch((error) => setText(packageDetail, error.message));
});
decisionForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const submitter = event.submitter;
  const decision = submitter && submitter.getAttribute("data-decision");
  if (decision === "approve" || decision === "reject") {
    submitDecision(decision).catch((error) => setText(packageDetail, error.message));
  }
});

loadRankedJobs().catch((error) => setText(jobsStatus, error.message));
