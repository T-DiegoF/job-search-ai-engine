const state = {
  jobs: [],
  selectedJobId: null,
  selectedPackage: null,
  workflowRunId: null,
  multimodalJobId: null,
  interviewSessionId: null,
  interviewQuestionCount: 0,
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
const multimodalStatus = document.getElementById("multimodal-status");
const interviewDetail = document.getElementById("interview-detail");
const opsStatus = document.getElementById("ops-status");
const startInterviewButton = document.getElementById("start-interview");
const finishInterviewButton = document.getElementById("finish-interview");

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

async function ingestFixture(fixturePath) {
  setText(multimodalStatus, `Ingesting ${fixturePath}...`);
  const payload = await readJson(
    await fetch("/multimodal/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ fixture_path: fixturePath, vision_detail: "low" }),
    })
  );
  state.multimodalJobId = payload.job_posting_id;
  startInterviewButton.disabled = false;
  setText(
    multimodalStatus,
    `${payload.job.title} at ${payload.job.company_name} · ${payload.extraction_mode} · ` +
      `filters ${payload.filter_result.passed ? "passed" : "rejected"} · ` +
      `cost ${Number(payload.estimated_cost_usd).toFixed(10)}`
  );
}

async function startInterview() {
  if (!state.multimodalJobId) {
    setText(multimodalStatus, "Ingest a sample posting before starting the interview.");
    return;
  }
  const started = await readJson(
    await fetch("/interviews/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job_id: state.multimodalJobId, include_audio: true }),
    })
  );
  state.interviewSessionId = started.session_id;
  state.interviewQuestionCount = 0;
  finishInterviewButton.disabled = false;
  const answers = [
    "I owned the NestJS wallet API and sustained 12000 TPS with 40ms p99.",
    "I used Python, Django, PostgreSQL, and later NestJS services in production.",
    "The settlement pipeline processed 3.2 million events per day on SQS.",
    "I would keep ledger journals consistent in PostgreSQL and fan out work on queues.",
    "I added a Redis rate limiter after a payroll spike.",
  ];
  const lines = [`Session ${started.session_id}`, `Q1: ${started.question}`];
  for (const answer of answers) {
    const turn = await readJson(
      await fetch(`/interviews/${started.session_id}/turn`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ transcript: answer, include_audio: true }),
      })
    );
    state.interviewQuestionCount += 1;
    lines.push(`A${state.interviewQuestionCount}: ${turn.transcript}`);
    lines.push(
      `Latency ms STT/LLM/TTS/total: ${turn.latency.stt_latency_ms}/` +
        `${turn.latency.llm_latency_ms}/${turn.latency.tts_latency_ms}/` +
        `${turn.latency.total_turn_latency_ms} · cost ${turn.latency.cumulative_cost_usd}`
    );
    lines.push(`Interviewer: ${turn.interviewer_text}`);
    if (turn.done) {
      break;
    }
  }
  interviewDetail.classList.remove("empty");
  setText(interviewDetail, lines.join("\n"));
}

async function finishInterview() {
  if (!state.interviewSessionId) {
    setText(interviewDetail, "Start an interview before requesting feedback.");
    return;
  }
  const feedback = await readJson(
    await fetch(`/interviews/${state.interviewSessionId}/finish`, { method: "POST" })
  );
  interviewDetail.classList.remove("empty");
  setText(
    interviewDetail,
    `Score ${feedback.overall_score} · ${feedback.hiring_signal}\n` +
      `${feedback.summary}\nStrengths: ${feedback.strengths.join("; ")}\n` +
      `Gaps: ${feedback.gaps_to_address.join("; ")}`
  );
}

document.getElementById("ingest-pdf").addEventListener("click", () => {
  ingestFixture("job_posting.pdf").catch((error) => setText(multimodalStatus, error.message));
});
document.getElementById("ingest-png").addEventListener("click", () => {
  ingestFixture("job_posting.png").catch((error) => setText(multimodalStatus, error.message));
});
startInterviewButton.addEventListener("click", () => {
  startInterview().catch((error) => setText(interviewDetail, error.message));
});
finishInterviewButton.addEventListener("click", () => {
  finishInterview().catch((error) => setText(interviewDetail, error.message));
});

async function refreshOpsDashboard() {
  const dashboard = await readJson(await fetch("/ops/dashboard"));
  setText(document.getElementById("ops-cost"), `$${dashboard.cost_per_application_usd}`);
  setText(document.getElementById("ops-latency"), `${dashboard.p95_latency_ms.toFixed(1)} ms`);
  setText(document.getElementById("ops-cache"), `${(dashboard.cache_hit_rate * 100).toFixed(1)}%`);
  setText(
    document.getElementById("ops-eval"),
    dashboard.eval_health.healthy ? "healthy" : "pending soak"
  );
  setText(document.getElementById("ops-alerts"), String(dashboard.active_alerts.length));
  setText(
    opsStatus,
    `Applications ${dashboard.applications_generated} · cache savings $${dashboard.cache_savings_usd}`
  );
}

async function runSoak() {
  setText(opsStatus, "Running the 14-day unattended soak…");
  const report = await readJson(
    await fetch("/ops/soak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ days: 14 }),
    })
  );
  await refreshOpsDashboard();
  setText(
    opsStatus,
    `Soak ${report.days_succeeded}/${report.days_requested} · cost/app $${report.cost_per_application_usd}`
  );
}

document.getElementById("refresh-ops").addEventListener("click", () => {
  refreshOpsDashboard().catch((error) => setText(opsStatus, error.message));
});
document.getElementById("run-soak").addEventListener("click", () => {
  runSoak().catch((error) => setText(opsStatus, error.message));
});

loadRankedJobs().catch((error) => setText(jobsStatus, error.message));
refreshOpsDashboard().catch((error) => setText(opsStatus, error.message));
