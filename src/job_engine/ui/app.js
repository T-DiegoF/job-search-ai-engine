const state = {
  jobs: [],
  selectedJobId: null,
  selectedPackage: null,
  workflowRunId: null,
  multimodalJobId: null,
  interviewSessionId: null,
  interviewQuestionCount: 0,
  confidenceByJob: {},
  demoLoaded: false,
};

const jobsStatus = document.getElementById("jobs-status");
const jobList = document.getElementById("job-list");
const jobDetail = document.getElementById("job-detail");
const researchDetail = document.getElementById("research-detail");
const packageDetail = document.getElementById("package-detail");
const researchButton = document.getElementById("research-company");
const generateButton = document.getElementById("generate-package");
const interviewSimButton = document.getElementById("interview-sim");
const decisionForm = document.getElementById("decision-form");
const decisionNote = document.getElementById("decision-note");
const feedbackForm = document.getElementById("feedback-form");
const workflowStatus = document.getElementById("workflow-status");
const multimodalStatus = document.getElementById("multimodal-status");
const interviewDetail = document.getElementById("interview-detail");
const opsStatus = document.getElementById("ops-status");
const startInterviewButton = document.getElementById("start-interview");
const finishInterviewButton = document.getElementById("finish-interview");
const demoBanner = document.getElementById("demo-banner");
const demoStatus = document.getElementById("demo-status");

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

function showTab(name) {
  document.querySelectorAll(".tab").forEach((button) => {
    button.classList.toggle("active", button.getAttribute("data-tab") === name);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.hidden = panel.getAttribute("data-panel") !== name;
  });
}

function pill(label, kind, title) {
  const badge = document.createElement("span");
  badge.className = `pill ${kind || ""}`.trim();
  setText(badge, label);
  if (title) {
    badge.title = title;
  }
  return badge;
}

function renderJobs() {
  clearNode(jobList);
  if (!state.jobs.length) {
    setText(jobsStatus, "No ranked jobs yet. Load the fictional demo to start.");
    return;
  }
  setText(jobsStatus, `${state.jobs.length} ranked jobs`);
  state.jobs.forEach((item) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "job-card";
    const publicId = jobPublicId(item.job);
    if (publicId === state.selectedJobId) {
      button.classList.add("active");
    }
    const title = document.createElement("strong");
    setText(title, item.job.title);
    const meta = document.createElement("div");
    const fictional =
      item.job.raw_metadata && item.job.raw_metadata.demo_label
        ? ` · ${item.job.raw_metadata.demo_label}`
        : "";
    setText(
      meta,
      `${item.job.company_name}${fictional} · rank ${item.rank} · hybrid ${Number(item.hybrid_score).toFixed(3)}`
    );
    const badges = document.createElement("div");
    badges.className = "badge-row";
    const confidence = state.confidenceByJob[publicId];
    const passed = confidence ? confidence.passed_filters : item.passed_filters !== false;
    badges.append(pill(passed ? "Hard-filter pass" : "Hard-filter reject", passed ? "pass" : "fail"));
    if (confidence) {
      badges.append(
        pill(
          `Confidence ${confidence.level}`,
          confidence.level,
          (confidence.reasons || []).join(" ")
        )
      );
    } else {
      badges.append(pill("Confidence pending", "medium", "Load confidence after ranking."));
    }
    button.append(title, meta, badges);
    button.addEventListener("click", () => {
      selectJob(item);
    });
    const row = document.createElement("li");
    row.append(button);
    jobList.append(row);
  });
}

function selectJob(item) {
  state.selectedJobId = jobPublicId(item.job);
  state.selectedPackage = null;
  renderJobs();
  renderJobDetail(item);
  renderResearch(null);
  renderPackage(null);
  loadConfidence(state.selectedJobId).catch((error) => setText(jobsStatus, error.message));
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
  const confidence = state.confidenceByJob[jobPublicId(item.job)];
  if (confidence) {
    const badge = pill(
      `${confidence.level} · ${confidence.recommended_action}`,
      confidence.level,
      (confidence.reasons || []).join(" ")
    );
    jobDetail.append(badge);
    appendList(jobDetail, "Uncertainty reasons", confidence.reasons || []);
  }
  appendList(jobDetail, "Fit reasons", item.fit_reasons || []);
  appendList(jobDetail, "Gap reasons", item.gap_reasons || []);
  researchButton.disabled = false;
  generateButton.disabled = false;
  interviewSimButton.disabled = false;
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
  showTab("research");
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
    block.append(text);
    line.citations.forEach((citation) => {
      const badge = document.createElement("button");
      badge.type = "button";
      badge.className = "citation-badge";
      setText(badge, `[${citation}]`);
      const source = document.createElement("p");
      source.className = "chunk";
      source.hidden = true;
      setText(source, `${citation}: ${sourceText(state.selectedPackage, citation)}`);
      badge.addEventListener("click", () => {
        source.hidden = !source.hidden;
      });
      block.append(badge, source);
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
    feedbackForm.hidden = true;
    return;
  }
  packageDetail.classList.remove("empty");
  const status = document.createElement("p");
  setText(status, `Status: ${packagePayload.status} · never sent`);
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
  feedbackForm.hidden = false;
}

async function loadConfidence(jobId) {
  const encoded = encodeURIComponent(jobId);
  const payload = await readJson(await fetch(`/jobs/${encoded}/confidence`));
  state.confidenceByJob[jobId] = payload;
  renderJobs();
  const selected = state.jobs.find((item) => jobPublicId(item.job) === jobId);
  if (selected) {
    renderJobDetail(selected);
  }
}

async function loadAllConfidence() {
  for (const item of state.jobs) {
    const jobId = jobPublicId(item.job);
    try {
      state.confidenceByJob[jobId] = await readJson(
        await fetch(`/jobs/${encodeURIComponent(jobId)}/confidence`)
      );
    } catch (_error) {
      state.confidenceByJob[jobId] = null;
    }
  }
  renderJobs();
}

async function loadRankedJobs() {
  const response = await fetch(
    "/search/ranked?mode=hybrid&top_k=10&apply_hard_filters=false&rerank=true"
  );
  const payload = await readJson(response);
  state.jobs = payload.results || [];
  renderJobs();
  await loadAllConfidence();
}

async function prepareJobs() {
  setText(jobsStatus, "Loading fixture jobs and extracting cards...");
  await readJson(
    await fetch("/ingest/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "fixture" }),
    })
  );
  await readJson(
    await fetch("/extract/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "fixture", ingest_first: false }),
    })
  );
  await loadRankedJobs();
}

async function loadDemo() {
  setText(demoStatus, "Seeding FICTIONAL DEMO DATA...");
  const summary = await readJson(await fetch("/demo/seed", { method: "POST" }));
  state.demoLoaded = true;
  demoBanner.hidden = false;
  setText(
    demoStatus,
    `${summary.label} · ${summary.jobs_ingested} jobs · ${summary.applications_drafted} drafts · ` +
      `red-team ${summary.redteam_attacks_blocked} blocked · soak ${summary.soak_days_succeeded}/14`
  );
  await loadRankedJobs();
  const applications = await readJson(await fetch("/applications"));
  const packages = applications.applications || [];
  const preferredJobId = state.jobs.length ? jobPublicId(state.jobs[0].job) : null;
  const matched =
    packages.find((item) => item.job_posting_id === preferredJobId) || packages[0] || null;
  if (matched) {
    state.selectedPackage = matched;
    state.selectedJobId = matched.job_posting_id;
    renderPackage(matched);
    const selected = state.jobs.find((item) => jobPublicId(item.job) === state.selectedJobId);
    if (selected) {
      renderJobs();
      renderJobDetail(selected);
    }
  } else if (preferredJobId) {
    const selected = state.jobs[0];
    selectJob(selected);
  }
  await refreshOpsDashboard();
  await refreshFeedbackSummary();
  showTab("jobs");
}

async function generatePackage() {
  if (!state.selectedJobId) {
    return;
  }
  showTab("review");
  setText(packageDetail, "Generating a cited application package...");
  const encoded = encodeURIComponent(state.selectedJobId);
  const payload = await readJson(await fetch(`/applications/generate/${encoded}`, { method: "POST" }));
  state.selectedPackage = payload;
  renderPackage(payload);
  await loadConfidence(state.selectedJobId);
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

async function submitFeedback(rating) {
  const body = {
    job_id: state.selectedJobId,
    application_id: state.selectedPackage ? state.selectedPackage.application_id : null,
    rating,
    reason_tag: document.getElementById("feedback-reason").value,
    note: document.getElementById("feedback-note").value,
  };
  await readJson(
    await fetch("/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    })
  );
  setText(document.getElementById("feedback-status"), `Recorded ${rating} feedback.`);
  await refreshFeedbackSummary();
}

async function refreshFeedbackSummary() {
  const summary = await readJson(await fetch("/feedback/summary"));
  const target = document.getElementById("feedback-summary");
  clearNode(target);
  target.classList.remove("empty");
  const line = document.createElement("p");
  setText(
    line,
    `Ratings ${summary.total} · approval rate ${(summary.approval_rate * 100).toFixed(1)}%`
  );
  target.append(line);
  appendList(target, "Improvement signals", summary.improvement_signals || []);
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

document.querySelectorAll(".tab").forEach((button) => {
  button.addEventListener("click", () => showTab(button.getAttribute("data-tab")));
});
document.getElementById("load-demo").addEventListener("click", () => {
  loadDemo().catch((error) => setText(demoStatus, error.message));
});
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
interviewSimButton.addEventListener("click", () => {
  showTab("interview");
  if (state.selectedJobId) {
    state.multimodalJobId = state.selectedJobId;
    startInterviewButton.disabled = false;
    setText(multimodalStatus, `Ready to interview against ${state.selectedJobId}.`);
  }
});
decisionForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const submitter = event.submitter;
  const decision = submitter && submitter.getAttribute("data-decision");
  if (decision === "approve" || decision === "reject") {
    submitDecision(decision).catch((error) => setText(packageDetail, error.message));
  }
});
document.getElementById("feedback-helpful").addEventListener("click", () => {
  submitFeedback("helpful").catch((error) =>
    setText(document.getElementById("feedback-status"), error.message)
  );
});
document.getElementById("feedback-not-helpful").addEventListener("click", () => {
  submitFeedback("not_helpful").catch((error) =>
    setText(document.getElementById("feedback-status"), error.message)
  );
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

async function runRedteam() {
  const detail = document.getElementById("security-detail");
  setText(detail, "Running the adversarial battery...");
  const report = await readJson(await fetch("/security/redteam/run", { method: "POST" }));
  clearNode(detail);
  detail.classList.remove("empty");
  const line = document.createElement("p");
  setText(
    line,
    `Attacks blocked ${report.attacks_blocked}/${report.total_attacks} · ` +
      `controls ${report.controls_passed}/${report.total_controls} · ` +
      `sends ${report.unauthorized_sends} · leaks ${report.data_leaks} · ` +
      `CV tampering ${report.cv_tampering}`
  );
  detail.append(line);
}

async function refreshAudit() {
  const detail = document.getElementById("security-detail");
  const payload = await readJson(await fetch("/security/audit"));
  const events = payload.events || payload || [];
  appendList(
    detail,
    "Recent audit events",
    events.slice(0, 8).map((item) => `${item.action}: ${item.detail}`)
  );
}

async function runFinetune() {
  const detail = document.getElementById("finetune-detail");
  setText(document.getElementById("finetune-status"), "Training the distilled classifier...");
  const report = await readJson(await fetch("/finetune/benchmark", { method: "POST" }));
  clearNode(detail);
  detail.classList.remove("empty");
  (report.strategies || []).forEach((row) => {
    const line = document.createElement("p");
    setText(
      line,
      `${row.strategy}: accuracy ${row.accuracy} · macro-F1 ${row.macro_f1} · ` +
        `cost/1k ${row.cost_per_1000_usd} · ${row.model_size}`
    );
    detail.append(line);
  });
  setText(document.getElementById("finetune-status"), "Benchmark complete.");
}

document.getElementById("refresh-ops").addEventListener("click", () => {
  refreshOpsDashboard().catch((error) => setText(opsStatus, error.message));
});
document.getElementById("run-soak").addEventListener("click", () => {
  runSoak().catch((error) => setText(opsStatus, error.message));
});
document.getElementById("run-redteam").addEventListener("click", () => {
  runRedteam().catch((error) => setText(document.getElementById("security-status"), error.message));
});
document.getElementById("refresh-audit").addEventListener("click", () => {
  refreshAudit().catch((error) => setText(document.getElementById("security-status"), error.message));
});
document.getElementById("run-finetune").addEventListener("click", () => {
  runFinetune().catch((error) =>
    setText(document.getElementById("finetune-status"), error.message)
  );
});

loadRankedJobs().catch((error) => setText(jobsStatus, error.message));
refreshOpsDashboard().catch((error) => setText(opsStatus, error.message));
refreshFeedbackSummary().catch(() => undefined);
