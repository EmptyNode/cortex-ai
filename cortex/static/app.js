const $ = (id) => document.getElementById(id);

const savedTheme = localStorage.getItem("cortex-theme") || "dark";
document.documentElement.setAttribute("data-theme", savedTheme);
$("theme-toggle").textContent = savedTheme === "dark" ? "Light mode" : "Dark mode";

$("theme-toggle").addEventListener("click", () => {
  const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("cortex-theme", next);
  $("theme-toggle").textContent = next === "dark" ? "Light mode" : "Dark mode";
});

async function api(path, options = {}) {
  const apiKey = localStorage.getItem("cortex-api-key") || "";
  const headers = {
    ...(options.body ? { "Content-Type": "application/json" } : {}),
    ...(apiKey ? { "X-API-Key": apiKey } : {}),
  };
  const res = await fetch(path, {
    headers,
    ...options,
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || data.detail || `Request failed (${res.status})`);
  return data;
}

$("save-key-btn")?.addEventListener("click", () => {
  localStorage.setItem("cortex-api-key", $("api-key-input").value.trim());
  refresh().catch((err) => {
    $("health-pill").textContent = err.message;
    $("health-pill").className = "pill warn";
  });
});

async function refresh() {
  const health = await api("/health");
  const modelLabel = health.llm_enabled
    ? `${health.llm_provider || "llm"}${health.llm_model ? ` (${health.llm_model})` : ""}`
    : "offline";
  $("health-pill").textContent = `${health.store_mode} · ${modelLabel}`;
  $("health-pill").className = "pill ok";
  $("auth-bar").hidden = !health.auth_required;

  const [stats, sources, history] = await Promise.all([
    api("/stats"),
    api("/documents"),
    api("/history?limit=10"),
  ]);
  $("stat-sources").textContent = stats.index?.sources ?? 0;
  $("stat-chunks").textContent = stats.index?.chunks ?? 0;
  $("stat-queries").textContent = stats.history?.total_queries ?? 0;
  $("stat-hit").textContent = `${Math.round((stats.cache?.hit_rate ?? 0) * 100)}%`;

  const sl = $("sources-list");
  sl.innerHTML = "";
  if (!sources.length) {
    sl.innerHTML = '<p class="muted">No documents indexed yet.</p>';
  } else {
    for (const s of sources) {
      const div = document.createElement("div");
      div.className = "source-item";
      const info = document.createElement("span");
      info.innerHTML = `<strong>${s.source}</strong> <span class="muted">(${s.chunks} chunks)</span>`;
      const btn = document.createElement("button");
      btn.className = "danger";
      btn.textContent = "Delete";
      btn.onclick = async () => {
        await api(`/documents/${encodeURIComponent(s.source)}`, { method: "DELETE" });
        refresh();
      };
      div.append(info, btn);
      sl.appendChild(div);
    }
  }

  const hl = $("history-list");
  hl.innerHTML = "";
  if (!history.length) {
    hl.innerHTML = '<p class="muted">No queries yet.</p>';
  } else {
    for (const item of history) {
      const div = document.createElement("div");
      div.className = "history-item";
      const q = document.createElement("div");
      q.innerHTML = `<strong>${item.question}</strong> <span class="pill">${item.mode}</span> <span class="muted">${item.latency_ms}ms</span>`;
      const row = document.createElement("div");
      row.className = "row";
      for (const rating of ["up", "down"]) {
        const b = document.createElement("button");
        b.className = item.feedback?.rating === rating ? "" : "ghost";
        b.textContent = rating === "up" ? "Helpful" : "Needs work";
        b.onclick = async () => {
          await api(`/history/${item.id}/feedback`, { method: "POST", body: { rating } });
          refresh();
        };
        row.appendChild(b);
      }
      div.append(q, row);
      hl.appendChild(div);
    }
  }
}

$("ingest-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  await api("/documents", {
    method: "POST",
    body: {
      source: $("doc-source").value,
      strategy: $("doc-strategy").value,
      text: $("doc-text").value,
    },
  });
  $("doc-text").value = "";
  refresh();
});

$("seed-btn").addEventListener("click", async () => {
  await api("/demo/seed", { method: "POST" });
  refresh();
});

$("clear-btn").addEventListener("click", async () => {
  await api("/documents/clear", { method: "POST" });
  refresh();
});

$("query-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const data = await api("/query", {
    method: "POST",
    body: {
      question: $("question").value,
      top_k: Number($("opt-topk").value) || 4,
      hybrid: $("opt-hybrid").checked,
      mmr: $("opt-mmr").checked,
      trace: $("opt-trace").checked,
    },
  });
  $("answer-section").hidden = false;
  $("answer-mode").textContent = data.mode;
  $("answer-mode").className = data.mode === "abstain" ? "pill warn" : "pill ok";
  $("answer-meta").textContent = `${data.cached ? "cached · " : ""}${data.latency_ms}ms · conf ${data.confidence ?? 0}`;
  $("confidence-bar").style.width = `${Math.round((data.confidence ?? 0) * 100)}%`;
  $("answer-text").textContent = data.answer;

  const wb = $("warnings-box");
  wb.innerHTML = "";
  for (const w of data.warnings || []) {
    const p = document.createElement("p");
    p.className = "pill warn";
    p.textContent = w;
    wb.appendChild(p);
  }

  const fb = $("followups-box");
  fb.innerHTML = "";
  for (const fq of data.followups || []) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip";
    btn.textContent = fq;
    btn.onclick = () => { $("question").value = fq; };
    fb.appendChild(btn);
  }

  $("export-links").innerHTML =
    `<a class="btn-link ghost" href="/export/${data.query_id}?format=markdown">Export MD</a>` +
    `<a class="btn-link ghost" href="/export/${data.query_id}?format=json">Export JSON</a>`;

  const cb = $("citations-box");
  cb.innerHTML = "";
  for (const c of data.citations || []) {
    const card = document.createElement("div");
    card.className = "citation-card";
    card.innerHTML = `<strong>${c.source}</strong> ${c.section ? `<span class="pill">${c.section}</span>` : ""} <span class="muted">score ${c.score}</span><p class="muted" style="margin-top:4px;">${c.snippet || c.text}</p>`;
    cb.appendChild(card);
  }

  const tb = $("trace-box");
  if (data.trace?.length) {
    tb.hidden = false;
    tb.textContent = JSON.stringify(data.trace, null, 2);
  } else {
    tb.hidden = true;
  }
  refresh();
});

$("eval-btn").addEventListener("click", async () => {
  const report = await api("/eval/synthetic", { method: "POST" });
  $("answer-section").hidden = false;
  $("answer-mode").textContent = "eval";
  $("answer-meta").textContent = `MRR ${report.mrr} · Hit ${report.hit_rate} · Abstain ${report.abstain_accuracy}`;
  $("answer-text").textContent = JSON.stringify(report, null, 2);
});

refresh().catch((err) => {
  $("health-pill").textContent = err.message;
  $("health-pill").className = "pill warn";
});
