// CodeGraph web UI. Repository and model text is untrusted: it is only ever inserted with
// textContent / DOM nodes, never innerHTML.
"use strict";

const state = {
  projects: [],
  selected: localStorage.getItem("cg.selected") || null,
  source: "path",
  tab: "ask",
  models: [],
  evidence: [],
  pollTimer: null,
  preview: null,
  lastGeneration: {},
};

// ---- helpers ----------------------------------------------------------------------------------
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}
const $ = (sel) => document.querySelector(sel);
function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); return node; }
// Node.append() turns null into the text "null": skip empty values instead.
function put(node, ...kids) {
  for (const k of kids.flat()) if (k !== null && k !== undefined && k !== false) node.append(k);
  return node;
}

async function api(path, { method = "GET", body } = {}) {
  const opts = { method, headers: {} };
  if (method !== "GET") opts.headers["X-CodeGraph-UI"] = "1";
  if (body !== undefined) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
  const res = await fetch(path, opts);
  if (res.status === 204) return null;
  let data = null;
  try { data = await res.json(); } catch { /* non-JSON */ }
  if (!res.ok) {
    let detail = data && data.detail;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
    throw new Error(detail || `${res.status} ${res.statusText}`);
  }
  return data;
}

let toastTimer = null;
function toast(msg, isErr = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast" + (isErr ? " err" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add("hidden"), 4000);
}

const BUSY = new Set(["queued", "cloning", "updating", "indexing", "embedding"]);
function statusPill(p) {
  if (BUSY.has(p.status)) return el("span", { class: "pill busy" }, el("span", { class: "spinner" }), p.status);
  if (p.status === "ready") return el("span", { class: "pill ready", text: "ready" });
  if (p.status === "error") return el("span", { class: "pill error", text: "error" });
  return el("span", { class: "pill neutral", text: p.status });
}
function ago(ts) {
  if (!ts) return "never";
  const s = Math.round(Date.now() / 1000 - ts);
  if (s < 60) return `${s}s ago`;
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return new Date(ts * 1000).toLocaleDateString();
}
const fmt = (n) => (typeof n === "number" ? n.toLocaleString() : n);
const current = () => state.projects.find((p) => p.id === state.selected) || null;

// ---- projects ---------------------------------------------------------------------------------
async function loadProjects() {
  try { state.projects = await api("/api/projects"); } catch (e) { toast(e.message, true); return; }
  if (state.selected && !current()) state.selected = null;
  renderProjects();
  renderProjectView();
  schedulePoll();
}

function schedulePoll() {
  clearTimeout(state.pollTimer);
  if (state.projects.some((p) => BUSY.has(p.status))) state.pollTimer = setTimeout(loadProjects, 1500);
}

function renderProjects() {
  const list = clear($("#project-list"));
  $("#no-projects").classList.toggle("hidden", state.projects.length > 0);
  for (const p of state.projects) {
    const isErr = p.status === "error";
    const actions = el("div", { class: "pi-actions" },
      el("button", { type: "button", class: "btn small", disabled: BUSY.has(p.status), text: "Re-index",
        onclick: (ev) => { ev.stopPropagation(); reindex(p.id); } }),
      el("button", { type: "button", class: "btn small danger", disabled: BUSY.has(p.status), text: "Remove",
        onclick: (ev) => { ev.stopPropagation(); removeProject(p); } }));
    list.append(el("li", { class: "project-item" + (p.id === state.selected ? " selected" : ""), onclick: () => select(p.id) },
      el("div", { class: "pi-top" }, el("span", { class: "pi-name", text: p.name, title: p.name }), statusPill(p)),
      el("div", { class: "pi-loc", title: p.location },
        (p.source_type === "git" ? "Git · " : "Folder · ") + p.location + (p.branch ? ` @ ${p.branch}` : "")),
      p.message ? el("div", { class: "pi-msg" + (isErr ? " err" : ""), text: p.message }) : null,
      actions));
  }
}

function select(id) {
  state.preview = null;
  state.selected = id;
  localStorage.setItem("cg.selected", id);
  clear($("#ask-result"));
  renderProjects();
  renderProjectView(true);
}

async function reindex(id) {
  try { await api(`/api/projects/${id}/reindex`, { method: "POST" }); toast("Re-indexing started"); }
  catch (e) { toast(e.message, true); }
  loadProjects();
}

async function removeProject(p) {
  const what = p.source_type === "git" ? "its index and local clone" : "its index (your folder is not touched)";
  if (!confirm(`Remove "${p.name}"? This deletes ${what}.`)) return;
  try { await api(`/api/projects/${p.id}`, { method: "DELETE" }); toast("Project removed"); }
  catch (e) { toast(e.message, true); }
  if (state.selected === p.id) { state.selected = null; localStorage.removeItem("cg.selected"); }
  loadProjects();
}

// ---- add form ---------------------------------------------------------------------------------
function setSource(src) {
  state.source = src;
  document.querySelectorAll(".seg").forEach((b) => b.classList.toggle("active", b.dataset.source === src));
  document.querySelectorAll(".source-path").forEach((n) => n.classList.toggle("hidden", src !== "path"));
  document.querySelectorAll(".source-git").forEach((n) => n.classList.toggle("hidden", src !== "git"));
  $("#add-submit").textContent = src === "path" ? "Preview files" : "Add and index";
}

async function addProject(ev) {
  ev.preventDefault();
  const err = $("#add-error");
  err.classList.add("hidden");
  const btn = $("#add-submit");
  btn.disabled = true;
  try {
    if (state.source === "path") {
      state.preview = await api("/api/preview", { method: "POST", body: { path: $("#add-path").value } });
      renderPreview();
      renderProjectView();
    } else {
      await createProject({ source_type: "git", url: $("#add-url").value, branch: $("#add-branch").value || null });
    }
  } catch (e) {
    err.textContent = e.message;
    err.classList.remove("hidden");
  } finally {
    btn.disabled = false;
  }
}

async function createProject(source) {
  const body = { ...source, name: $("#add-name").value || null, embed: $("#add-embed").checked };
  const p = await api("/api/projects", { method: "POST", body });
  ["#add-path", "#add-url", "#add-branch", "#add-name"].forEach((s) => ($(s).value = ""));
  toast(source.source_type === "git" ? "Cloning and indexing…" : "Indexing…");
  state.preview = null;
  state.selected = p.id;
  localStorage.setItem("cg.selected", p.id);
  await loadProjects();
}

// ---- preview: what a local folder would add to the index, before anything is stored ------------
const plural = (n, word) => `${fmt(n)} ${word}${n === 1 ? "" : "s"}`;

function renderPreview() {
  const pv = state.preview;
  const box = clear($("#preview"));
  const boxes = new Map();  // folder path -> checkbox
  const parentOf = (path) => (path.includes("/") ? path.split("/")[0] : null);
  const unticked = () => pv.folders.map((f) => f.path).filter((p) => !boxes.get(p).checked);
  const confirmBtn = el("button", { type: "button", class: "btn primary" });
  const error = el("p", { class: "form-error hidden", role: "alert" });

  // A parent stays ticked while any of its files are kept: unticking it excludes the whole folder.
  const excluded = () => unticked().filter((p) => !unticked().includes(parentOf(p)));
  const update = () => {
    const out = new Set(excluded());
    const left = pv.total - pv.folders.filter((f) => out.has(f.path)).reduce((sum, f) => sum + f.files, 0);
    confirmBtn.textContent = left ? `Index ${plural(left, "file")}` : "Nothing to index";
    confirmBtn.disabled = !left;
  };
  const row = (f) => {
    const parent = parentOf(f.path);
    const cb = el("input", { type: "checkbox", checked: true });
    cb.addEventListener("change", () => {
      if (!parent) for (const [p, c] of boxes) if (parentOf(p) === f.path) c.checked = cb.checked;
      if (parent && cb.checked) boxes.get(parent).checked = true;
      update();
    });
    boxes.set(f.path, cb);
    return el("label", { class: "pf-row" + (parent ? " child" : "") }, cb,
      el("span", { class: "mono", text: (parent ? f.path.slice(parent.length + 1) : f.path) + "/" }),
      el("span", { class: "muted", text: plural(f.files, "file") }));
  };

  confirmBtn.addEventListener("click", async () => {
    confirmBtn.disabled = true;
    error.classList.add("hidden");
    try { await createProject({ source_type: "path", path: pv.path, exclude: excluded() }); }
    catch (e) { error.textContent = e.message; error.classList.remove("hidden"); update(); }
  });
  const cancel = el("button", { type: "button", class: "btn", text: "Cancel",
    onclick: () => { state.preview = null; renderProjectView(); } });

  put(box,
    el("h1", { text: "Choose what to index" }),
    el("p", { class: "mono muted", text: pv.path }),
    el("p", { text: "Nothing has been indexed yet. Untick any folder you want to leave out." }),
    pv.gitignore_applied ? null : el("p", { class: "form-error",
      text: "Git is unavailable, so .gitignore was not applied. Check the folders below carefully." }),
    el("div", { class: "card" },
      el("h2", { text: `Will be indexed: ${plural(pv.total, "Python file")}` }),
      pv.top_level_files ? el("div", { class: "pf-row" }, el("span", { class: "pf-fixed", text: "✓" }),
        el("span", { text: "Files directly in the project folder" }),
        el("span", { class: "muted", text: plural(pv.top_level_files, "file") })) : null,
      pv.folders.map(row),
      pv.total ? null : el("p", { class: "muted", text: "No Python files left to index in this folder." })),
    el("div", { class: "card" },
      el("h2", { text: "Skipped" }),
      pv.ignored.map((f) => el("div", { class: "pf-row" }, el("span", { class: "pf-fixed", text: "–" }),
        el("span", { class: "mono", text: f.path }),
        el("span", { class: "muted", text: `${plural(f.files, "Python file")} · in .gitignore` }))),
      pv.skipped_dirs.length ? el("p", { class: "muted small", text: "Never opened: "
        + pv.skipped_dirs.slice(0, 12).map((d) => d + "/").join(", ")
        + (pv.skipped_dirs.length > 12 ? ` and ${pv.skipped_dirs.length - 12} more` : "") }) : null,
      el("p", { class: "muted small", text: "CodeGraph only reads .py files, so .env files, logs and data files are never opened." })),
    el("div", { class: "pf-actions" }, confirmBtn, cancel), error);
  update();
}

// ---- project view -----------------------------------------------------------------------------
function renderProjectView(force = false) {
  const p = current();
  $("#preview").classList.toggle("hidden", !state.preview);
  $("#welcome").classList.toggle("hidden", !!p || !!state.preview);
  $("#project-view").classList.toggle("hidden", !p || !!state.preview);
  if (!p) return;
  $("#pv-name").textContent = p.name;
  const meta = clear($("#pv-meta"));
  put(meta,
    el("span", {}, p.source_type === "git" ? "Git repository" : "Local folder"),
    el("span", { class: "mono", title: p.location, text: p.location }),
    p.branch ? el("span", {}, "branch ", el("code", { text: p.branch })) : null,
    p.commit ? el("span", {}, "commit ", el("code", { text: p.commit })) : null,
    el("span", {}, "indexed " + ago(p.indexed_at)),
    p.stats && p.stats.symbols ? el("span", {}, `${fmt(p.stats.files)} files · ${fmt(p.stats.symbols)} symbols`) : null,
    p.exclude && p.exclude.length ? el("span", { title: p.exclude.join("\n"), text: `${plural(p.exclude.length, "folder")} left out` }) : null);
  $("#pv-reindex").disabled = BUSY.has(p.status);

  const st = $("#pv-status");
  if (BUSY.has(p.status) || p.status === "error") {
    put(clear(st), BUSY.has(p.status) ? el("span", { class: "spinner" }) : null,
      el("span", { text: `${p.status}${p.message ? ": " + p.message : ""}` }));
    st.className = "pv-status" + (p.status === "error" ? " err" : "");
  } else st.className = "pv-status hidden";

  const usable = p.generation > 0;
  document.querySelectorAll(".panel button[type=submit]").forEach((b) => (b.disabled = !usable));
  const changed = state.lastGeneration[p.id] !== p.generation;
  if (usable && (force || changed)) {
    state.lastGeneration[p.id] = p.generation;
    renderExamples(p);
    if (state.tab === "overview") loadOverview();
    if (state.tab === "security") loadFindings();
    if (force) { clear($("#explore-results")); resetDetail(); }
  }
}

function switchTab(tab) {
  state.tab = tab;
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === tab));
  document.querySelectorAll(".panel").forEach((pn) => pn.classList.toggle("hidden", pn.dataset.panel !== tab));
  const p = current();
  if (!p || !p.generation) return;
  if (tab === "overview") loadOverview();
  if (tab === "security") loadFindings();
}

// ---- ask --------------------------------------------------------------------------------------
async function loadModels() {
  try { state.models = await api("/api/models"); } catch { state.models = [{ id: "none", label: "No model" }]; }
  const sel = clear($("#ask-model"));
  for (const m of state.models) sel.append(el("option", { value: m.id, text: m.label }));
  const saved = localStorage.getItem("cg.model");
  if (saved && state.models.some((m) => m.id === saved)) sel.value = saved;
}

async function renderExamples(p) {
  const box = clear($("#ask-examples"));
  let name = null;
  try {
    const hits = await api(`/api/projects/${p.id}/search?q=${encodeURIComponent("main client handler request parse")}&k=8`);
    const fn = hits.find((h) => h.kind === "function" || h.kind === "method");
    if (fn) name = fn.qname.split(".").slice(-2).join(".");
  } catch { /* examples are optional */ }
  const examples = name
    ? [`Who calls ${name}?`, `What breaks if I change ${name}?`, `What does ${name} call?`, "How is configuration loaded?"]
    : ["How is configuration loaded?", "Where are errors handled?"];
  for (const q of examples) {
    box.append(el("button", { type: "button", class: "chip", text: q, onclick: () => { $("#ask-input").value = q; $("#ask-input").focus(); } }));
  }
}

async function ask(ev) {
  ev.preventDefault();
  const p = current();
  const question = $("#ask-input").value.trim();
  if (!p || question.length < 3) return;
  const llm = $("#ask-model").value || "none";
  localStorage.setItem("cg.model", llm);
  const out = clear($("#ask-result"));
  out.append(el("div", { class: "answer" }, el("div", { class: "answer-body muted" }, el("span", { class: "spinner" }), " Thinking…")));
  $("#ask-submit").disabled = true;
  try {
    const a = await api(`/api/projects/${p.id}/ask`, { method: "POST", body: { question, llm, budget_tokens: Number($("#ask-budget").value) } });
    renderAnswer(a);
  } catch (e) {
    clear(out).append(el("div", { class: "answer" }, el("div", { class: "answer-body" }, el("span", { class: "pill error", text: "error" }), " ", e.message)));
  } finally {
    $("#ask-submit").disabled = false;
  }
}

function renderAnswer(a) {
  state.evidence = a.evidence || [];
  const routeLabel = { graph: "graph · no model", extractive: "ranked evidence · no model", llm: "model answer", cache: "cached" }[a.route] || a.route;
  const head = el("div", { class: "answer-head" }, el("span", { class: "pill neutral", text: routeLabel }));
  if (a.model) head.append(el("span", { class: "pill neutral", text: a.model }));
  const v = a.verification;
  if (v) {
    head.append(v.ok
      ? el("span", { class: "pill ready", text: `verified · ${v.identifiers} names, 0 unknown` })
      : el("span", { class: "pill warn", text: `${v.unknown.length + v.invalid_citations.length} unverified` }));
  }
  const t = a.timings || {};
  if (t.total_s !== undefined) head.append(el("span", { class: "muted small", text: `${(t.total_s * 1000 < 1000 ? Math.round(t.total_s * 1000) + " ms" : t.total_s.toFixed(1) + " s")}` }));
  if (a.usage && a.usage.input_tokens) head.append(el("span", { class: "muted small", text: `${fmt(a.usage.input_tokens)} in / ${fmt(a.usage.output_tokens)} out tokens` }));

  const card = el("div", { class: "answer" }, head, el("div", { class: "answer-body" }, renderMarkdown(a.text)));
  if (state.evidence.length) {
    const det = el("details", { class: "evidence" }, el("summary", { text: `Evidence sent to the model (${state.evidence.length})` }));
    for (const e of state.evidence) {
      det.append(el("div", { class: "ev-item" },
        el("button", { type: "button", class: "cite", text: e.id, onclick: () => openEvidence(e) }), " ",
        e.qname.startsWith("(") ? el("span", { class: "muted", text: e.qname }) : symLink(e.qname), " ",
        el("span", { class: "loc-link", text: e.citation }), " ", el("span", { class: "muted small", text: e.tier })));
    }
    card.append(det);
  }
  clear($("#ask-result")).append(card);
}

function openEvidence(e) {
  if (!e || e.qname.startsWith("(")) return;
  openSymbol(e.qname);
}

// Minimal, safe markdown: headings, lists, paragraphs, `code`, **bold**, [E1, E2] citations, and
// fully qualified symbol names in backticks become links. Everything is created as DOM nodes.
function renderMarkdown(text) {
  const frag = document.createDocumentFragment();
  const lines = (text || "").replace(/\r/g, "").split("\n");
  let list = null, para = [];
  const flushPara = () => { if (para.length) { frag.append(el("p", {}, inline(para.join(" ")))); para = []; } };
  for (const raw of lines) {
    const line = raw.trimEnd();
    const bullet = line.match(/^\s*(?:[-*]|\d+\.)\s+(.*)$/);
    const heading = line.match(/^#{1,4}\s+(.*)$/);
    if (bullet) {
      flushPara();
      if (!list) { list = el(/^\s*\d+\./.test(line) ? "ol" : "ul"); frag.append(list); }
      list.append(el("li", {}, inline(bullet[1])));
    } else if (heading) {
      flushPara(); list = null; frag.append(el("h3", {}, inline(heading[1])));
    } else if (!line.trim()) {
      flushPara(); list = null;
    } else if (line.startsWith(">")) {
      flushPara(); list = null; frag.append(el("p", { class: "muted" }, inline(line.replace(/^>\s?/, ""))));
    } else {
      list = null; para.push(line.trim());
      if (line.trim().endsWith(":")) flushPara();  // "Depth 1 (4):" introduces a list: keep it on its own line
    }
  }
  flushPara();
  return frag;
}

function inline(text) {
  const out = [];
  const re = /(`[^`]+`)|(\*\*[^*]+\*\*)|(\[E\d+(?:\s*[,;]\s*E\d+)*\])/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(text.slice(last, m.index));
    const tok = m[0];
    if (m[1]) {
      const inner = tok.slice(1, -1);
      out.push(/^[A-Za-z_][\w]*(\.[A-Za-z_]\w*)+$/.test(inner) ? symLink(inner) : el("code", { text: inner }));
    } else if (m[2]) out.push(el("b", { text: tok.slice(2, -2) }));
    else for (const id of tok.match(/E\d+/g)) {
      const ev = state.evidence.find((e) => e.id === id);
      out.push(el("button", { type: "button", class: "cite", text: id, title: ev ? `${ev.qname} · ${ev.citation}` : "",
        onclick: () => openEvidence(ev) }));
    }
    last = m.index + tok.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

function symLink(qname) {
  return el("button", { type: "button", class: "sym-link", text: qname, title: "Open in Explore", onclick: () => openSymbol(qname) });
}

// ---- explore ----------------------------------------------------------------------------------
async function explore(ev) {
  ev.preventDefault();
  const p = current();
  const q = $("#explore-input").value.trim();
  if (!p || !q) return;
  const list = clear($("#explore-results"));
  list.append(el("li", { class: "muted" }, el("span", { class: "spinner" }), " Searching…"));
  try {
    const [exact, ranked] = await Promise.all([
      api(`/api/projects/${p.id}/symbols?q=${encodeURIComponent(q)}`).catch(() => []),
      api(`/api/projects/${p.id}/search?q=${encodeURIComponent(q)}&k=25`).catch(() => []),
    ]);
    const seen = new Set();
    const rows = [];
    for (const h of exact) if (!seen.has(h.qname)) { seen.add(h.qname); rows.push({ qname: h.qname, kind: h.kind, citation: h.citation }); }
    for (const h of ranked) if (!seen.has(h.qname)) { seen.add(h.qname); rows.push(h); }
    clear(list);
    if (!rows.length) list.append(el("li", { class: "muted", text: "No matches." }));
    for (const r of rows.slice(0, 60)) {
      list.append(el("li", { onclick: (e) => { list.querySelectorAll("li").forEach((x) => x.classList.remove("selected")); e.currentTarget.classList.add("selected"); openSymbol(r.qname, false); } },
        el("div", { class: "rl-name", text: r.qname }), el("div", { class: "rl-loc", text: `${r.kind} · ${r.citation}` })));
    }
  } catch (e) { clear(list).append(el("li", { class: "muted", text: e.message })); }
}

function resetDetail() {
  clear($("#symbol-detail")).append(el("p", { class: "muted", text: "Search, or click any symbol or citation, to see its source, callers, callees and impact." }));
}

async function openSymbol(qname, jump = true) {
  const p = current();
  if (!p) return;
  if (jump) switchTab("explore");
  const box = clear($("#symbol-detail"));
  box.append(el("p", { class: "muted" }, el("span", { class: "spinner" }), " Loading ", qname));
  try {
    const s = await api(`/api/projects/${p.id}/symbol?name=${encodeURIComponent(qname)}`);
    renderSymbol(s);
  } catch (e) { clear(box).append(el("p", { class: "muted", text: e.message })); }
}

function edgeList(edges, field) {
  if (!edges.length) return el("p", { class: "muted", text: "None resolved." });
  return el("ul", { class: "edge-list" }, edges.map((e) => el("li", {}, symLink(e[field]),
    el("span", {}, el("span", { class: "loc-link", text: e.citation }), " ", el("span", { class: "pill neutral", text: e.confidence })))));
}

function renderSymbol(s) {
  const box = clear($("#symbol-detail"));
  box.append(el("div", { class: "sd-head" },
    el("div", {}, el("div", { class: "sd-name", text: s.qname }), el("div", { class: "muted small", text: `${s.kind} · ${s.path}:${s.start_line}-${s.end_line}` })),
    el("button", { type: "button", class: "btn small", text: "Ask about it", onclick: () => { switchTab("ask"); $("#ask-input").value = `How does ${s.qname} work and who depends on it?`; $("#ask-input").focus(); } })));
  if (s.signature) box.append(el("div", { class: "sd-sig" }, el("code", { text: s.signature })));
  if (s.docstring) box.append(el("div", { class: "sd-doc", text: s.docstring.split("\n\n")[0] }));

  const views = {
    source: () => el("pre", { class: "code", text: s.source || "(source unavailable)" }),
    callers: () => edgeList(s.callers, "src"),
    callees: () => edgeList(s.callees, "dst"),
    impact: () => {
      const holder = el("div", {}, el("p", { class: "muted" }, el("span", { class: "spinner" }), " Computing blast radius…"));
      api(`/api/projects/${current().id}/impact?name=${encodeURIComponent(s.qname)}&depth=3`).then((r) => {
        clear(holder);
        holder.append(el("p", { class: "muted small", text: `${r.affected.length} symbol(s) transitively call ${s.qname} (depth ≤ 3)` }));
        if (r.affected.length) holder.append(el("ul", { class: "edge-list" }, r.affected.map((h) =>
          el("li", {}, el("span", {}, el("span", { class: "depth", text: `d${h.depth}` }), symLink(h.qname)), el("span", { class: "loc-link", text: `${h.path}:${h.start_line}` })))));
      }).catch((e) => { clear(holder).append(el("p", { class: "muted", text: e.message })); });
      return holder;
    },
  };
  const counts = { source: null, callers: s.callers.length, callees: s.callees.length, impact: null };
  const body = el("div");
  const tabs = el("div", { class: "subtabs" });
  const show = (name) => {
    tabs.querySelectorAll(".subtab").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
    clear(body).append(views[name]());
  };
  for (const name of Object.keys(views)) {
    const label = name[0].toUpperCase() + name.slice(1) + (counts[name] !== null ? ` (${counts[name]})` : "");
    tabs.append(el("button", { type: "button", class: "subtab", "data-view": name, text: label, onclick: () => show(name) }));
  }
  box.append(tabs, body);
  show("source");
}

// ---- security & overview ----------------------------------------------------------------------
async function loadFindings() {
  const p = current();
  const box = clear($("#findings"));
  box.append(el("p", { class: "muted" }, el("span", { class: "spinner" }), " Loading…"));
  try {
    const rows = await api(`/api/projects/${p.id}/findings`);
    clear(box);
    if (!rows.length) { box.append(el("div", { class: "empty", text: "No secrets or prompt-injection text found." })); return; }
    const tbody = el("tbody", {}, rows.map((r) => el("tr", {},
      el("td", { class: "mono", text: `${r.path}:${r.line}` }),
      el("td", {}, el("span", { class: "pill " + (r.category === "secret" ? "warn" : "error"), text: r.category })),
      el("td", { class: "mono", text: r.rule }),
      el("td", { text: r.detail }))));
    box.append(el("table", { class: "findings" }, el("thead", {}, el("tr", {}, ["Location", "Category", "Rule", "Detail"].map((h) => el("th", { text: h })))), tbody));
  } catch (e) { clear(box).append(el("p", { class: "muted", text: e.message })); }
}

async function loadOverview() {
  const p = current();
  const box = clear($("#overview"));
  try {
    const s = await api(`/api/projects/${p.id}/stats`);
    const f = s.findings || {};
    box.append(el("div", { class: "stat-grid" },
      stat(fmt(s.files), "Python files"), stat(fmt(s.symbols), "symbols"), stat(fmt(s.call_sites), "call sites"),
      stat(fmt(s.edges), "resolved call edges"), stat((s.internal_resolution_rate * 100).toFixed(1) + "%", "internal resolution rate"),
      stat(fmt((f.secret || 0) + (f.injection || 0)), "security findings")));
    const by = s.resolution_by_confidence || {};
    const order = ["exact", "import", "inherited", "inferred", "heuristic", "ambiguous", "unresolved", "external", "builtin"];
    const total = Object.values(by).reduce((a, b) => a + b, 0) || 1;
    const bars = el("div", { class: "bars" }, el("h2", { text: "How call sites were resolved" }));
    for (const k of order) {
      if (!by[k]) continue;
      const fill = el("div", { class: "bar-fill" + (["exact", "import", "inherited", "inferred", "heuristic"].includes(k) ? "" : " none") });
      fill.style.width = `${(100 * by[k] / total).toFixed(1)}%`;
      bars.append(el("div", { class: "bar-row" }, el("span", { class: "mono", text: k }), el("div", { class: "bar-track" }, fill), el("span", { class: "muted", text: fmt(by[k]) })));
    }
    bars.append(el("p", { class: "muted small", text: "Blue labels are resolved edges (strongest first). builtin/external calls have no repository target by definition." }));
    box.append(bars);
  } catch (e) { box.append(el("p", { class: "muted", text: e.message })); }
}

function stat(value, label) {
  return el("div", { class: "stat" }, el("div", { class: "stat-value", text: value }), el("div", { class: "stat-label", text: label }));
}

// ---- boot -------------------------------------------------------------------------------------
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".seg").forEach((b) => b.addEventListener("click", () => setSource(b.dataset.source)));
  document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  $("#add-form").addEventListener("submit", addProject);
  $("#ask-form").addEventListener("submit", ask);
  $("#explore-form").addEventListener("submit", explore);
  $("#pv-reindex").addEventListener("click", () => current() && reindex(current().id));
  $("#ask-input").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) ask(e); });
  setSource("path");
  // Deep links: /?project=<id>&tab=ask|explore|security|overview&symbol=<qualified name>
  const params = new URLSearchParams(location.search);
  if (params.get("project")) { state.selected = params.get("project"); localStorage.setItem("cg.selected", state.selected); }
  const tab = params.get("tab");
  Promise.all([loadModels(), loadProjects()]).then(() => {
    if (tab && ["ask", "explore", "security", "overview"].includes(tab)) switchTab(tab);
    if (params.get("symbol")) openSymbol(params.get("symbol"));
    if (params.get("q")) {
      $("#ask-input").value = params.get("q");
      if (params.get("run") === "1") ask(new Event("submit"));
    }
  });
});
