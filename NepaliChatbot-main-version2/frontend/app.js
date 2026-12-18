/**
 * app.js — HyperNepaliRAG frontend (chat, retrieval compare, translator)
 *
 * No framework. All user/server text is inserted with textContent or
 * escaped before use, so documents and replies cannot inject HTML.
 */
"use strict";

// ===================== STATE =====================
const STATE = {
  sessionId: null,
  messageCount: 0,
  isLoading: false,
  chatLanguage: "ne",
  retrievalMode: null,      // null = server default
  ragEnabled: false,
};

const KEYS = {
  session: "nepali_chatbot_session_id",
  lang: "nepali_chatbot_language",
  mode: "nepali_chatbot_retrieval_mode",
};

const EXAMPLES = [
  "विश्वको सबैभन्दा अग्लो हिमाल पर्ने जिल्ला कुन प्रदेशमा पर्छ?",
  "नेपालको सबैभन्दा ठूलो ताल पर्ने जिल्ला कुन प्रदेशमा पर्छ?",
  "पृथ्वीनारायण शाहले काठमाडौं विजय गरेको दिन मनाइँदै गरेको जात्राको मुख्य आकर्षण के हो?",
  "Which province contains the district where Mount Everest is located?",
  "नेपालको संविधानमा कति वटा मौलिक हक छन्?",
];

const MODE_LABELS = { chunk: "Chunk RAG", hypergraph: "HyperNepaliRAG", hybrid: "Hybrid" };

const $ = (id) => document.getElementById(id);
const DOM = {
  chatMessages: $("chatMessages"),
  messageInput: $("messageInput"),
  btnSend: $("btnSend"),
  typingIndicator: $("typingIndicator"),
  errorBanner: $("errorBanner"),
  errorMessage: $("errorMessage"),
  statusDisplay: $("statusDisplay"),
  charCount: $("charCount"),
  modelBadge: $("modelBadge"),
  chatLanguageSelect: $("chatLanguageSelect"),
  sidebar: $("sidebar"),
  backdrop: $("sidebarBackdrop"),
  btnMenu: $("btnMenu"),
};

// ===================== HELPERS =====================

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
    node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
  }
  return node;
}

function escapeHtml(str) {
  return String(str ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/** Very small, safe markdown: escape first, then **bold**, `code`, lists, [n] citations. */
function renderMarkdown(text) {
  const lines = escapeHtml(text).split(/\n/);
  let html = "", inList = null;
  const inline = (s) => s
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\[(\d+|[०-९]+)\]/g, '<sup class="cite">[$1]</sup>');
  for (const line of lines) {
    const ul = line.match(/^\s*[-*•]\s+(.*)/);
    const ol = line.match(/^\s*(\d+|[०-९]+)[.)]\s+(.*)/);
    if (ul || ol) {
      const type = ul ? "ul" : "ol";
      if (inList !== type) { if (inList) html += `</${inList}>`; html += `<${type}>`; inList = type; }
      html += `<li>${inline(ul ? ul[1] : ol[2])}</li>`;
      continue;
    }
    if (inList) { html += `</${inList}>`; inList = null; }
    const h = line.match(/^#{1,4}\s+(.*)/);
    if (h) html += `<p class="md-h">${inline(h[1])}</p>`;
    else if (line.trim() === "") html += "<br/>";
    else html += `<p>${inline(line)}</p>`;
  }
  if (inList) html += `</${inList}>`;
  return html;
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  let data = null;
  try { data = await res.json(); } catch (_) { /* empty body */ }
  if (!res.ok) {
    const d = data?.detail;
    const msg = (d && (d.detail || d.english)) || (typeof d === "string" ? d : null) || `HTTP ${res.status}`;
    throw new Error(msg);
  }
  return data;
}

let toastTimer = null;
function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 2200);
}

function copyText(text, msg = "Copied ✓") {
  navigator.clipboard?.writeText(text).then(() => toast(msg)).catch(() => toast("Copy failed"));
}

function getCurrentTime() {
  return new Date().toLocaleTimeString("ne-NP", { hour: "2-digit", minute: "2-digit", hour12: true });
}

function formatRelativeTime(iso) {
  const date = new Date(iso), diff = Date.now() - date.getTime();
  const m = Math.floor(diff / 60000), h = Math.floor(diff / 3600000), d = Math.floor(diff / 86400000);
  if (m < 1) return "भर्खरै";
  if (m < 60) return `${m} मिनेट अघि`;
  if (h < 24) return `${h} घण्टा अघि`;
  if (d < 7) return `${d} दिन अघि`;
  return date.toLocaleDateString("ne-NP");
}

// ===================== SIDEBAR DRAWER (mobile) =====================

const isSmall = () => window.matchMedia("(max-width: 900px)").matches;

function openSidebar() {
  DOM.sidebar.classList.add("open");
  DOM.backdrop.hidden = false;
  DOM.btnMenu.setAttribute("aria-expanded", "true");
  $("btnCloseSidebar").focus();
}
function closeSidebar() {
  DOM.sidebar.classList.remove("open");
  DOM.backdrop.hidden = true;
  DOM.btnMenu.setAttribute("aria-expanded", "false");
}
DOM.btnMenu.addEventListener("click", openSidebar);
$("btnCloseSidebar").addEventListener("click", closeSidebar);
DOM.backdrop.addEventListener("click", closeSidebar);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && DOM.sidebar.classList.contains("open")) closeSidebar(); });

// ===================== TABS =====================

function switchMainTab(tab) {
  for (const name of ["chat", "compare", "translate"]) {
    const panel = $(`panel${name[0].toUpperCase()}${name.slice(1)}`);
    const btn = $(`tab${name[0].toUpperCase()}${name.slice(1)}`);
    panel.classList.toggle("hidden", name !== tab);
    btn.classList.toggle("active", name === tab);
    btn.setAttribute("aria-selected", String(name === tab));
  }
  if (tab === "chat") DOM.messageInput.focus();
  if (tab === "compare") $("compareInput").focus();
}
document.querySelectorAll(".main-tab").forEach((b) => b.addEventListener("click", () => switchMainTab(b.dataset.tab)));

function switchSubtab(sub) {
  $("translateTextPanel").classList.toggle("hidden", sub !== "text");
  $("translateDocPanel").classList.toggle("hidden", sub !== "document");
  for (const [id, name] of [["subtabText", "text"], ["subtabDoc", "document"]]) {
    $(id).classList.toggle("active", sub === name);
    $(id).setAttribute("aria-selected", String(sub === name));
  }
}
document.querySelectorAll(".subtab-btn").forEach((b) => b.addEventListener("click", () => switchSubtab(b.dataset.subtab)));

// ===================== SESSION =====================

function loadPrefs() {
  STATE.sessionId = localStorage.getItem(KEYS.session);
  const lang = localStorage.getItem(KEYS.lang);
  if (lang) { STATE.chatLanguage = lang; DOM.chatLanguageSelect.value = lang; }
  STATE.retrievalMode = localStorage.getItem(KEYS.mode);
}

function saveSession(id) {
  STATE.sessionId = id;
  localStorage.setItem(KEYS.session, id);
}

DOM.chatLanguageSelect.addEventListener("change", () => {
  STATE.chatLanguage = DOM.chatLanguageSelect.value;
  localStorage.setItem(KEYS.lang, STATE.chatLanguage);
});

async function startNewChat() {
  if (STATE.isLoading) return;
  localStorage.removeItem(KEYS.session);
  STATE.sessionId = null;
  STATE.messageCount = 0;
  renderWelcome();
  highlightActiveHistory();
  if (isSmall()) closeSidebar();
  DOM.messageInput.focus();
}
$("btnNewChat").addEventListener("click", startNewChat);

// ===================== CHAT RENDERING =====================

function renderWelcome() {
  DOM.chatMessages.replaceChildren(
    el("div", { class: "welcome-screen", id: "welcomeScreen" },
      el("div", { class: "welcome-icon", "aria-hidden": "true", text: "🙏" }),
      el("h2", { text: "नमस्ते!" }),
      el("p", { text: "नेपालको भूगोल, इतिहास, संविधान र संस्कृतिबारे सोध्नुहोस्।" }),
      el("p", { class: "welcome-sub", text: "Ask about Nepal's geography, history, constitution and culture. Answers cite the documents they come from." }),
      el("div", { class: "suggestion-chips" },
        EXAMPLES.slice(0, 4).map((q) => el("button", { class: "chip", text: q, onclick: () => sendMessage(q) })))
    )
  );
}

function sourcesBlock(sources, mode) {
  const list = el("ol", { class: "sources-list" },
    sources.map((s) => {
      const where = [s.title, s.section].filter(Boolean).join(" › ") || s.source || "";
      const badges = [];
      if (s.expanded) badges.push(el("span", { class: "src-badge hop", title: "Found by following shared entities (multi-hop)", text: "↪ multi-hop" }));
      if (s.retriever) badges.push(el("span", { class: "src-badge", text: s.retriever }));
      const body = s.text.replace(/^\[[^\]]*\]\s*/, "");
      return el("li", { class: "source-item" },
        el("div", { class: "source-head" },
          el("span", { class: "source-where", text: where }),
          el("span", { class: "source-score", text: Number(s.score || 0).toFixed(2) }),
          ...badges),
        s.via?.length ? el("div", { class: "source-via" }, "via ", s.via.map((v) => el("span", { class: "entity-chip", text: v }))) : null,
        el("p", { class: "source-text", text: body.length > 320 ? body.slice(0, 320) + "…" : body }));
    }));
  const details = el("details", { class: "sources" },
    el("summary", {}, `📚 स्रोतहरू (${sources.length})`, el("span", { class: "muted", text: ` · ${MODE_LABELS[mode] || mode || ""}` })),
    list);
  return details;
}

function appendMessage(sender, text, extra = {}) {
  $("welcomeScreen")?.remove();
  const isUser = sender === "user";
  const bubble = el("div", { class: "message-bubble" });
  if (isUser) bubble.textContent = text;
  else bubble.innerHTML = renderMarkdown(text);

  const meta = el("div", { class: "message-meta" },
    el("span", { class: "message-time", text: getCurrentTime() }));
  if (!isUser) {
    if (extra.ragUsed) meta.appendChild(el("span", { class: "rag-indicator", text: `📄 ${MODE_LABELS[extra.mode] || "RAG"}` }));
    meta.appendChild(el("button", { class: "msg-action", "aria-label": "Copy reply", title: "Copy", text: "📋", onclick: () => copyText(text) }));
  }

  const content = el("div", { class: "message-content" }, bubble,
    !isUser && extra.sources?.length ? sourcesBlock(extra.sources, extra.mode) : null, meta);

  DOM.chatMessages.appendChild(
    el("div", { class: `message ${isUser ? "user" : "bot"}` },
      el("div", { class: "message-avatar", "aria-hidden": "true", text: isUser ? "👤" : "🤖" }),
      content));
  scrollToBottom();
}

function scrollToBottom() {
  requestAnimationFrame(() => { DOM.chatMessages.scrollTop = DOM.chatMessages.scrollHeight; });
}

function showError(msg) { DOM.errorMessage.textContent = msg; DOM.errorBanner.hidden = false; }
function hideError() { DOM.errorBanner.hidden = true; }
$("btnHideError").addEventListener("click", hideError);

function setLoading(loading) {
  STATE.isLoading = loading;
  DOM.messageInput.disabled = loading;
  DOM.typingIndicator.hidden = !loading;
  updateSendButton();
  DOM.statusDisplay.textContent = loading ? "जवाफ तयार हुँदैछ..." : "तयार";
  DOM.statusDisplay.className = `status-badge ${loading ? "status-loading" : "status-idle"}`;
  if (loading) scrollToBottom();
}

// ===================== SEND =====================

async function sendMessage(text) {
  const message = (text ?? DOM.messageInput.value).trim();
  if (!message || STATE.isLoading) return;
  hideError();
  DOM.messageInput.value = "";
  updateCharCount(); autoResizeInput();
  appendMessage("user", message);
  setLoading(true);
  try {
    const data = await api("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        session_id: STATE.sessionId,
        language: STATE.chatLanguage,
        retrieval_mode: STATE.retrievalMode || undefined,
      }),
    });
    if (data.session_id) saveSession(data.session_id);
    if (data.model_used) DOM.modelBadge.textContent = data.model_used;
    STATE.messageCount += 1;
    appendMessage("bot", data.reply, { ragUsed: data.rag_used, mode: data.retrieval_mode, sources: data.sources || [] });
    loadSessionHistory();
  } catch (err) {
    showError(err.message || "माफ गर्नुहोस्, जवाफ दिन सकिएन।");
  } finally {
    setLoading(false);
    DOM.messageInput.focus();
  }
}

// ===================== INPUT =====================

function autoResizeInput() {
  const i = DOM.messageInput;
  i.style.height = "auto";
  i.style.height = Math.min(i.scrollHeight, 140) + "px";
}
function updateCharCount() {
  const len = DOM.messageInput.value.length;
  DOM.charCount.textContent = `${len}/2000`;
  DOM.charCount.classList.toggle("over", len > 1800);
}
function updateSendButton() {
  DOM.btnSend.disabled = STATE.isLoading || DOM.messageInput.value.trim().length === 0;
}

DOM.btnSend.addEventListener("click", () => sendMessage());
DOM.messageInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); sendMessage(); }
});
DOM.messageInput.addEventListener("input", () => { updateCharCount(); autoResizeInput(); updateSendButton(); });

// ===================== HISTORY =====================

async function loadSessionHistory() {
  const list = $("historyList");
  try {
    const sessions = await api("/api/sessions/");
    if (!sessions.length) {
      list.replaceChildren(el("p", { class: "empty-note" }, "कुनै पुरानो कुराकानी छैन।", el("br"), el("small", { text: "No past conversations." })));
      return;
    }
    list.replaceChildren(...sessions.map((s) =>
      el("div", { class: "history-item", role: "listitem", "data-session-id": s.id },
        el("button", { class: "history-open", title: s.title, onclick: () => loadPastSession(s.id) },
          el("span", { class: "history-item-title", text: s.title }),
          el("span", { class: "history-item-meta", text: `${s.message_count} messages · ${formatRelativeTime(s.updated_at)}` })),
        el("button", { class: "history-item-delete", "aria-label": `Delete conversation ${s.title}`, title: "Delete", text: "✕",
          onclick: () => deleteHistoryItem(s.id) }))));
    highlightActiveHistory();
  } catch (err) {
    list.replaceChildren(el("p", { class: "empty-note error-text" }, "इतिहास लोड गर्न सकिएन।", el("br"), el("small", { text: "Could not load history." })));
  }
}

function highlightActiveHistory() {
  document.querySelectorAll(".history-item").forEach((n) => n.classList.toggle("active", n.dataset.sessionId === STATE.sessionId));
}

async function loadPastSession(id, { silent = false } = {}) {
  if (STATE.isLoading) return;
  try {
    const data = await api(`/api/sessions/${encodeURIComponent(id)}`);
    saveSession(id);
    STATE.messageCount = data.message_count;
    DOM.chatMessages.replaceChildren();
    if (!data.messages.length) renderWelcome();
    data.messages.forEach((m) => appendMessage(m.role === "user" ? "user" : "bot", m.content));
    highlightActiveHistory();
    if (isSmall()) closeSidebar();
  } catch (err) {
    if (silent) localStorage.removeItem(KEYS.session);   // stale id from an old session
    else showError("पुरानो कुराकानी लोड गर्न सकिएन।");
  }
}

async function deleteHistoryItem(id) {
  if (!confirm("यो कुराकानी मेट्ने?\n(Delete this conversation?)")) return;
  try {
    await api(`/api/sessions/${encodeURIComponent(id)}`, { method: "DELETE" });
    if (id === STATE.sessionId) startNewChat();
    loadSessionHistory();
  } catch (err) {
    showError("मेट्न सकिएन।");
  }
}
$("btnRefreshHistory").addEventListener("click", loadSessionHistory);

// ===================== KNOWLEDGE BASE =====================

function renderModePicker(serverMode) {
  const active = STATE.retrievalMode || serverMode || "hybrid";
  document.querySelectorAll(".seg-btn").forEach((b) => {
    const on = b.dataset.mode === active;
    b.classList.toggle("active", on);
    b.setAttribute("aria-checked", String(on));
  });
}

document.querySelectorAll(".seg-btn").forEach((b) => b.addEventListener("click", () => {
  STATE.retrievalMode = b.dataset.mode;
  localStorage.setItem(KEYS.mode, STATE.retrievalMode);
  renderModePicker();
  toast(`Retrieval: ${MODE_LABELS[STATE.retrievalMode]}`);
}));

$("ragToggle").addEventListener("change", async (e) => {
  try {
    await api(`/api/documents/rag/toggle?enabled=${e.target.checked}`, { method: "POST" });
    toast(e.target.checked ? "RAG सक्षम (on)" : "RAG अक्षम (off)");
  } catch (err) {
    e.target.checked = !e.target.checked;
    showError(err.message);
  }
});

async function loadRAGStatus() {
  try {
    const data = await api("/api/documents/status");
    STATE.ragEnabled = data.rag_enabled;
    $("ragToggle").checked = data.rag_enabled;
    $("ragToggle").disabled = data.document_count === 0;
    renderModePicker(data.retrieval_mode);
    renderDocumentList(data.documents);
    const g = data.graph || {};
    $("graphStats").replaceChildren(...(g.nodes ? [
      el("span", { class: "stat" }, el("b", { text: String(g.nodes) }), " entities"),
      el("span", { class: "stat" }, el("b", { text: String(g.hyperedges) }), " hyperedges"),
      el("span", { class: "stat" }, el("b", { text: String(data.vector_count ?? 0) }), " passages"),
    ] : []));
    $("footerEmbed").textContent = data.embedding_backend ? `Embeddings: ${data.embedding_backend} · ${data.embedding_model}` : "";
  } catch (err) {
    console.error("[RAG] status failed:", err);
  }
}

function renderDocumentList(docs) {
  const list = $("docList");
  if (!docs?.length) {
    list.replaceChildren(el("p", { class: "empty-note" }, "कुनै दस्तावेज छैन।", el("br"), el("small", { text: "No documents indexed." })));
    return;
  }
  list.replaceChildren(...docs.map((d) =>
    el("div", { class: "doc-item" },
      el("span", { class: "doc-item-icon", "aria-hidden": "true", text: d.filename.endsWith(".pdf") ? "📕" : "📄" }),
      el("div", { class: "doc-item-info" },
        el("span", { class: "doc-item-name", title: d.filename, text: d.filename }),
        el("span", { class: "doc-item-meta", text: `${d.chunk_count} passages` })),
      el("button", { class: "doc-item-delete", "aria-label": `Remove ${d.filename}`, title: "Remove", text: "✕",
        onclick: () => removeDocument(d.filename) }))));
}

async function uploadDocument(file) {
  if (!file) return;
  const ok = /\.(pdf|txt|md)$/i.test(file.name);
  if (!ok) { showError("PDF, TXT वा MD फाइल मात्र अपलोड गर्न सकिन्छ।"); return; }
  if (file.size > 50 * 1024 * 1024) { showError("फाइल 50MB भन्दा सानो हुनुपर्छ।"); return; }

  const dz = $("dropZone"), prog = $("uploadProgress"), fill = $("progressFill"), label = $("progressLabel");
  dz.hidden = true; prog.hidden = false;
  let p = 0;
  const timer = setInterval(() => { p = Math.min(p + Math.random() * 8, 85); fill.style.width = `${p}%`; }, 250);
  label.textContent = `'${file.name}' इन्डेक्स हुँदैछ...`;
  try {
    const form = new FormData();
    form.append("file", file);
    const data = await api("/api/documents/upload", { method: "POST", body: form });
    fill.style.width = "100%";
    label.textContent = `✓ ${data.chunk_count} passages · ${data.entities} entities`;
    toast(`'${data.filename}' indexed`);
    await loadRAGStatus();
  } catch (err) {
    showError(`अपलोड असफल: ${err.message}`);
  } finally {
    clearInterval(timer);
    setTimeout(() => { dz.hidden = false; prog.hidden = true; fill.style.width = "0%"; }, 1500);
  }
}

async function removeDocument(filename) {
  if (!confirm(`'${filename}' हटाउने?\n(Remove this document?)`)) return;
  try {
    await api(`/api/documents/${encodeURIComponent(filename)}`, { method: "DELETE" });
    toast("Removed");
    loadRAGStatus();
  } catch (err) {
    showError("दस्तावेज हटाउन सकिएन।");
  }
}

function bindDropZone(zone, input, onFile) {
  zone.addEventListener("click", () => input.click());
  zone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("drag-over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault(); zone.classList.remove("drag-over");
    if (e.dataTransfer.files[0]) onFile(e.dataTransfer.files[0]);
  });
  input.addEventListener("change", () => { if (input.files[0]) onFile(input.files[0]); input.value = ""; });
}
bindDropZone($("dropZone"), $("fileInput"), uploadDocument);

// ===================== COMPARE =====================

$("compareExamples").replaceChildren(...EXAMPLES.map((q) =>
  el("button", { class: "chip small", text: q, onclick: () => { $("compareInput").value = q; runCompare(); } })));

$("compareForm").addEventListener("submit", (e) => { e.preventDefault(); runCompare(); });

async function runCompare() {
  const query = $("compareInput").value.trim();
  if (!query) return;
  const k = Number($("compareK").value);
  const grid = $("compareGrid");
  const btn = $("btnCompare");
  btn.disabled = true; btn.textContent = "...";
  grid.replaceChildren(el("p", { class: "empty-note", text: "खोज्दैछ... (retrieving)" }));
  try {
    const modes = ["chunk", "hypergraph", "hybrid"];
    const results = await Promise.all(modes.map((mode) => api("/api/documents/retrieve", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ query, mode, k }),
    })));
    const ents = results[0].query_entities || [];
    $("compareEntities").replaceChildren(...(ents.length
      ? ["प्रश्नमा भेटिएका entity: ", ...ents.map((x) => el("span", { class: "entity-chip", text: x }))]
      : ["प्रश्नमा कुनै ज्ञात entity भेटिएन।"]));
    // passages found by every mode are marked "common", the rest "unique"
    const ids = results.map((r) => new Set(r.results.map((x) => x.chunk_id)));
    grid.replaceChildren(...results.map((r, mi) =>
      el("div", { class: "compare-col" },
        el("h3", { text: MODE_LABELS[modes[mi]] }),
        el("ol", { class: "sources-list" }, r.results.map((x) => {
          const unique = ids.some((s, j) => j !== mi && !s.has(x.chunk_id));
          const body = (x.text || "").replace(/^\[[^\]]*\]\s*/, "");
          return el("li", { class: `source-item${unique ? " unique" : ""}` },
            el("div", { class: "source-head" },
              el("span", { class: "source-where", text: [x.source?.replace(/\.(md|txt|pdf)$/, ""), x.section].filter(Boolean).join(" › ") }),
              el("span", { class: "source-score", text: Number(x.score || 0).toFixed(2) }),
              x.expanded ? el("span", { class: "src-badge hop", text: "↪ multi-hop" }) : null),
            x.via?.length ? el("div", { class: "source-via" }, "via ", x.via.map((v) => el("span", { class: "entity-chip", text: v }))) : null,
            el("p", { class: "source-text", text: body.length > 260 ? body.slice(0, 260) + "…" : body }));
        })))));
  } catch (err) {
    grid.replaceChildren(el("p", { class: "empty-note error-text", text: err.message }));
  } finally {
    btn.disabled = false; btn.textContent = "Compare";
  }
}

// ===================== TEXT TRANSLATOR =====================

const sourceTextEl = $("sourceText"), sourceLangEl = $("sourceLang"), targetLangEl = $("targetLang"), outputEl = $("translationOutput");

function setOutputPlaceholder(text = "Translation will appear here...") {
  outputEl.replaceChildren(el("span", { class: "output-placeholder", text }));
  outputEl.dataset.translatedText = "";
}

sourceTextEl.addEventListener("input", () => {
  const len = sourceTextEl.value.length;
  $("sourceCharCount").textContent = `${len} / 5000`;
  $("sourceCharCount").classList.toggle("over", len > 4500);
});

$("btnSwapLangs").addEventListener("click", () => {
  if (sourceLangEl.value === "auto") { toast("Choose a source language first"); return; }
  [sourceLangEl.value, targetLangEl.value] = [targetLangEl.value, sourceLangEl.value];
  const out = outputEl.dataset.translatedText;
  if (out) {
    sourceTextEl.value = out;
    sourceTextEl.dispatchEvent(new Event("input"));
    setOutputPlaceholder();
    $("btnCopyTranslation").hidden = true;
    $("translatedCharCount").textContent = "";
  }
});

$("btnTranslate").addEventListener("click", async () => {
  const text = sourceTextEl.value.trim();
  if (!text) return;
  const btn = $("btnTranslate");
  btn.disabled = true; btn.textContent = "Translating...";
  setOutputPlaceholder("Translating...");
  $("translateError").hidden = true;
  try {
    const data = await api("/api/translate/text", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, source_language: sourceLangEl.value, target_language: targetLangEl.value }),
    });
    outputEl.textContent = data.translated_text;
    outputEl.dataset.translatedText = data.translated_text;
    $("translatedCharCount").textContent = `${data.char_count} chars`;
    $("btnCopyTranslation").hidden = false;
  } catch (err) {
    $("translateErrorMsg").textContent = err.message || "Translation failed.";
    $("translateError").hidden = false;
    setOutputPlaceholder();
  } finally {
    btn.disabled = false; btn.textContent = "🌐 Translate";
  }
});

$("btnClearSource").addEventListener("click", () => {
  sourceTextEl.value = "";
  sourceTextEl.dispatchEvent(new Event("input"));
  setOutputPlaceholder();
  $("translatedCharCount").textContent = "";
  $("btnCopyTranslation").hidden = true;
  $("translateError").hidden = true;
});
$("btnCopyTranslation").addEventListener("click", () => copyText(outputEl.dataset.translatedText || outputEl.textContent));
$("btnHideTranslateError").addEventListener("click", () => { $("translateError").hidden = true; });

// ===================== DOCUMENT TRANSLATOR =====================

async function handleDocumentTranslate(file) {
  const MAX_MB = 10;
  const errBox = $("docTranslateError");
  errBox.hidden = true;
  if (file.size > MAX_MB * 1024 * 1024) {
    $("docTranslateErrorMsg").textContent = `File too large (${(file.size / 1048576).toFixed(1)}MB). Max: ${MAX_MB}MB`;
    errBox.hidden = false;
    return;
  }
  const dz = $("docDropZone"), prog = $("docProgress"), fill = $("docProgressFill"), label = $("docProgressLabel"), results = $("docResults");
  dz.hidden = true; prog.hidden = false; results.hidden = true;
  let p = 0;
  const timer = setInterval(() => { p = Math.min(p + Math.random() * 6, 85); fill.style.width = `${p}%`; }, 300);
  label.textContent = `Processing '${file.name}'...`;
  try {
    const form = new FormData();
    form.append("file", file);
    form.append("target_language", $("docTargetLang").value);
    form.append("source_language", "auto");
    const data = await api("/api/translate/document", { method: "POST", body: form });
    fill.style.width = "100%";
    $("docOriginalText").textContent = data.original_text || "—";
    $("docTranslatedText").textContent = data.translated_text || "—";
    $("docResultFilename").textContent = `📄 ${data.filename}${data.page_count ? ` (${data.page_count} pages)` : ""}`;
    prog.hidden = true;
    results.hidden = false;
  } catch (err) {
    prog.hidden = true; dz.hidden = false;
    $("docTranslateErrorMsg").textContent = err.message || "Document translation failed.";
    errBox.hidden = false;
  } finally {
    clearInterval(timer);
    fill.style.width = "0%";
  }
}
bindDropZone($("docDropZone"), $("docFileInput"), handleDocumentTranslate);
$("btnResetDoc").addEventListener("click", () => { $("docDropZone").hidden = false; $("docResults").hidden = true; });
$("btnCopyDoc").addEventListener("click", () => copyText($("docTranslatedText").textContent));
$("btnHideDocError").addEventListener("click", () => { $("docTranslateError").hidden = true; });

// ===================== INIT =====================

async function init() {
  loadPrefs();
  renderWelcome();
  updateCharCount();
  await Promise.all([loadSessionHistory(), loadRAGStatus()]);
  if (STATE.sessionId) {
    const sid = STATE.sessionId;
    STATE.sessionId = null;          // allow loadPastSession to run
    await loadPastSession(sid, { silent: true });
  }
  if (!isSmall()) DOM.messageInput.focus();
}

init();
