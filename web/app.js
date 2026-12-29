/* DocMind 演示前端（批次二十六）：
   POST /api/ask stream=true，fetch + ReadableStream 手解 SSE（服务器推送事件）帧——
   EventSource（浏览器原生 SSE 客户端）只支持 GET，而 ask 是 POST 体，故手动解析。
   帧格式（api/main.py::_sse）：data: {json}\n\n，事件 type = session/retrieved/delta/done/error。
   会话续接：session 帧回传 session_id，追问时带上（ADR-009 会话所有权）。 */
"use strict";

const $ = (id) => document.getElementById(id);
const chatEl = $("chat"), inputEl = $("input");

let sessionId = "";          // 当前会话 id（session 帧下发，追问回传）
let busy = false;

/* ---------- API Key：页面输入一次，localStorage（浏览器本地存储）记住 ---------- */
const KEY_STORE = "docmind_api_key";
$("apikey").value = localStorage.getItem(KEY_STORE) || "";
$("apikey").addEventListener("change", (e) => localStorage.setItem(KEY_STORE, e.target.value.trim()));

/* ---------- 档位徽标：公开 /health 三个键（卡 26-1 改动 2） ---------- */
const PROVIDER_LABEL = { local: ["本地", "ok"], cloud: ["云端", "info"], api: ["云端", "info"] };
async function loadBadges() {
  try {
    const r = await fetch("/health");
    const h = await r.json();
    setBadge("badge-llm", "生成", h.llm_provider);
    setBadge("badge-embed", "嵌入", h.embed_provider);
    setBadge("badge-rerank", "精排", h.rerank_engine);
  } catch { /* 徽标失败不影响主功能 */ }
}
function setBadge(id, label, value) {
  const [name, cls] = PROVIDER_LABEL[value] || [value, "info"];
  const el = $(id);
  el.textContent = `${label}·${name}`;
  el.className = `badge ${cls}`;
}
loadBadges();

/* ---------- 消息渲染 ---------- */
function addUserMsg(text) {
  const div = document.createElement("div");
  div.className = "msg user";
  div.textContent = text;
  chatEl.appendChild(div);
  scrollBottom();
}

function addAssistantMsg() {
  const div = document.createElement("div");
  div.className = "msg assistant";
  div.innerHTML = `<div class="answer"></div><div class="status"></div>
    <div class="sources hidden"></div><div class="timings hidden"></div>`;
  chatEl.appendChild(div);
  scrollBottom();
  return div;
}

function scrollBottom() { chatEl.scrollTop = chatEl.scrollHeight; }

/* ---------- SSE 帧分派 ---------- */
function handleEvent(evt, msgEl) {
  const answerEl = msgEl.querySelector(".answer");
  const statusEl = msgEl.querySelector(".status");
  switch (evt.type) {
    case "session":
      sessionId = evt.session_id;                       // 追问回传（ADR-009）
      break;
    case "retrieved":
      statusEl.textContent = `已检索 ${evt.contexts.length} 条候选，精排中…`;
      break;
    case "delta":
      statusEl.textContent = "生成中…";
      answerEl.textContent += evt.text;                 // 流式追加 = 打字机效果
      scrollBottom();
      break;
    case "done":
      statusEl.textContent = "";
      renderSources(msgEl, evt.sources || []);
      renderTimings(msgEl, evt.timings || {});
      if (!answerEl.textContent) answerEl.textContent = evt.answer || "（无答案）";
      break;
    case "error":
      statusEl.textContent = "";
      answerEl.insertAdjacentHTML("beforeend",
        `<span class="error">⚠ ${evt.message || evt.error || "服务异常"}</span>`);
      break;
  }
}

/* ---------- 引用来源（done 帧 sources：doc_name/heading_path/snippet） ---------- */
function renderSources(msgEl, sources) {
  if (!sources.length) return;
  const box = msgEl.querySelector(".sources");
  box.classList.remove("hidden");
  box.innerHTML = `<details class="fold"><summary>引用来源（${sources.length}）</summary>` +
    sources.map((s, i) => `
      <div class="source">
        <div class="src-head">[${i + 1}] ${esc(s.doc_name || "")}</div>
        <div class="src-path">${esc(s.heading_path || "")}</div>
        <div class="src-snippet">${esc((s.snippet || "").slice(0, 120))}…</div>
      </div>`).join("") + `</details>`;
}

/* ---------- 分段耗时（done 帧 timings，ADR-014 契约可视化） ---------- */
const TIMING_LABEL = {
  embed_ms: "查询向量化", condense_ms: "多轮压缩", vector_ms: "向量检索",
  fulltext_ms: "全文检索", recall_ms: "召回融合", rerank_ms: "精排",
  retrieve_ms: "检索合计", grade_ms: "质量评级", generate_ms: "生成", build_ms: "组装",
};
function renderTimings(msgEl, timings) {
  const entries = Object.entries(timings).filter(([k]) => TIMING_LABEL[k] && timings[k] > 0);
  if (!entries.length) return;
  const total = entries.reduce((s, [, v]) => s + v, 0);
  const box = msgEl.querySelector(".timings");
  box.classList.remove("hidden");
  box.innerHTML = `<details class="fold"><summary>分段耗时 · 合计 ${fmt(total)}</summary>` +
    entries.map(([k, v]) => `
      <div class="timing-row">
        <span class="t-label">${TIMING_LABEL[k]}</span>
        <span class="t-bar-wrap"><span class="t-bar" style="width:${Math.max((v / total) * 100, 1)}%"></span></span>
        <span class="t-ms">${fmt(v)}</span>
      </div>`).join("") + `</details>`;
}
const fmt = (ms) => ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms)}ms`;
const esc = (s) => s.replace(/[&<>"']/g, (c) =>
  ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));

/* ---------- 主流程：POST 流式请求 + 手解 SSE 帧 ---------- */
async function ask() {
  const question = inputEl.value.trim();
  if (!question || busy) return;
  const key = $("apikey").value.trim();
  if (!key) { $("apikey").focus(); alert("请先填入 API Key"); return; }

  busy = true; $("send").disabled = true;
  $("welcome")?.remove();
  addUserMsg(question);
  inputEl.value = "";
  const msgEl = addAssistantMsg();

  try {
    const resp = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-API-Key": key },
      body: JSON.stringify({ question, session_id: sessionId, stream: true, top_k: 3 }),
    });
    if (resp.status === 401 || resp.status === 403) throw new Error("API Key 无效");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    if (!resp.body) throw new Error("该响应不支持流式");

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {          // SSE 帧以空行分隔
        const frame = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        if (!frame.startsWith("data: ")) continue;
        handleEvent(JSON.parse(frame.slice(6)), msgEl);
        scrollBottom();
      }
    }
  } catch (err) {
    msgEl.querySelector(".status").textContent = "";
    msgEl.querySelector(".answer").insertAdjacentHTML("beforeend",
      `<span class="error">⚠ ${esc(err.message)}</span>`);
  } finally {
    busy = false; $("send").disabled = false;
    inputEl.focus();
  }
}

/* ---------- 交互绑定 ---------- */
$("send").addEventListener("click", ask);
inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); }
});
$("clear-session").addEventListener("click", () => {
  sessionId = "";
  chatEl.innerHTML = `<div class="welcome"><h2>问问你的企业文档</h2>
    <p>检索、精排、生成全程可见：每条回答下方展示引用来源与分段耗时。</p></div>`;
});
