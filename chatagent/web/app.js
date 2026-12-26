"use strict";

const state = {
  sessions: [],
  currentId: null,
  detail: null,
  busy: false,
};

const TERMINATION_LABELS = {
  final_answer: "正常答复",
  max_steps_final_answer: "达到上限后收尾答复",
  max_steps_exhausted: "步数已用完",
  model_error: "模型调用失败",
  config_error: "配置错误",
  internal_error: "内部错误",
};

const $ = (id) => document.getElementById(id);

async function api(path, options = {}) {
  const init = { ...options };
  if (init.body) {
    init.headers = { "Content-Type": "application/json" };
  }
  const response = await fetch(path, init);
  let data = null;
  try {
    data = await response.json();
  } catch (error) {
    data = null;
  }
  if (!response.ok) {
    throw new Error((data && data.error) || `请求失败（HTTP ${response.status}）`);
  }
  return data;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

let toastTimer = null;
function showToast(message) {
  const toast = $("toast");
  toast.textContent = message;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { toast.hidden = true; }, 4200);
}

function terminationLabel(reason) {
  return TERMINATION_LABELS[reason] || reason || "未知";
}

function shortText(text, limit) {
  if (!text) return "";
  return text.length > limit ? text.slice(0, limit - 1) + "…" : text;
}

function prettyPayload(content) {
  try {
    return JSON.stringify(JSON.parse(content), null, 2);
  } catch (error) {
    return content;
  }
}

function sessionIdFromHash() {
  const match = location.hash.match(/session=([^&]+)/);
  if (!match) return null;
  try {
    return decodeURIComponent(match[1]);
  } catch (error) {
    return null;
  }
}

// ───────────────────────────── 会话侧栏 ─────────────────────────────

async function loadSessions() {
  const data = await api("/api/sessions");
  state.sessions = data.sessions || [];
  renderSessions();
}

function renderSessions() {
  const list = $("session-list");
  list.replaceChildren();
  for (const session of state.sessions) {
    const item = el("li");
    const button = el("button", "session-item" + (session.id === state.currentId ? " active" : ""));
    button.type = "button";
    button.appendChild(el("span", "session-item-title", session.title));
    button.appendChild(
      el("span", "session-item-meta", `${session.id} · ${session.run_count} 次`)
    );
    button.addEventListener("click", () => {
      if (session.id !== state.currentId) selectSession(session.id);
    });
    item.appendChild(button);
    list.appendChild(item);
  }
}

async function createSession(title) {
  const data = await api("/api/sessions", {
    method: "POST",
    body: JSON.stringify({ title }),
  });
  await loadSessions();
  await selectSession(data.session.id);
}

async function selectSession(sessionId) {
  state.currentId = sessionId;
  history.replaceState(null, "", `#session=${encodeURIComponent(sessionId)}`);
  $("trace-view").textContent = "点击一次 Run 查看 Trace";
  $("trace-run").textContent = "";
  renderSessions();
  await loadDetail();
}

async function loadDetail() {
  if (!state.currentId) return;
  try {
    const data = await api(`/api/sessions/${encodeURIComponent(state.currentId)}`);
    state.detail = data;
  } catch (error) {
    state.detail = null;
    showToast(`加载会话失败：${error.message}`);
  }
  renderHeader();
  renderMessages();
  renderTodos();
  renderRuns();
}

function renderHeader() {
  const session = state.detail && state.detail.session;
  $("session-title").textContent = session ? session.title : "会话";
  $("session-id").textContent = session ? session.id : "";
}

// ───────────────────────────── 消息区 ─────────────────────────────

function renderMessages() {
  const container = $("messages");
  container.replaceChildren();
  const messages = state.detail ? state.detail.messages : [];
  if (!messages.length) {
    container.appendChild(
      el("div", "empty-state", "还没有消息。试着让 Agent 算一个表达式、查北京的模拟天气，或者记一个待办。")
    );
    return;
  }
  for (const message of messages) {
    appendMessage(container, message);
  }
  container.scrollTop = container.scrollHeight;
}

function appendDetails(container, summary, content, className) {
  const details = el("details", `details-block ${className || ""}`);
  details.appendChild(el("summary", "", summary));
  details.appendChild(el("pre", "", content));
  container.appendChild(details);
  return details;
}

function appendMessage(container, message) {
  if (message.role === "user") {
    const row = el("div", "message user");
    row.appendChild(el("div", "bubble", message.content));
    container.appendChild(row);
    return;
  }

  if (message.role === "assistant" && message.tool_calls && message.tool_calls.length) {
    const row = el("div", "message assistant");
    const bubble = el("div", "bubble tool-call-bubble");
    bubble.appendChild(el("div", "bubble-label", "工具调用"));
    for (const call of message.tool_calls) {
      const args = prettyPayload(JSON.stringify(call.arguments));
      appendDetails(bubble, `🔧 ${call.name}`, args, "tool-call");
    }
    row.appendChild(bubble);
    container.appendChild(row);
    return;
  }

  if (message.role === "tool") {
    const row = el("div", "message assistant");
    let ok = true;
    try {
      ok = JSON.parse(message.content).ok !== false;
    } catch (error) {
      ok = true;
    }
    const bubble = el("div", "bubble result-bubble");
    appendDetails(
      bubble,
      `工具结果 · ${message.name || "tool"} ${ok ? "" : "（失败）"}`,
      prettyPayload(message.content),
      ok ? "tool-ok" : "tool-failed"
    );
    row.appendChild(bubble);
    container.appendChild(row);
    return;
  }

  if (message.role === "system") {
    const row = el("div", "message assistant");
    const bubble = el("div", "bubble result-bubble");
    appendDetails(bubble, "系统反馈", message.content, "system-feedback");
    row.appendChild(bubble);
    container.appendChild(row);
    return;
  }

  const row = el("div", "message assistant");
  row.appendChild(el("div", "bubble", message.content));
  container.appendChild(row);
}

function appendPendingBubble(content) {
  const container = $("messages");
  const empty = container.querySelector(".empty-state");
  if (empty) empty.remove();
  const userRow = el("div", "message user");
  userRow.appendChild(el("div", "bubble", content));
  container.appendChild(userRow);
  const thinking = el("div", "message assistant");
  thinking.id = "thinking";
  thinking.appendChild(el("div", "bubble pending", "思考中…"));
  container.appendChild(thinking);
  container.scrollTop = container.scrollHeight;
}

// ───────────────────────────── 发送消息 ─────────────────────────────

async function sendMessage() {
  const input = $("input");
  const content = input.value.trim();
  if (!content || state.busy || !state.currentId) return;

  const sessionId = state.currentId;
  state.busy = true;
  $("send").disabled = true;
  input.value = "";
  appendPendingBubble(content);

  try {
    const data = await api(
      `/api/sessions/${encodeURIComponent(sessionId)}/messages`,
      { method: "POST", body: JSON.stringify({ content }) }
    );
    await loadSessions();
    if (state.currentId === sessionId) {
      await loadDetail();
    }
    await loadTrace(data.run_id);
    if (data.termination_reason !== "final_answer") {
      showToast(`本轮结束：${terminationLabel(data.termination_reason)}`);
    }
  } catch (error) {
    if (state.currentId === sessionId) {
      await loadDetail();
    }
    input.value = content;
    showToast(`发送失败：${error.message}`);
  } finally {
    state.busy = false;
    $("send").disabled = false;
    input.focus();
  }
}

// ───────────────────────────── 待办 / Run / Trace ─────────────────────────────

function renderTodos() {
  const list = $("todo-list");
  list.replaceChildren();
  const todos = state.detail ? state.detail.todos : [];
  $("todo-count").textContent = todos.length ? `(${todos.length})` : "";
  if (!todos.length) {
    list.appendChild(el("li", "muted", "还没有待办"));
    return;
  }
  for (const todo of todos) {
    const item = el("li", todo.done ? "todo done" : "todo");
    item.appendChild(el("span", "todo-mark", todo.done ? "☑" : "☐"));
    const text = el("span", "todo-text");
    text.appendChild(el("span", "", todo.title));
    if (todo.due) text.appendChild(el("span", "todo-due", `截止：${todo.due}`));
    item.appendChild(text);
    list.appendChild(item);
  }
}

function renderRuns() {
  const list = $("run-list");
  list.replaceChildren();
  const runs = state.detail ? state.detail.runs : [];
  if (!runs.length) {
    list.appendChild(el("div", "muted", "还没有 Run"));
    return;
  }
  for (const run of runs) {
    const button = el("button", "run-item");
    button.type = "button";
    button.dataset.runId = run.id;
    button.title = `输入：${run.user_input}\n答复：${run.answer}`;
    button.appendChild(
      el(
        "span",
        "run-reason " + (run.termination_reason === "final_answer" ? "ok" : "warn"),
        terminationLabel(run.termination_reason)
      )
    );
    button.appendChild(el("span", "run-input", shortText(run.user_input, 30)));
    button.addEventListener("click", () => loadTrace(run.id));
    list.appendChild(button);
  }
}

async function loadTrace(runId) {
  try {
    const data = await api(`/api/runs/${encodeURIComponent(runId)}/trace`);
    $("trace-view").textContent = JSON.stringify(data.trace, null, 2);
    $("trace-run").textContent = data.run_id;
    for (const node of document.querySelectorAll(".run-item")) {
      node.classList.toggle("active", node.dataset.runId === data.run_id);
    }
  } catch (error) {
    showToast(`加载 Trace 失败：${error.message}`);
  }
}

// ───────────────────────────── 事件与启动 ─────────────────────────────

function bindEvents() {
  $("composer").addEventListener("submit", (event) => {
    event.preventDefault();
    sendMessage();
  });
  $("input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendMessage();
    }
  });
  $("new-session").addEventListener("click", async () => {
    const title = window.prompt("新会话标题", "新窗口");
    if (title === null) return;
    try {
      await createSession(title.trim() || "新会话");
    } catch (error) {
      showToast(`创建会话失败：${error.message}`);
    }
  });
  $("toggle-panel").addEventListener("click", () => {
    $("app").classList.toggle("panel-hidden");
  });
  window.addEventListener("hashchange", () => {
    const sessionId = sessionIdFromHash();
    if (sessionId && sessionId !== state.currentId) {
      selectSession(sessionId).catch((error) => showToast(error.message));
    }
  });
}

async function init() {
  bindEvents();
  try {
    await loadSessions();
    if (!state.sessions.length) {
      await createSession("默认会话");
      return;
    }
    const preferred = sessionIdFromHash();
    const exists = state.sessions.some((session) => session.id === preferred);
    await selectSession(exists ? preferred : state.sessions[0].id);
  } catch (error) {
    showToast(`初始化失败：${error.message}`);
  }
}

document.addEventListener("DOMContentLoaded", init);
