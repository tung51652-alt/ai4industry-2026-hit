"use strict";

const el = (id) => document.getElementById(id);
const form = el("question-form");
const question = el("question");
const timeIds = ["typing-time", "waiting-time", "rag-time"];
const draftKey = "ai4i-typing-draft-v2";
const kindNames = {single_choice: "Một đáp án", multiple_choice: "Nhiều đáp án", true_false: "Đúng / Sai"};
const sample = [
  "Theo phần Modbus RTU của giáo trình, địa chỉ nào được dành riêng cho gửi đồng loạt?",
  "A. Giá trị 1",
  "B. Giá trị 0",
  "C. Giá trị 127",
  "D. Giá trị 247",
].join("\n");
let ready = false;
let preview = false;
let busy = false;
let composing = false;
let typingStarted = null;
let currentAnswer = "";
let draftTimer;

function seconds(ms) {
  return (ms / 1000).toLocaleString("vi-VN", {minimumFractionDigits: 2, maximumFractionDigits: 2}) + " s";
}

function saveDraft() {
  try {
    localStorage.setItem(draftKey, question.value);
  } catch {
    // The editor remains usable if browser storage is unavailable.
  }
}

function restoreDraft() {
  try {
    const draft = localStorage.getItem(draftKey);
    if (draft !== null) {
      question.value = draft;
      return;
    }
    const previous = JSON.parse(localStorage.getItem("ai4i-typing-draft-v1"));
    if (!previous?.question) return;
    const lines = [previous.question];
    if (previous.question_type === "true_false") lines.push("Đúng hay sai?");
    else {
      if (previous.question_type === "multiple_choice") lines.push("Chọn tất cả phương án đúng.");
      for (const letter of "ABCD") {
        if (previous.options?.[letter]?.trim()) lines.push(letter + ". " + previous.options[letter].trim());
      }
    }
    question.value = lines.join("\n");
    saveDraft();
  } catch {
    // An invalid draft can be replaced by typing a new question.
  }
}

function answerState(state, letters, detail, type = "") {
  el("answer-display").dataset.state = state;
  el("answer-letters").textContent = letters || "—";
  el("answer-detail").textContent = detail;
  const label = el("answer-kind");
  label.textContent = kindNames[type] || "";
  label.hidden = !label.textContent;
  currentAnswer = state === "done" ? letters : "";
  el("copy-answer").disabled = !currentAnswer;
  el("copy-answer").textContent = "Sao chép";
}

function clearResult() {
  answerState("empty", "", preview ? "Kết nối GPU để lấy đáp án." : "Đáp án sẽ hiện ở đây.");
  el("sources").hidden = true;
  for (const id of timeIds) el(id).textContent = "—";
}

function clearError() {
  el("form-error").hidden = true;
  question.removeAttribute("aria-invalid");
}

function updateEditing() {
  if (typingStarted === null) typingStarted = performance.now();
  clearError();
  if (el("answer-display").dataset.state !== "empty") clearResult();
  clearTimeout(draftTimer);
  draftTimer = setTimeout(saveDraft, 150);
}

function setBusy(value) {
  busy = value;
  question.readOnly = busy;
  el("new-question").disabled = busy;
  el("fill-example").disabled = busy;
  el("send-question").disabled = busy || !ready;
}

function newQuestion() {
  if (busy) return;
  clearTimeout(draftTimer);
  question.value = "";
  typingStarted = null;
  saveDraft();
  clearError();
  clearResult();
  question.focus();
}

async function refreshStatus() {
  if (busy) return;
  let status;
  try {
    const response = await fetch("/api/status", {signal: AbortSignal.timeout(6500)});
    status = await response.json();
  } catch {
    status = {state: "error", message: "Mất kết nối với backend."};
  }
  ready = status.state === "ready";
  const modeChanged = preview !== (status.mode === "preview");
  preview = status.mode === "preview";
  if (modeChanged && el("answer-display").dataset.state === "empty") clearResult();
  const connection = el("connection");
  connection.dataset.state = status.state;
  connection.title = status.message || "";
  el("connection-text").textContent = ready
    ? ({preview: "Chưa nối GPU", kaggle: "GPU Kaggle", offline: "GPU sẵn sàng"}[status.mode] || "Sẵn sàng")
    : (status.state === "loading" ? "Đang làm nóng GPU" : "Backend chưa sẵn sàng");
  el("fill-example").hidden = !preview;
  const label = preview ? "Kiểm tra đề" : "Gửi đề";
  el("send-label").textContent = label;
  el("send-shortcut").textContent = label;
  const note = el("mode-note");
  const message = preview ? "Xem thử thao tác nhập và nhận dạng đề."
    : (status.state === "error" ? status.message : "");
  note.hidden = !message;
  note.textContent = message || "";
  el("send-question").disabled = !ready || busy;
}

function inputError(message) {
  el("form-error").textContent = message;
  el("form-error").hidden = false;
  question.setAttribute("aria-invalid", "true");
  question.focus();
}

async function send() {
  if (busy || composing || !ready) return;
  clearError();
  const text = question.value.trim();
  if (!text) {
    inputError("Nhập nội dung câu hỏi.");
    return;
  }
  saveDraft();
  clearResult();
  setBusy(true);
  answerState("pending", "", preview ? "Đang nhận dạng đề…" : "Đang phân tích đề và trả lời…");
  const sentAt = performance.now();
  if (typingStarted !== null) el("typing-time").textContent = seconds(sentAt - typingStarted);
  if (!preview) el("waiting-time").textContent = seconds(0);
  const waiting = setInterval(() => {
    if (!preview) el("waiting-time").textContent = seconds(performance.now() - sentAt);
  }, 100);
  try {
    const response = await fetch("/api/answer", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text}), signal: AbortSignal.timeout(90000),
    });
    const result = await response.json();
    if (response.status === 400) {
      clearResult();
      inputError(result.error || "Kiểm tra lại nội dung đề.");
      return;
    }
    if (!response.ok) throw new Error(result.error || "Không lấy được đáp án.");
    if (result.path === "preview" && Object.hasOwn(kindNames, result.question_type)) {
      answerState("parsed", "", "Đã nhận dạng " + result.option_count + " phương án. Kết nối GPU để lấy đáp án.", result.question_type);
      return;
    }
    if (!Array.isArray(result.answers) || !Array.isArray(result.answer_texts)
        || result.answers.length !== result.answer_texts.length || !Object.hasOwn(kindNames, result.question_type)) {
      throw new Error("Backend trả về đáp án không hợp lệ.");
    }
    answerState("done", result.answers.join(", "), result.answer_texts.join(" · "), result.question_type);
    el("rag-time").textContent = seconds(result.rag_ms);
    if (result.pages?.length) {
      el("sources").textContent = "Trang PDF đã đọc " + result.pages.join(", ");
      el("sources").hidden = false;
    }
  } catch (err) {
    const message = err.name === "TimeoutError" ? "Đã hết thời gian chờ. Bạn có thể gửi lại." : err.message;
    answerState("error", "", message);
  } finally {
    clearInterval(waiting);
    if (!preview && el("form-error").hidden) el("waiting-time").textContent = seconds(performance.now() - sentAt);
    setBusy(false);
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  void send();
});
question.addEventListener("input", updateEditing);
document.addEventListener("compositionstart", () => { composing = true; });
document.addEventListener("compositionend", () => { composing = false; });
document.addEventListener("keydown", (event) => {
  if (event.isComposing || composing || event.keyCode === 229 || event.repeat) return;
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    void send();
  } else if (event.altKey && !event.ctrlKey && !event.metaKey && event.key.toLowerCase() === "n") {
    event.preventDefault();
    newQuestion();
  }
});
el("new-question").addEventListener("click", newQuestion);
el("fill-example").addEventListener("click", () => {
  newQuestion();
  question.value = sample;
  updateEditing();
  question.focus();
});
el("copy-answer").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(currentAnswer);
    el("copy-answer").textContent = "Đã sao chép";
  } catch {
    getSelection()?.selectAllChildren(el("answer-letters"));
  }
});
window.addEventListener("pagehide", saveDraft);
restoreDraft();
void refreshStatus();
setInterval(refreshStatus, 2500);
