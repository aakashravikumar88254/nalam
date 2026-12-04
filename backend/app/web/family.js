// Nalam family page - a son or daughter follows their parent's health (app/api/family.py). No build step.
// Summaries only, never call transcripts. Every text from the server is escaped before it is shown.
"use strict";

const $app = document.getElementById("app");
const state = { me: null, current: null, v: null, calls: [] };
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const IST = { timeZone: "Asia/Kolkata" };
const fmtDay = (d) => new Date(d).toLocaleDateString("en-IN", { ...IST, weekday: "short", day: "numeric", month: "short" });
const fmtTime = (d) => new Date(d).toLocaleTimeString("en-IN", { ...IST, hour: "numeric", minute: "2-digit" });
const isToday = (d) => new Date(d).toLocaleDateString("en-IN", IST) === new Date().toLocaleDateString("en-IN", IST);
const when = (d) => `${isToday(d) ? "Today" : fmtDay(d)}, ${fmtTime(d)}`;
const LOGO = `<div class="logo"><svg viewBox="0 0 32 32"><rect width="32" height="32" rx="9" fill="var(--brand)"/><path d="M8 17h4l2-6 4 12 2-6h4" stroke="var(--brand-ink)" stroke-width="2.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>Nalam<span>Family</span></div>`;

function toast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg; t.classList.add("on");
  clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.remove("on"), 2600);
}
async function api(path, opts = {}) {
  const res = await fetch(path, {
    method: opts.method || "GET", credentials: "same-origin",
    headers: opts.body ? { "Content-Type": "application/json" } : {},
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  if (res.status === 401 && !path.endsWith("/login")) { state.me = null; renderLogin(); throw new Error("login"); }
  const data = res.headers.get("content-type")?.includes("json") ? await res.json() : null;
  if (!res.ok) throw new Error((data && typeof data.detail === "string" && data.detail) || res.statusText);
  return data;
}

// ---------- login ----------
function renderLogin() {
  $app.innerHTML = `<div class="login"><form class="card" id="login">
      ${LOGO}<p class="muted small">See how your parent is doing after each check-in call.</p>
      <label class="f">Your phone number<input name="phone" inputmode="tel" autocomplete="tel" placeholder="+91..." required></label>
      <label class="f">Password<input name="password" type="password" autocomplete="current-password" required></label>
      <button class="primary" style="width:100%">Log in</button>
      <p class="note">Demo data only - every person here is fictional.</p></form></div>`;
  document.getElementById("login").onsubmit = async (e) => {
    e.preventDefault();
    const f = new FormData(e.target);
    try {
      await api("/api/family/login", { method: "POST", body: { phone: f.get("phone"), password: f.get("password") } });
      await start();
    } catch (err) { toast(err.message); }
  };
}

// ---------- the parent's page ----------
const LEVEL_PILL = { 0: "ok", 1: "l1", 2: "l2", 3: "l3" };
const fmtValues = (v) => v.systolic != null ? `${v.systolic}/${v.diastolic}` : `${v.value}`;
function sparkline(points) {
  const ys = points.map((p) => p.values.systolic ?? p.values.value).filter((y) => typeof y === "number");
  if (ys.length < 2) return "";
  const lo = Math.min(...ys), hi = Math.max(...ys), span = hi - lo || 1;
  const xy = ys.map((y, i) => [(i / (ys.length - 1)) * 100, 40 - ((y - lo) / span) * 36]);
  return `<svg viewBox="0 0 100 44" preserveAspectRatio="none" aria-hidden="true"><polyline points="${xy.map((p) => p.join(",")).join(" ")}" vector-effect="non-scaling-stroke"/></svg>`;
}
function readingCard(k) {
  const last = k.points[k.points.length - 1];
  const status = last.status.replace(/_/g, " ");
  return `<div class="card reading"><div class="spread"><h3>${esc(k.name[0].toUpperCase() + k.name.slice(1))}</h3>
      <span class="pill ${LEVEL_PILL[Math.min(last.level, 3)]}">${esc(status === "normal" ? "in range" : status)}</span></div>
    <div class="val">${esc(fmtValues(last.values))}<small>${esc(k.unit)}</small></div>
    <div class="small muted">${esc(when(last.at))}${last.context ? ` · ${esc(last.context.replace(/_/g, " "))}` : ""}</div>
    ${sparkline(k.points)}<div class="small muted">Last ${k.points.length} readings</div></div>`;
}
function statusCard(d) {
  const p = d.patient, s = d.status;
  const onCall = state.calls.find((c) => c.patient_id === p.id);
  const lastCall = d.calls.find((c) => c.status === "completed");
  const today = lastCall && isToday(lastCall.at);
  const callLine = onCall ? `<span class="live-dot" aria-hidden="true"></span><b>Nalam is talking with ${esc(p.first_name)} right now</b>`
    : today ? `Checked in today at ${esc(fmtTime(lastCall.at))}`
    : `Next check-in today between ${esc(p.call_window[0])} and ${esc(p.call_window[1])}`;
  return `<div class="card hero ${esc(s.level)}">
    <div class="who">${esc(p.name)}, ${esc(p.age)} · ${esc(p.conditions.join(", "))} · ${esc(p.doctor)}</div>
    <div class="headline">${esc(s.headline)}</div><div>${esc(s.advice)}</div>
    <div class="when">${callLine}</div></div>`;
}
function tabletsCard(days) {
  const dot = (d) => !d.doses ? `<div class="dot" title="No record">–</div>`
    : `<div class="dot ${d.taken === d.doses ? "all" : "some"}" title="${d.taken} of ${d.doses} doses">${d.taken === d.doses ? "✓" : `${d.taken}/${d.doses}`}</div>`;
  const missed = days.reduce((a, d) => a + (d.doses - d.taken), 0);
  return `<div class="card"><div class="spread"><h2>Tablets this week</h2><span class="small muted">${missed ? `${missed} dose${missed > 1 ? "s" : ""} missed` : "none missed"}</span></div>
    <div class="week">${days.map((d) => `<div><div class="d">${esc(new Date(d.date).toLocaleDateString("en-IN", { weekday: "short" }))}</div>${dot(d)}</div>`).join("")}</div></div>`;
}
function renderParent(d) {
  const p = d.patient;
  const tabs = state.me.patients.length > 1 ? `<nav class="fam-tabs">${state.me.patients.map((x) =>
    `<a href="#${esc(x.id)}" class="${x.id === p.id ? "on" : ""}">${esc(x.name.split(" ")[0])}</a>`).join("")}</nav>` : "";
  const alerts = d.alerts.length ? d.alerts.map((a) => `<div class="item"><span class="pill ${LEVEL_PILL[a.level]}">${a.level >= 3 ? "Emergency" : "Doctor informed"}</span>
      ${esc(a.reason)}<div class="meta">${esc(when(a.at))} · ${a.doctor_has_seen ? "the doctor has looked at it" : "waiting for the doctor"}</div></div>`).join("")
    : `<div class="empty">Nothing in the last two weeks.</div>`;
  const symptoms = d.symptoms.map((x) => `<div class="item">${esc(x.description)}<div class="meta">since ${esc(fmtDay(x.since))} · ${esc(x.status === "better" ? "getting better" : "still there")} - asked about on the next call</div></div>`).join("");
  const questions = d.questions.map((q) => `<div class="item">“${esc(q.question)}”<div class="meta">asked ${esc(fmtDay(q.asked_at))}</div>
      ${q.doctor_reply ? `<div class="reply"><b>${esc(p.doctor)}:</b> ${esc(q.doctor_reply)}</div>` : `<div class="meta">${q.waiting ? "waiting for the doctor's answer" : ""}</div>`}</div>`).join("");
  const calls = d.calls.map((c) => `<div class="item"><div class="meta">${esc(when(c.at))}${c.helpline ? " · they called the helpline" : ""}${c.status === "in_progress" ? " · on the call now" : ""}</div>${esc(c.summary || (c.status === "in_progress" ? "Call in progress…" : "Summary being written…"))}</div>`).join("");
  $app.innerHTML = `<div class="fam">
    <div class="fam-top">${LOGO}<div class="row"><span class="small muted">${esc(state.me.name)}</span><button class="sm" id="logout">Log out</button></div></div>
    ${tabs}${statusCard(d)}
    ${d.readings.length ? `<div class="readings">${d.readings.map(readingCard).join("")}</div>` : ""}
    ${tabletsCard(d.tablets)}
    <div class="card"><h2>What the doctor was told</h2>${alerts}</div>
    ${symptoms ? `<div class="card"><h2>Being followed up</h2>${symptoms}</div>` : ""}
    ${questions ? `<div class="card"><h2>Questions for the doctor</h2>${questions}</div>` : ""}
    <div class="card"><h2>Recent check-in calls</h2>${calls || `<div class="empty">No calls yet.</div>`}</div>
    <p class="privacy">You see summaries of ${esc(p.first_name)}'s calls, not what was said word for word. Every person here is fictional.</p>
  </div>`;
  document.getElementById("logout").onclick = async () => { await api("/api/family/logout", { method: "POST" }); state.me = null; renderLogin(); };
}
async function show() {
  const id = location.hash.slice(1) || state.me.patients[0]?.id;
  if (!id) { $app.innerHTML = `<div class="fam"><div class="card empty">You are not listed as family for any patient.</div></div>`; return; }
  state.current = id;
  try { renderParent(await api(`/api/family/patients/${encodeURIComponent(id)}`)); }
  catch (e) { if (e.message !== "login") $app.innerHTML = `<div class="fam"><div class="card">Something went wrong: ${esc(e.message)}</div></div>`; }
}

// ---------- live: re-render when a call, reading or alert comes in ----------
async function poll() {
  if (!state.me || document.hidden) return;
  try {
    const d = await api("/api/family/live");
    const changed = (state.v !== null && d.v !== state.v)
      || JSON.stringify(d.calls.map((c) => c.conversation_id)) !== JSON.stringify(state.calls.map((c) => c.conversation_id));
    state.v = d.v;
    state.calls = d.calls;
    if (changed) { const y = window.scrollY; await show(); window.scrollTo(0, y); }
  } catch { /* try again next time */ }
}

async function start() {
  try { state.me = await api("/api/family/me"); } catch { return; }
  await poll();
  await show();
}
window.addEventListener("hashchange", () => state.me && show());
setInterval(poll, 4000);
start();
