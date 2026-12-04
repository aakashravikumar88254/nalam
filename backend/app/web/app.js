// Nalam doctor dashboard - a small single-page app on the FastAPI backend (app/api/dashboard.py). No build step.
// Everything shown comes from the API; every patient text (transcripts, notes) is escaped before it is shown.
"use strict";

const $app = document.getElementById("app");
const state = { me: null, counts: { alerts: 0, questions: 0 } };

// ---------- helpers ----------
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const enc = encodeURIComponent;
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
  if (res.status === 401 && !path.startsWith("/api/auth/login")) { state.me = null; location.hash = "#/login"; throw new Error("login"); }
  const data = res.headers.get("content-type")?.includes("json") ? await res.json() : null;
  if (!res.ok) throw new Error((data && (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail))) || res.statusText);
  return data;
}
const IST = { timeZone: "Asia/Kolkata" };
const fmtDate = (d) => d ? new Date(d).toLocaleDateString("en-IN", { ...IST, day: "numeric", month: "short" }) : "";
const fmtTime = (d) => d ? new Date(d).toLocaleTimeString("en-IN", { ...IST, hour: "numeric", minute: "2-digit" }) : "";
const fmtWhen = (d) => d ? `${fmtDate(d)}, ${fmtTime(d)}` : "-";
function ago(d) {
  if (!d) return "never";
  const m = Math.round((Date.now() - new Date(d)) / 60000);
  if (m < 0) return `in ${fmtWhen(d)}`;
  if (m < 60) return `${m} min ago`;
  if (m < 1440) return `${Math.round(m / 60)} h ago`;
  return `${Math.round(m / 1440)} d ago`;
}
const LEVEL = { 3: "Emergency", 2: "Doctor now", 1: "Report" };
const lvPill = (l) => `<span class="pill l${esc(l)}">L${esc(l)} · ${esc(LEVEL[l] || "")}</span>`;
const riskPill = (r) => `<span class="pill ${esc(r)}">${esc(r)} risk</span>`;
const num = (v) => (v == null ? "?" : Number.isInteger(v) ? v : Number(v).toFixed(1));
function fmtReading(r) {
  const vals = Object.values(r.values || {}).map(num).join("/");
  return `${vals} ${r.unit || ""}`.trim();
}
const KIND_NAME = { bp: "BP", sugar: "Sugar", weight: "Weight", pulse: "Pulse", spo2: "Oxygen", temperature: "Temperature", pain: "Pain", peak_flow: "Peak flow" };
const kindName = (k) => KIND_NAME[k] || k;
const LANG = { ta: "Tamil", en: "English", hi: "Hindi", te: "Telugu" };
function busy(btn, on) { if (btn) { btn.disabled = on; } }

// ---------- shell ----------
const NAV = [
  ["today", "Dashboard", "M4 4h7v7H4zM13 4h7v7h-7zM4 13h7v7H4zM13 13h7v7h-7z"],
  ["patients", "Patients", "M16 11a4 4 0 1 0-8 0 4 4 0 0 0 8 0M4 21a8 8 0 0 1 16 0"],
  ["alerts", "Alerts", "M12 3l9 16H3zM12 10v4M12 17v.01"],
  ["inbox", "Questions", "M4 5h16v11H8l-4 4z"],
  ["calls", "Calls", "M5 4h4l2 5-3 2a11 11 0 0 0 5 5l2-3 5 2v4a2 2 0 0 1-2 2A16 16 0 0 1 3 6a2 2 0 0 1 2-2"],
  ["report", "Daily report", "M6 3h9l4 4v14H6zM9 12h7M9 16h7"],
];
const icon = (d) => `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${d}"/></svg>`;
const initials = (name) => String(name || "?").replace(/^Dr\.?\s*/i, "").split(/\s+/).map((w) => w[0]).slice(0, 2).join("").toUpperCase();
const AV_COLORS = ["teal", "purple", "pink", "orange"];
const avatar = (name, cls = "") => `<span class="avatar ${cls}" style="background:var(--i-${AV_COLORS[[...String(name)].reduce((a, c) => a + c.charCodeAt(0), 0) % 4]})" aria-hidden="true">${esc(initials(name))}</span>`;
function shell(active, content) {
  const badge = (k) => k === "alerts" && state.counts.alerts ? `<span class="pill l3">${state.counts.alerts}</span>`
    : k === "inbox" && state.counts.questions ? `<span class="pill l2">${state.counts.questions}</span>` : "";
  const first = String(state.me?.name || "").replace(/^Dr\.?\s*/i, "").split(" ")[0];
  $app.innerHTML = `<div class="shell">
    <aside class="side">
      <div class="logo"><svg viewBox="0 0 32 32"><rect width="32" height="32" rx="9" fill="var(--brand)"/><path d="M8 17h4l2-6 4 12 2-6h4" stroke="var(--brand-ink)" stroke-width="2.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>Nalam<span>Care</span></div>
      <nav class="nav">${NAV.map(([k, label, d], i) => `${i === 4 ? "<hr>" : ""}<a href="#/${k}" class="${active === k ? "on" : ""}"><span class="row" style="gap:10px">${icon(d)}<span>${label}</span></span>${badge(k)}</a>`).join("")}</nav>
      <div class="who"><b>${esc(state.me?.name)}</b><br><span class="muted">${esc(state.me?.specialty)}</span><br>
        <a href="#" id="logout">Log out</a></div>
    </aside>
    <main id="main"><div class="bar"><div class="hello">Welcome back, Dr. ${esc(first)} 👋</div>
      <div class="bar-acts"><a class="ib" href="#/patients" title="Search patients" aria-label="Search patients">${icon("M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM21 21l-4.3-4.3")}</a>
        <a class="ib" href="#/alerts" title="Alerts" aria-label="Alerts">${icon("M6 8a6 6 0 1 1 12 0c0 7 3 8 3 8H3s3-1 3-8M10 20a2 2 0 0 0 4 0")}${state.counts.alerts ? `<span class="dot"></span>` : ""}</a>
        <span class="me">${avatar(state.me?.name)}<span>${esc(state.me?.name)}</span></span></div></div>
      <div id="live-banner" aria-live="polite"></div>
      ${content}</main></div>`;
  renderLiveBanner();
  document.getElementById("logout").onclick = async (e) => { e.preventDefault(); await api("/api/auth/logout", { method: "POST" }); state.me = null; location.hash = "#/login"; };
}
async function refreshCounts() {
  try {
    const o = await api("/api/overview");
    state.counts.alerts = Object.values(o.alerts_open).reduce((a, b) => a + b, 0);
    state.counts.questions = o.questions_waiting;
    return o;
  } catch { return null; }
}

// ---------- login ----------
function renderLogin() {
  $app.innerHTML = `<div class="login"><form class="card" id="lf">
    <div class="row" style="margin-bottom:12px"><svg viewBox="0 0 32 32" width="32" height="32"><rect width="32" height="32" rx="8" fill="var(--brand)"/><path d="M8 17h4l2-6 4 12 2-6h4" stroke="var(--brand-ink)" stroke-width="2.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
    <div><h1>Nalam</h1><div class="muted small">Doctor dashboard</div></div></div>
    <label class="f">Phone number<input name="phone" autocomplete="username" required placeholder="+91…"></label>
    <label class="f">Password<input name="password" type="password" autocomplete="current-password" required></label>
    <p id="lerr" class="small" style="color:var(--l3)"></p>
    <button class="primary" style="width:100%">Log in</button>
    <p class="note" style="margin-top:14px">Demo data only - every patient here is fictional.</p></form></div>`;
  document.getElementById("lf").onsubmit = async (e) => {
    e.preventDefault();
    const f = new FormData(e.target);
    try {
      const r = await api("/api/auth/login", { method: "POST", body: { phone: f.get("phone"), password: f.get("password") } });
      state.me = r.doctor; location.hash = "#/today";
    } catch (err) { document.getElementById("lerr").textContent = err.message; }
  };
}

// ---------- alerts (shared) ----------
function alertCard(a, opts = {}) {
  const told = (a.notified || []).map((n) => `${esc(n.to)} (${esc(n.channel)})`).join(", ");
  return `<div class="alert lv${esc(a.level)}" data-alert="${esc(a.id)}">
    <div class="body">
      <div class="row">${lvPill(a.level)} ${opts.patient !== false ? `<a href="#/patients/${esc(a.patient_id)}"><b>${esc(a.patient_name)}</b></a>` : ""}
        <span class="muted small">${esc(ago(a.created_at))} · ${esc(a.source.replace("_", " "))}</span>
        ${a.status !== "open" ? `<span class="pill">${esc(a.status)}</span>` : ""}</div>
      <div>${esc(a.reason)}</div>
      ${told && !opts.compact ? `<div class="small muted">Told: ${told}</div>` : ""}
      ${a.details?.sbar && !opts.compact ? `<details><summary class="small">SBAR note</summary><div class="sbar">${esc(a.details.sbar)}</div></details>` : ""}
      ${a.details?.doctor_note ? `<div class="small">Your note: ${esc(a.details.doctor_note)}</div>` : ""}
      ${a.conversation_id ? `<a class="small" href="#/calls/${esc(a.conversation_id)}">Open the call →</a>` : ""}
    </div>
    ${a.status === "open" ? `<div class="acts"><button class="sm" data-ack="${esc(a.id)}">Seen</button><button class="sm primary" data-resolve="${esc(a.id)}">Resolve</button></div>` : ""}
  </div>`;
}
function wireAlerts(root, after) {
  root.querySelectorAll("[data-ack],[data-resolve]").forEach((b) => b.onclick = async () => {
    const id = b.dataset.ack || b.dataset.resolve;
    const resolve = !!b.dataset.resolve;
    const note = resolve ? (prompt("Note for the record (optional) - what was done?") ?? null) : "";
    if (note === null) return;
    busy(b, true);
    try { await api(`/api/alerts/${id}/acknowledge`, { method: "POST", body: { resolve, note } }); toast(resolve ? "Alert resolved" : "Marked as seen"); after(); }
    catch (e) { toast(e.message); busy(b, false); }
  });
}

// ---------- today ----------
function readingChips(p) {
  const rs = Object.values(p.latest_readings || {});
  if (!rs.length) return `<span class="muted small">no readings</span>`;
  return rs.map((r) => `<span class="pill ${r.level >= 2 ? "l" + r.level : r.level === 1 ? "l1" : "ok"}" title="${esc(fmtWhen(r.measured_at))}">${esc(kindName(r.kind))} ${esc(fmtReading(r))}</span>`).join(" ");
}
function patientRows(list) {
  return list.map((p) => `<tr class="click" data-go="#/patients/${esc(p.id)}">
    <td><div class="who-cell">${avatar(p.name, "sm")}<div><b>${esc(p.name)}</b><div class="small muted">${esc(p.age)} · ${esc(LANG[p.language] || p.language)} · ${esc((p.conditions || []).join(", "))}</div>
      ${(p.badges || []).map((b) => `<span class="pill brand">${esc(b)}</span>`).join(" ")}${p.main_doctor ? ` <span class="pill" title="You treat them too; their main doctor gets the alerts">main: ${esc(p.main_doctor)}</span>` : ""}</div></div></td>
    <td>${p.max_alert_level ? lvPill(p.max_alert_level) + `<div class="small muted">${esc(p.open_alerts)} open</div>` : riskPill(p.risk_level)}</td>
    <td class="hide-sm"><div class="chips">${readingChips(p)}</div></td>
    <td class="hide-sm">${p.adherence_7d == null ? "-" : `<span class="pill ${p.adherence_7d >= 90 ? "ok" : p.adherence_7d >= 70 ? "l2" : "l3"}">${esc(p.adherence_7d)}%</span>`}</td>
    <td class="small nowrap">${esc(ago(p.last_contact))}${p.questions_waiting ? `<div><span class="pill l2">${esc(p.questions_waiting)} question</span></div>` : ""}</td></tr>`).join("");
}
function wireRows(root) { root.querySelectorAll("[data-go]").forEach((tr) => tr.onclick = () => (location.hash = tr.dataset.go)); }
const patientTable = (list) => `<div class="table-wrap"><table><thead><tr><th>Patient</th><th>Status</th><th class="hide-sm">Latest readings</th><th class="hide-sm">Tablets 7 d</th><th>Last call</th></tr></thead>
  <tbody>${patientRows(list) || `<tr><td colspan="5" class="empty">No patients</td></tr>`}</tbody></table></div>`;

async function renderToday() {
  const [o, alerts, pts] = await Promise.all([refreshCounts(), api("/api/alerts?status=open"), api("/api/patients")]);
  const urgent = alerts.filter((a) => a.level >= 2), report = alerts.filter((a) => a.level < 2);
  const calls = o?.calls_today || {};
  const done = calls.completed || 0, missed = (calls.no_answer || 0) + (calls.failed || 0), planned = calls.scheduled || 0;
  const total = done + missed + planned;
  const pct = (n) => (total ? (100 * n / total).toFixed(1) : 0) + "%";
  const top = urgent[0] ? pts.find((p) => p.id === urgent[0].patient_id) : pts[0];
  const tile = (cls, ic, label, value) => `<div class="tile"><span class="ic ${cls}">${icon(ic)}</span><div><small>${label}</small><b>${value}</b></div></div>`;
  shell("today", `<h1 class="big">Dashboard</h1>
    <div class="dash"><div>
      <div class="card"><div class="spread"><h2>Needs you now</h2><a href="#/alerts" class="small">View all alerts</a></div>
        <div id="urgent">${urgent.slice(0, 4).map((a) => alertCard(a, { compact: true })).join("") || `<div class="empty">Nothing urgent right now.</div>`}</div>
        ${urgent.length > 4 ? `<a href="#/alerts" class="small">+ ${urgent.length - 4} more urgent alerts</a>` : ""}
        ${report.length ? `<details><summary class="small muted">${report.length} for today's report</summary><div style="margin-top:8px">${report.map((a) => alertCard(a)).join("")}</div></details>` : ""}</div>
      <div class="card"><div class="spread"><h2>Patients</h2><a href="#/patients" class="small">View all</a></div>${patientTable(pts)}</div>
    </div><div>
      <div class="card"><div class="spread"><h2>Check-in calls today</h2><a href="#/calls" class="small">View all calls</a></div>
        <div class="seg" role="img" aria-label="${done} answered, ${missed} not reached, ${planned} still to call">
          <i class="a" style="width:${pct(done)}"></i><i class="b" style="width:${pct(missed)}"></i><i class="c" style="width:${pct(planned)}"></i></div>
        <div class="segnums"><div>Total<b>${total}</b></div><div>Answered<b>${done}</b></div><div>Not reached<b>${missed}</b></div><div>To call<b>${planned}</b></div></div></div>
      <div class="tiles">
        ${tile("red", "M12 3l9 16H3zM12 10v4M12 17v.01", "Emergencies", esc(o?.alerts_open?.["3"] || 0))}
        ${tile("orange", "M12 8v4l3 2M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18", "Need you today", esc(o?.alerts_open?.["2"] || 0))}
        ${tile("purple", "M4 5h16v11H8l-4 4z", "Questions waiting", esc(o?.questions_waiting || 0))}
        ${tile("teal", "M10.5 3.5a5 5 0 0 1 7 7l-7 7a5 5 0 0 1-7-7zM7 7l7 7", "Tablets taken 7 d", o?.adherence_7d == null ? "-" : `${esc(o.adherence_7d)}<i>%</i>`)}
      </div>
      <div class="cta"><small>Ask Nalam AI</small><h3>${top ? `Get a 30-second summary of ${esc(top.name.split(" ")[0])}` : "Ask about any patient"}</h3>
        <a class="btn" href="${top ? `#/patients/${esc(top.id)}/ask` : "#/patients"}">Open Ask AI</a>
        <svg class="deco" viewBox="0 0 120 120" aria-hidden="true"><circle cx="78" cy="40" r="22" fill="#b7f171" opacity=".9"/><rect x="30" y="56" width="34" height="34" rx="9" fill="#fff" opacity=".85" transform="rotate(-14 47 73)"/><circle cx="92" cy="88" r="14" fill="none" stroke="#a5a3f7" stroke-width="6"/><path d="M12 104h96" stroke="#2a9d8f" stroke-width="14" stroke-linecap="round" opacity=".7"/></svg></div>
    </div></div>`);
  wireAlerts(document.getElementById("main"), renderToday);
  wireRows(document.getElementById("main"));
}

async function renderPatients() {
  const pts = await api("/api/patients");
  shell("patients", `<div class="top"><div><h1>Patients</h1><div class="muted">${pts.length} under your care, most urgent first</div></div>
    <input id="q" placeholder="Search name or condition…" style="max-width:280px"></div>
    <div class="card" id="plist">${patientTable(pts)}</div>`);
  const draw = () => {
    const q = document.getElementById("q").value.toLowerCase();
    const f = pts.filter((p) => !q || p.name.toLowerCase().includes(q) || (p.conditions || []).join(" ").toLowerCase().includes(q));
    document.getElementById("plist").innerHTML = patientTable(f); wireRows(document.getElementById("plist"));
  };
  document.getElementById("q").oninput = draw; draw();
}

// ---------- charts ----------
function chart(def, readings) {
  const rs = readings.filter((r) => r.kind === def.kind);
  if (!rs.length) return `<div class="empty small">No ${esc(def.say?.en || def.kind)} readings in the last 30 days.</div>`;
  const W = 560, H = 190, L = 38, R = 10, T = 10, B = 24;
  const fields = def.fields || ["value"];
  const band = (def.levels?.["*"] || {})[fields[0]] || {};
  const vals = rs.flatMap((r) => fields.map((f) => r.values[f]).filter((v) => v != null));
  const marks = [band.low, band.target_high, band.high, band.target_low].filter((v) => v != null);
  let lo = Math.min(...vals, ...marks), hi = Math.max(...vals, ...marks);
  const pad = (hi - lo) * 0.12 || 5; lo -= pad; hi += pad;
  const t0 = new Date(rs[0].measured_at).getTime(), t1 = new Date(rs[rs.length - 1].measured_at).getTime();
  const x = (t) => L + (t1 === t0 ? (W - L - R) / 2 : ((t - t0) / (t1 - t0)) * (W - L - R));
  const y = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  const okLo = band.target_low ?? band.low ?? lo, okHi = band.target_high ?? band.high ?? hi;
  let svg = `<rect class="band" x="${L}" width="${W - L - R}" y="${y(okHi)}" height="${Math.max(0, y(okLo) - y(okHi))}"/>`;
  if (band.high != null) svg += `<rect class="hi" x="${L}" width="${W - L - R}" y="${T}" height="${Math.max(0, y(band.high) - T)}"/>`;
  const ticks = 4;
  for (let i = 0; i <= ticks; i++) {
    const v = lo + ((hi - lo) * i) / ticks;
    svg += `<g class="grid"><line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/></g><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${Math.round(v)}</text>`;
  }
  const days = [...new Set(rs.map((r) => fmtDate(r.measured_at)))];
  const step = Math.ceil(days.length / 6);
  rs.forEach((r, i) => {
    const d = fmtDate(r.measured_at);
    if (days.indexOf(d) % step === 0 && (i === 0 || fmtDate(rs[i - 1].measured_at) !== d))
      svg += `<text x="${x(new Date(r.measured_at).getTime())}" y="${H - 6}" text-anchor="middle">${esc(d)}</text>`;
  });
  fields.forEach((f, fi) => {
    const pts = rs.filter((r) => r.values[f] != null).map((r) => [x(new Date(r.measured_at).getTime()), y(r.values[f]), r]);
    svg += `<polyline class="${fi ? "ln2" : "ln"}" points="${pts.map((p) => p[0].toFixed(1) + "," + p[1].toFixed(1)).join(" ")}"/>`;
    pts.forEach(([px, py, r]) => {
      svg += `<circle class="${fi ? "pt2" : r.level >= 2 ? "pt bad" : "pt"}" cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${r.level >= 2 ? 4 : 3}"><title>${esc(fmtWhen(r.measured_at))}: ${esc(fmtReading(r))}${r.context ? " (" + esc(r.context.replace("_", " ")) + ")" : ""} - ${esc(r.status.replace("_", " "))}</title></circle>`;
    });
  });
  const last = rs[rs.length - 1];
  return `<div class="chart"><div class="spread"><h3>${esc(def.say?.en || def.kind)} <span class="muted small">${esc(def.unit || "")}</span></h3>
    <span class="pill ${last.level >= 2 ? "l" + last.level : last.level ? "l1" : "ok"}">latest ${esc(fmtReading(last))}</span></div>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(def.kind)} chart">${svg}</svg>
    <div class="legend">${fields.map((f, i) => `<span><i class="${i ? "b2" : ""}"></i>${esc(def.field_say?.[f] || f)}</span>`).join("")}<span><i class="band"></i>target range${fields.length > 1 ? " (" + esc(def.field_say?.[fields[0]] || fields[0]) + ")" : ""}</span></div></div>`;
}

// ---------- patient ----------
const TABS = [["overview", "Overview"], ["ask", "Ask AI"], ["medicines", "Medicines"], ["calls", "Calls"], ["plan", "Care plan"], ["about", "About & memory"], ["questions", "Questions"]];
async function renderPatient(id, tab = "overview") {
  const [p, readings] = await Promise.all([api(`/api/patients/${id}`), api(`/api/patients/${id}/readings?days=30`)]);
  await refreshCounts();
  const fam = p.family.map((f) => `${esc(f.name)} (${esc(f.relation)})`).join(", ");
  const head = `<div class="top"><div><a href="#/patients" class="small">← Patients</a><h1>${esc(p.name)}</h1>
      <div class="muted">${esc(p.age)} y · ${esc(p.gender || "")} · ${esc(LANG[p.language] || p.language)} · ${esc(p.conditions.join(", "))} · calls ${esc(p.call_window)}</div>
      <div class="chips" style="margin-top:6px">${riskPill(p.risk_level)}
        ${p.adaptations?.hearing ? `<span class="pill brand">hard of hearing</span>` : ""}${p.adaptations?.more_time ? `<span class="pill brand">needs time</span>` : ""}
        ${p.consent_given_at ? `<span class="pill ok">consent given</span>` : `<span class="pill l2">no consent yet</span>`}
        ${fam ? `<span class="pill">Family: ${fam}</span>` : ""}</div>
      ${p.care_team.length > 1 ? `<div class="small muted" style="margin-top:6px">Doctors: ${p.care_team.map((d) => `${esc(d.me ? "you" : d.name)} (${esc(d.treats || d.specialty)})`).join(" · ")}</div>` : ""}</div>
      <div class="row"><button id="callbtn">Schedule a call</button><button id="chk">Re-check trends</button></div></div>
    <nav class="tabs">${TABS.map(([k, l]) => `<a href="#/patients/${esc(id)}/${k}" class="${tab === k ? "on" : ""}">${l}${k === "questions" && p.tickets.some((t) => t.status === "open") ? " •" : ""}</a>`).join("")}</nav>`;
  const body = { overview: patientOverview, ask: patientAsk, medicines: patientMedicines, calls: patientCalls, plan: patientPlan, about: patientAbout, questions: patientQuestions }[tab] || patientOverview;
  shell("patients", head + `<div id="tab"></div>`);
  document.getElementById("callbtn").onclick = () => scheduleCall(p);
  document.getElementById("chk").onclick = async (e) => {
    busy(e.target, true);
    const r = await api(`/api/patients/${id}/check`, { method: "POST" });
    toast(r.new_alerts.length ? `${r.new_alerts.length} new alert(s)` : "No new trend alerts"); renderPatient(id, tab);
  };
  await body(p, readings, document.getElementById("tab"), () => renderPatient(id, tab));
}

function scheduleCall(p) {
  const d = document.createElement("dialog");
  d.innerHTML = `<form method="dialog"><h2>Schedule a call to ${esc(p.name)}</h2>
    <label class="f">When<select name="m"><option value="30">In 30 minutes</option><option value="120">In 2 hours</option><option value="1440">Tomorrow, same time</option></select></label>
    <label class="f">Reason (the agent sees it)<input name="r" value="Doctor asked for a check-in" maxlength="200"></label>
    <div class="row"><button value="cancel">Cancel</button><button class="primary" value="ok">Schedule</button></div></form>`;
  document.body.appendChild(d); d.showModal();
  d.onclose = async () => {
    if (d.returnValue === "ok") {
      const f = new FormData(d.querySelector("form"));
      try { await api(`/api/patients/${p.id}/schedule-call`, { method: "POST", body: { minutes_from_now: Number(f.get("m")), reason: f.get("r") } }); toast("Call scheduled"); }
      catch (e) { toast(e.message); }
    }
    d.remove();
  };
}

async function patientOverview(p, readings, el, again) {
  const plan = p.care_plan || { readings: [] };
  const kinds = new Set(readings.map((r) => r.kind));
  const defs = [...plan.readings, ...[...kinds].filter((k) => !plan.readings.some((d) => d.kind === k)).map((k) => ({ kind: k, say: { en: kindName(k) }, fields: Object.keys(readings.find((r) => r.kind === k).values), levels: {} }))];
  const openAlerts = p.alerts.filter((a) => a.status === "open");
  const usual = new Set(p.usual_signs || []);
  el.innerHTML = `
    ${openAlerts.length ? `<div class="card"><h2>Open alerts</h2>${openAlerts.map((a) => alertCard(a, { patient: false })).join("")}</div>` : ""}
    <div class="grid g2">${defs.map((d) => `<div class="card">${chart(d, readings)}</div>`).join("") || `<div class="card empty">No readings in the care plan.</div>`}</div>
    <div class="card"><h2>Symptoms</h2><div class="list">${p.symptoms.map((x) => `<div>
      <div class="spread"><div><b>${esc(x.description)}</b> <span class="pill ${x.status === "gone" ? "ok" : x.status === "better" ? "l1" : "l2"}">${esc(x.status)}</span>
        ${x.level ? lvPill(x.level) : ""} ${usual.has(x.category) ? `<span class="pill brand" title="Reported on several calls, never serious">usual for them</span>` : ""}
        <div class="small muted">${esc(x.severity)} · reported ${esc(fmtWhen(x.reported_at))}${x.last_checked_at ? ` · checked ${esc(ago(x.last_checked_at))}` : ""}</div></div>
        <div class="acts">${x.status !== "gone" ? `<button class="sm" data-sym="${esc(x.id)}" data-st="gone">Mark resolved</button>` : `<button class="sm" data-sym="${esc(x.id)}" data-st="open">Reopen</button>`}</div></div>
      ${x.sbar ? `<details><summary class="small">Nurse-style check (SBAR)</summary><div class="sbar">${esc(x.sbar)}</div></details>` : ""}
      ${(x.follow_ups || []).length ? `<div class="small muted">Follow-ups: ${x.follow_ups.map((f) => esc(`${fmtDate(f.at)} ${f.status}`)).join(" · ")}</div>` : ""}
    </div>`).join("") || `<div class="empty">No symptoms reported.</div>`}</div>
    <p class="note">Resolved symptoms are no longer asked about on calls. Reopen to have the agent follow it up again.</p></div>`;
  wireAlerts(el, again);
  el.querySelectorAll("[data-sym]").forEach((b) => b.onclick = async () => {
    busy(b, true);
    await api(`/api/symptoms/${b.dataset.sym}/status`, { method: "POST", body: { status: b.dataset.st } });
    toast(b.dataset.st === "gone" ? "Symptom resolved" : "Symptom reopened"); again();
  });
}

async function patientMedicines(p, readings, el, again) {
  const active = p.prescriptions.filter((r) => r.is_active), past = p.prescriptions.filter((r) => !r.is_active);
  const days = [...Array(14)].map((_, i) => { const d = new Date(Date.now() - (13 - i) * 864e5); return d.toLocaleDateString("en-CA", IST); });
  const rows = {};
  p.adherence.forEach((a) => { const k = `${a.drug} · ${a.slot}`; (rows[k] ||= {})[a.date] = a.taken; });
  el.innerHTML = `<div class="card"><div class="spread"><h2>Current medicines</h2><button class="primary sm" id="addrx">Add medicine</button></div>
    <div class="table-wrap"><table><thead><tr><th>Medicine</th><th>Dose</th><th>When</th><th class="hide-sm">Looks like / for</th><th>Prescribed by</th><th></th></tr></thead><tbody>
    ${active.map((r) => `<tr><td><b>${esc(r.drug)}</b>${r.instructions ? `<div class="small muted">${esc(r.instructions)}</div>` : ""}</td><td>${esc(r.dose)}</td>
      <td>${esc(r.slots.join(", ") || "as needed")}<div class="small muted">${esc(r.food_relation.replace("_", " "))}</div></td>
      <td class="hide-sm small">${esc(r.tablet_description)}<div class="muted">${esc(r.purpose)}</div></td>
      <td class="small">${r.mine ? "you" : esc(r.prescribed_by)}</td>
      <td>${r.mine ? `<div class="row"><button class="sm" data-change="${esc(r.id)}">Change</button><button class="sm danger" data-stop="${esc(r.id)}">Stop</button></div>` : `<span class="small muted" title="Only the prescribing doctor can change it">view only</span>`}</td></tr>`).join("") || `<tr><td colspan="6" class="empty">No active medicines</td></tr>`}
    </tbody></table></div>
    <p class="note">Changes are versioned: the old prescription is ended (kept in history) and the new one starts today. The agent never changes medicines - it only reads these back. Medicines from other doctors treating this patient are shown so you see the whole treatment; only the doctor who prescribed one can change or stop it.</p></div>
    <div class="card"><h2>Tablets taken - last 14 days</h2><div class="table-wrap">
      <div class="adh" style="grid-template-columns: minmax(140px,1fr) repeat(14, 22px)"><div></div>${days.map((d) => `<div class="muted" title="${esc(d)}">${esc(d.slice(8))}</div>`).join("")}
      ${Object.entries(rows).map(([k, v]) => `<div class="small">${esc(k)}</div>${days.map((d) => `<div class="c ${v[d] === true ? "t" : v[d] === false ? "m" : ""}" title="${esc(d)}: ${v[d] === true ? "taken" : v[d] === false ? "missed" : "no answer"}">${v[d] === true ? "✓" : v[d] === false ? "✗" : ""}</div>`).join("")}`).join("")}</div>
      ${Object.keys(rows).length ? "" : `<div class="empty">No answers recorded yet.</div>`}</div>
      <div class="legend" style="margin-top:8px"><span>✓ taken</span><span>✗ missed</span><span>empty = not asked</span></div></div>
    ${past.length ? `<div class="card"><h2>History</h2><div class="table-wrap"><table><tbody>${past.map((r) => `<tr><td>${esc(r.drug)}</td><td>${esc(r.dose)}</td><td class="small muted">${esc(r.start_date)} → ${esc(r.end_date || "")}</td><td class="small muted">${r.mine ? "you" : esc(r.prescribed_by)}</td></tr>`).join("")}</tbody></table></div></div>` : ""}`;
  const form = (old) => {
    const d = document.createElement("dialog");
    d.innerHTML = `<form method="dialog"><h2>${old ? "Change " + esc(old.drug) : "Add a medicine"}</h2>
      <label class="f">Medicine (English name)<input name="drug" required value="${esc(old?.drug || "")}"></label>
      <label class="f">Dose<input name="dose" required placeholder="500 mg, 1 tablet" value="${esc(old?.dose || "")}"></label>
      <div class="row">${["morning", "afternoon", "night"].map((sl) => `<label class="small"><input type="checkbox" name="slot" value="${sl}" ${old?.slots?.includes(sl) ? "checked" : ""}> ${sl}</label>`).join("")}</div>
      <label class="f">With food<select name="food">${["after_food", "before_food", "with_food", "any"].map((v) => `<option value="${v}" ${old?.food_relation === v ? "selected" : ""}>${v.replace("_", " ")}</option>`).join("")}</select></label>
      <label class="f">Looks like<input name="look" value="${esc(old?.tablet_description || "")}" placeholder="small white round tablet"></label>
      <label class="f">For<input name="purpose" value="${esc(old?.purpose || "")}" placeholder="for sugar"></label>
      <label class="f">Instructions<input name="instr" value="${esc(old?.instructions || "")}"></label>
      <div class="row"><button value="cancel" formnovalidate>Cancel</button><button class="primary" value="ok">Save</button></div></form>`;
    document.body.appendChild(d); d.showModal();
    d.onclose = async () => {
      if (d.returnValue === "ok") {
        const f = new FormData(d.querySelector("form"));
        try {
          await api(`/api/patients/${p.id}/prescriptions`, { method: "POST", body: { drug: f.get("drug"), dose: f.get("dose"), slots: f.getAll("slot"), food_relation: f.get("food"), tablet_description: f.get("look"), purpose: f.get("purpose"), instructions: f.get("instr"), replaces: old?.id || null } });
          toast("Prescription saved"); again();
        } catch (e) { toast(e.message); }
      }
      d.remove();
    };
  };
  document.getElementById("addrx").onclick = () => form(null);
  el.querySelectorAll("[data-change]").forEach((b) => b.onclick = () => form(active.find((r) => r.id === b.dataset.change)));
  el.querySelectorAll("[data-stop]").forEach((b) => b.onclick = async () => {
    if (!confirm("Stop this medicine from today? The agent will no longer ask about it.")) return;
    await api(`/api/prescriptions/${b.dataset.stop}/stop`, { method: "POST" }); toast("Medicine stopped"); again();
  });
}

const callTable = (rows, showPatient) => `<div class="table-wrap"><table><thead><tr><th>When</th>${showPatient ? "<th>Patient</th>" : ""}<th>Type</th><th>Status</th><th>Summary</th></tr></thead><tbody>
  ${rows.map((c) => `<tr class="click" data-go="#/calls/${esc(c.id)}"><td class="nowrap small">${esc(fmtWhen(c.started_at))}</td>
    ${showPatient ? `<td><b>${esc(c.patient_name)}</b></td>` : ""}<td class="small">${esc({ voice_outbound: "Check-in call", voice_inbound: "Helpline call", chat: "Chat" }[c.channel] || c.channel)}</td>
    <td><span class="pill ${c.status === "completed" ? "ok" : c.status === "scheduled" ? "l1" : c.status === "in_progress" ? "brand" : "l2"}">${esc(c.status.replace("_", " "))}</span>${c.max_alert_level ? " " + lvPill(c.max_alert_level) : ""}</td>
    <td class="small">${esc((c.summary || "").slice(0, 160))}${(c.summary || "").length > 160 ? "…" : ""}</td></tr>`).join("") || `<tr><td colspan="5" class="empty">No calls yet</td></tr>`}</tbody></table></div>`;

async function patientCalls(p, readings, el) {
  const rows = await api(`/api/patients/${p.id}/conversations`);
  el.innerHTML = `<div class="card"><h2>Calls and chats</h2>${callTable(rows, false)}</div>`;
  wireRows(el);
}

async function patientQuestions(p, readings, el, again) {
  el.innerHTML = `<div class="card"><h2>Questions to you</h2>${ticketList(p.tickets.map((t) => ({ ...t, patient_name: p.name, patient_id: p.id })), false)}</div>`;
  wireTickets(el, again);
}

async function patientAbout(p, readings, el, again) {
  const a = p.adaptations || {}, byDoc = new Set(a.set_by_doctor || []);
  const cm = Object.entries(a.cannot_measure || {});
  const kinds = (p.care_plan?.readings || []).map((r) => r.kind);
  el.innerHTML = `<div class="grid g2">
    <div class="card"><h2>What the agent remembers</h2>
      <div class="list">${p.care_notes.map((n) => `<div class="spread"><div>${esc(n.note)}<div class="small muted">${esc(n.source)} · ${esc(fmtDate(n.created_at))}</div></div>
        <button class="sm danger" data-del="${esc(n.id)}">Remove</button></div>`).join("") || `<div class="empty">Nothing yet - notes come from calls.</div>`}</div>
      <form id="nf" class="row" style="margin-top:8px"><input name="note" maxlength="200" placeholder="Add a note, e.g. Daughter takes the readings" required style="flex:1"><button class="primary">Add</button></form>
      <p class="note">Only facts the patient said are noted from calls. Remove anything wrong - the agent stops using it.</p></div>
    <div class="card"><h2>How the agent adapts</h2>
      <label class="row"><input type="checkbox" id="ad-hearing" ${a.hearing ? "checked" : ""}> Hard of hearing - slower voice, shorter sentences ${byDoc.has("hearing") ? `<span class="pill">set by you</span>` : a.hearing ? `<span class="pill">learned from calls</span>` : ""}</label>
      <label class="row" style="margin-top:6px"><input type="checkbox" id="ad-time" ${a.more_time ? "checked" : ""}> Needs time to answer - waits longer ${byDoc.has("more_time") ? `<span class="pill">set by you</span>` : a.more_time ? `<span class="pill">learned from calls</span>` : ""}</label>
      <h3 style="margin-top:14px">Readings they can't take</h3>
      <div class="list">${cm.map(([k, since]) => `<div class="spread"><span>${esc(kindName(k))} <span class="small muted">since ${esc(fmtDate(since))}</span></span><button class="sm" data-canmeasure="${esc(k)}">They can now</button></div>`).join("") || `<div class="empty small">None - every reading in the plan is asked for.</div>`}</div>
      <div class="row" style="margin-top:6px"><select id="cm-kind">${kinds.filter((k) => !a.cannot_measure?.[k]).map((k) => `<option value="${esc(k)}">${esc(kindName(k))}</option>`).join("")}</select><button id="cm-add" class="sm">Mark as can't take</button></div>
      <p class="note">What you set here is never changed by a call. Usual signs for this patient: ${(p.usual_signs || []).map(esc).join(", ") || "none"}.</p></div>
    <div class="card"><h2>Answers to your questions</h2>${p.care_answers.map((c) => `<div style="margin-bottom:8px"><div class="small muted">${esc(fmtWhen(c.call))}</div>
      ${c.answers.map((x) => `<div><b>${esc(x.ask)}:</b> ${esc(x.answer)} ${x.concern ? `<span class="pill l2">worrying</span>` : ""}</div>`).join("")}</div>`).join("") || `<div class="empty">No answers yet.</div>`}</div>
    <div class="card"><h2>Contact</h2><dl class="kv"><dt>Phone</dt><dd>${esc(p.phone)}</dd><dt>Language</dt><dd>${esc(LANG[p.language] || p.language)}</dd>
      <dt>Call window</dt><dd>${esc(p.call_window)}</dd><dt>Consent</dt><dd>${p.consent_given_at ? esc(fmtWhen(p.consent_given_at)) : "not yet"}</dd>
      ${p.family.map((f) => `<dt>${esc(f.relation)}</dt><dd>${esc(f.name)} · ${esc(f.phone)}${f.priority === 1 ? ` <span class="pill">called first</span>` : ""}</dd>`).join("")}</dl></div></div>`;
  el.querySelector("#nf").onsubmit = async (e) => {
    e.preventDefault();
    await api(`/api/patients/${p.id}/care-notes`, { method: "POST", body: { note: new FormData(e.target).get("note") } }); toast("Note added"); again();
  };
  el.querySelectorAll("[data-del]").forEach((b) => b.onclick = async () => { await api(`/api/care-notes/${b.dataset.del}`, { method: "DELETE" }); toast("Note removed"); again(); });
  const put = async (body, msg) => { await api(`/api/patients/${p.id}/adaptations`, { method: "PUT", body }); toast(msg); again(); };
  el.querySelector("#ad-hearing").onchange = (e) => put({ hearing: e.target.checked }, "Saved");
  el.querySelector("#ad-time").onchange = (e) => put({ more_time: e.target.checked }, "Saved");
  el.querySelectorAll("[data-canmeasure]").forEach((b) => b.onclick = () => put({ cannot_measure: { [b.dataset.canmeasure]: null } }, "The agent will ask for it again"));
  el.querySelector("#cm-add").onclick = () => { const k = el.querySelector("#cm-kind").value; if (k) put({ cannot_measure: { [k]: new Date().toISOString() } }, "The agent won't ask for it"); };
}

// ---------- care plan editor ----------
const BOUNDS = [["critical_low", "Emergency below"], ["low", "Doctor now below"], ["target_low", "Report below"], ["target_high", "Report above"], ["high", "Doctor now from"], ["critical_high", "Emergency from"]];
async function patientPlan(p, readings, el, again) {
  const [{ plan, source }, templates] = await Promise.all([api(`/api/patients/${p.id}/care-plan`), api("/api/care-plan-templates")]);
  const draw = () => {
    el.innerHTML = `<div class="card plan-edit"><div class="spread"><div><h2>Care plan</h2><div class="small muted">Now: ${esc(source)}. ${p.is_main_doctor ? "Saving creates a new version; the old one is kept." : `View only: the main doctor (${esc(p.care_team[0].name)}) changes the care plan.`}</div></div>
      <div class="row"><select id="tpl"><option value="">Add from a template…</option>${Object.entries(templates).map(([k, t]) => `<option value="${esc(k)}">${esc(t.name)}</option>`).join("")}</select><button class="primary" id="save">Save plan</button></div></div>
      <h3 style="margin-top:14px">Readings and limits</h3>
      ${plan.readings.map((r, ri) => `<div class="card" style="margin-bottom:10px"><div class="spread"><b>${esc(r.say?.en || r.kind)} <span class="muted small">${esc(r.unit)} · ${esc(r.how_often.replace("_", " "))}</span></b><button class="sm danger" data-rmread="${ri}">Remove</button></div>
        <div class="table-wrap"><table><thead><tr><th></th>${BOUNDS.map(([, l]) => `<th>${l}</th>`).join("")}</tr></thead><tbody>
        ${r.fields.map((f) => `<tr><td>${esc(r.field_say?.[f] || f)}</td>${BOUNDS.map(([b]) => `<td><input type="number" step="any" data-r="${ri}" data-f="${esc(f)}" data-b="${b}" value="${r.levels?.["*"]?.[f]?.[b] ?? ""}"></td>`).join("")}</tr>`).join("")}
        </tbody></table></div>
        ${Object.keys(r.levels || {}).filter((c) => c !== "*").map((c) => `<div class="small muted">Different limits when ${esc(c.replace("_", " "))}: ${esc(JSON.stringify(r.levels[c]))}</div>`).join("")}
        ${r.change ? `<div class="small muted">Alert when it rises ${esc(r.change.rise)} ${esc(r.unit)} in ${esc(r.change.days)} days.</div>` : ""}</div>`).join("") || `<div class="empty">No readings - add a template.</div>`}
      <h3>Warning signs</h3><p class="note">Listened for on every call (in any words). Level 1 = daily report, 2 = you are told now, 3 = emergency (108). Chest pain, breathing, fainting and stroke signs are always included.</p>
      <div class="table-wrap"><table><tbody>${plan.warning_signs.map((w, wi) => `<tr><td style="width:40%"><input data-w="${wi}" data-k="say" value="${esc(w.say)}"></td>
        <td><select data-w="${wi}" data-k="level">${[1, 2, 3].map((l) => `<option value="${l}" ${w.level === l ? "selected" : ""}>Level ${l} · ${LEVEL[l]}</option>`).join("")}</select></td>
        <td class="small muted">${esc(w.id)}</td><td><button class="sm danger" data-rmw="${wi}">Remove</button></td></tr>`).join("")}</tbody></table></div>
      <form id="addw" class="row" style="margin-top:6px"><input name="say" placeholder="New warning sign, e.g. swelling of the ankles" required style="flex:1"><select name="level" style="width:auto"><option value="1">Level 1</option><option value="2" selected>Level 2</option><option value="3">Level 3</option></select><button class="sm">Add</button></form>
      <h3 style="margin-top:14px">Your questions on every call</h3>
      ${plan.questions.map((q, qi) => `<div class="row" style="margin-bottom:6px"><input data-q="${qi}" data-k="ask" value="${esc(q.ask)}" style="flex:2"><input data-q="${qi}" data-k="concern_if" value="${esc(q.concern_if || "")}" placeholder="worrying if…" style="flex:1.4"><button class="sm danger" data-rmq="${qi}">Remove</button></div>`).join("")}
      <form id="addq" class="row"><input name="ask" placeholder="e.g. whether they used their inhaler today" required style="flex:2"><input name="concern" placeholder="worrying if… (optional)" style="flex:1.4"><button class="sm">Add</button></form>
      <h3 style="margin-top:14px">How to talk with them</h3><textarea id="talk" placeholder="e.g. Speaks slowly, prefers short questions">${esc(plan.talk_style || "")}</textarea>
      <label class="row small" style="margin-top:8px"><input type="checkbox" id="lu" ${plan.learn_usual !== false ? "checked" : ""}> Learn what is usual for this patient (a mild sign seen on many calls is still checked, but not alerted every time)</label>
      <p class="note" style="margin-top:10px">Template numbers are placeholders - please check every limit before relying on it.</p></div>`;
    el.querySelectorAll("[data-r]").forEach((i) => i.onchange = () => {
      const r = plan.readings[i.dataset.r]; r.levels ||= {}; r.levels["*"] ||= {}; r.levels["*"][i.dataset.f] ||= {};
      r.levels["*"][i.dataset.f][i.dataset.b] = i.value === "" ? null : Number(i.value);
    });
    el.querySelectorAll("[data-w]").forEach((i) => i.onchange = () => { plan.warning_signs[i.dataset.w][i.dataset.k] = i.dataset.k === "level" ? Number(i.value) : i.value; });
    el.querySelectorAll("[data-q]").forEach((i) => i.onchange = () => { plan.questions[i.dataset.q][i.dataset.k] = i.value; });
    el.querySelectorAll("[data-rmread]").forEach((b) => b.onclick = () => { plan.readings.splice(b.dataset.rmread, 1); draw(); });
    el.querySelectorAll("[data-rmw]").forEach((b) => b.onclick = () => { plan.warning_signs.splice(b.dataset.rmw, 1); draw(); });
    el.querySelectorAll("[data-rmq]").forEach((b) => b.onclick = () => { plan.questions.splice(b.dataset.rmq, 1); draw(); });
    el.querySelector("#addw").onsubmit = (e) => {
      e.preventDefault(); const f = new FormData(e.target);
      const id = String(f.get("say")).toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "").slice(0, 40) || "sign";
      plan.warning_signs.push({ id, say: f.get("say"), level: Number(f.get("level")) }); draw();
    };
    el.querySelector("#addq").onsubmit = (e) => {
      e.preventDefault(); const f = new FormData(e.target);
      plan.questions.push({ id: "q" + (Date.now() % 100000), ask: f.get("ask"), concern_if: f.get("concern") || "", sign: null }); draw();
    };
    el.querySelector("#tpl").onchange = (e) => {
      const t = templates[e.target.value]; if (!t) return;
      t.readings.forEach((r) => { if (!plan.readings.some((x) => x.kind === r.kind)) plan.readings.push(JSON.parse(JSON.stringify(r))); });
      t.warning_signs.forEach((w) => { if (!plan.warning_signs.some((x) => x.id === w.id)) plan.warning_signs.push({ ...w }); });
      t.questions.forEach((q) => { if (!plan.questions.some((x) => x.id === q.id)) plan.questions.push({ ...q }); });
      if (!plan.names.includes(t.name)) plan.names.push(t.name);
      toast(`Added ${t.name} - review, then save`); draw();
    };
    el.querySelector("#save").onclick = async (e) => {
      plan.talk_style = el.querySelector("#talk").value; plan.learn_usual = el.querySelector("#lu").checked;
      busy(e.target, true);
      try { const r = await api(`/api/patients/${p.id}/care-plan`, { method: "PUT", body: { plan } }); toast(`Care plan saved (version ${r.version})`); again(); }
      catch (err) { toast(err.message); busy(e.target, false); }
    };
    if (!p.is_main_doctor) el.querySelectorAll("input, select, textarea, button").forEach((x) => { x.disabled = true; });
  };
  draw();
}

// ---------- Ask AI: questions about this patient, answered from their records ----------
const ASK_PRESETS = [
  ["Summary", "Summarise this patient for me: how they are doing, what needs my attention, and what changed recently."],
  ["Last 7 days", "What changed in the last 7 days?"],
  ["Behaviour", "Give me a behaviour analysis: how they take their tablets, answer calls and take readings, how they seem on calls, and what helps or gets in the way."],
  ["All medicines", "Look at all their medicines from every doctor: anything worth checking (duplicates, interactions, clashing timing)?"],
];
const askHistory = {};   // patient id -> [{role, content}] for this page visit
async function patientAsk(p, readings, el) {
  const hist = (askHistory[p.id] ||= []);
  const draw = () => {
    el.innerHTML = `<div class="card"><h2>Ask about ${esc(p.name)}</h2>
      <p class="small muted">Answers come only from this patient's records (readings, tablets, calls, symptoms, alerts, medicines from every doctor). Check anything important in the charts before acting.</p>
      <div class="row" style="flex-wrap:wrap;margin:8px 0">${ASK_PRESETS.map(([l], i) => `<button class="sm" data-preset="${i}">${esc(l)}</button>`).join("")}</div>
      <div class="chat" id="askchat">${hist.map((m) => `<div class="msg ${m.role === "user" ? "patient" : "agent"}"><div class="who">${m.role === "user" ? "You" : "Assistant"}</div><div style="white-space:pre-wrap">${esc(m.content)}</div></div>`).join("") || `<div class="empty">Pick a button above or ask your own question.</div>`}</div>
      <form id="askf" class="row" style="margin-top:10px"><input id="askq" maxlength="1000" placeholder="e.g. Why is her weight going up?" style="flex:1" aria-label="Your question"><button class="primary">Ask</button></form></div>`;
    el.querySelectorAll("[data-preset]").forEach((b) => b.onclick = () => send(ASK_PRESETS[b.dataset.preset][1]));
    el.querySelector("#askf").onsubmit = (e) => { e.preventDefault(); const q = el.querySelector("#askq").value.trim(); if (q) send(q); };
  };
  const send = async (q) => {
    const history = hist.slice(-8);
    hist.push({ role: "user", content: q }); draw();
    el.querySelectorAll("button, input").forEach((x) => { x.disabled = true; });
    el.querySelector("#askchat").insertAdjacentHTML("beforeend", `<div class="msg agent small muted">Reading the records…</div>`);
    try {
      const r = await api(`/api/patients/${p.id}/assistant`, { method: "POST", body: { question: q, history } });
      hist.push({ role: "assistant", content: r.answer });
    } catch (e) { hist.pop(); toast(e.message); }
    draw();
  };
  draw();
}

// ---------- questions (tickets) ----------
const QUICK = ["Please keep taking it exactly as prescribed; we will discuss it at your next visit.",
  "Yes, that is fine.", "Please avoid it for now.", "Please come to the clinic this week so I can check."];
function ticketList(list, showPatient = true) {
  return `<div class="list">${list.map((t) => `<div data-ticket="${esc(t.id)}">
    <div class="spread"><div>${showPatient ? `<a href="#/patients/${esc(t.patient_id)}"><b>${esc(t.patient_name)}</b></a> · ` : ""}<span class="small muted">${esc(fmtWhen(t.created_at))}</span>
      ${t.reason === "medication_change_request" ? `<span class="pill l2">medicine change</span>` : ""}
      <span class="pill ${t.status === "open" ? "l2" : "ok"}">${esc(t.status)}</span></div>
      ${t.conversation_id ? `<a class="small" href="#/calls/${esc(t.conversation_id)}">Call →</a>` : ""}</div>
    <div style="margin:4px 0"><b>"${esc(t.question)}"</b></div>
    ${t.status === "open" ? `<div class="chips" style="margin-bottom:6px">${QUICK.map((q, i) => `<button class="sm" type="button" data-quick="${i}">${esc(q.slice(0, 38))}…</button>`).join("")}</div>
      <textarea placeholder="Your reply - the agent tells the patient on the next call" maxlength="1000"></textarea>
      <div class="row" style="margin-top:6px"><button class="primary sm" data-reply>Send reply</button><button class="sm" data-close>Close without reply</button></div>`
    : `<div class="small">Your reply: ${esc(t.doctor_reply || "(closed)")}${t.reply_told_at ? ` <span class="pill ok">told to patient</span>` : t.doctor_reply ? ` <span class="pill l1">told on next call</span>` : ""}</div>`}
  </div>`).join("") || `<div class="empty">No questions.</div>`}</div>`;
}
function wireTickets(root, after) {
  root.querySelectorAll("[data-ticket]").forEach((box) => {
    const id = box.dataset.ticket, ta = box.querySelector("textarea");
    box.querySelectorAll("[data-quick]").forEach((b) => b.onclick = () => { ta.value = QUICK[b.dataset.quick]; ta.focus(); });
    const send = box.querySelector("[data-reply]"), close = box.querySelector("[data-close]");
    if (send) send.onclick = async () => {
      if (!ta.value.trim()) return toast("Write a reply first");
      busy(send, true);
      try { await api(`/api/tickets/${id}/reply`, { method: "POST", body: { reply: ta.value } }); toast("Reply saved - the agent tells them on the next call"); after(); }
      catch (e) { toast(e.message); busy(send, false); }
    };
    if (close) close.onclick = async () => { await api(`/api/tickets/${id}/close`, { method: "POST" }); toast("Question closed"); after(); };
  });
}
async function renderInbox(view = "open") {
  const list = await api(`/api/tickets${view === "open" ? "?status=open" : "?status=answered"}`);
  await refreshCounts();
  shell("inbox", `<div class="top"><div><h1>Questions from patients</h1><div class="muted">What the agent could not answer from the prescription or the clinic guide.</div></div></div>
    <nav class="tabs"><a href="#/inbox" class="${view === "open" ? "on" : ""}">Waiting</a><a href="#/inbox/answered" class="${view !== "open" ? "on" : ""}">Answered</a></nav>
    <div class="card" id="tl">${ticketList(list)}</div>`);
  wireTickets(document.getElementById("tl"), () => renderInbox(view));
}

// ---------- alerts page ----------
async function renderAlerts(status = "open") {
  const list = await api(`/api/alerts?status=${enc(status)}`);
  await refreshCounts();
  shell("alerts", `<div class="top"><div><h1>Alerts</h1><div class="muted">Raised by code: reading limits, danger signs, symptom checks, trends, missed tablets.</div></div></div>
    <nav class="tabs">${["open", "acknowledged", "resolved", "all"].map((s) => `<a href="#/alerts/${s}" class="${status === s ? "on" : ""}">${s[0].toUpperCase() + s.slice(1)}</a>`).join("")}</nav>
    <div id="al">${list.map((a) => alertCard(a)).join("") || `<div class="card empty">No alerts.</div>`}</div>`);
  wireAlerts(document.getElementById("al"), () => renderAlerts(status));
}

// ---------- calls ----------
async function renderCalls() {
  const rows = await api("/api/calls?days=14");
  shell("calls", `<div class="top"><div><h1>Calls</h1><div class="muted">Last 14 days - check-ins, helpline calls, chats and scheduled calls.</div></div></div>
    <div class="card">${callTable(rows, true)}</div>`);
  wireRows(document.getElementById("main"));
}
async function renderCall(id) {
  const c = await api(`/api/conversations/${id}`);
  const ex = c.extracted || {};
  const list = (title, items) => items?.length ? `<h3>${title}</h3><ul>${items.map((x) => `<li>${esc(typeof x === "string" ? x : JSON.stringify(x))}</li>`).join("")}</ul>` : "";
  shell("calls", `<div class="top"><div><a href="#/patients/${esc(c.patient_id)}/calls" class="small">← ${esc(c.patient_name)}</a>
      <h1>${esc({ voice_outbound: "Check-in call", voice_inbound: "Helpline call", chat: "Chat" }[c.channel] || "Call")} · ${esc(fmtWhen(c.started_at))}</h1>
      <div class="chips">${c.status === "in_progress" ? `<span class="pill l3"><span class="live-dot" aria-hidden="true"></span> Live now</span>` : `<span class="pill">${esc(c.status.replace("_", " "))}</span>`}${c.risk_level ? riskPill(c.risk_level) : ""}${c.ended_at ? `<span class="pill">${Math.max(1, Math.round((new Date(c.ended_at) - new Date(c.started_at)) / 60000))} min</span>` : ""}</div></div></div>
    <div class="grid g2"><div>
      <div class="card"><h2>Summary</h2><p>${esc(c.summary || "No summary yet.")}</p>${list("Concerns", ex.concerns)}${list("Readings reported", ex.readings_reported)}${list("Symptoms", ex.symptoms)}${list("Their questions", ex.patient_questions)}
        ${ex.adherence ? `<div class="small"><b>Tablets:</b> ${esc(ex.adherence)}</div>` : ""}</div>
      ${c.alerts.length ? `<div class="card"><h2>What code raised in this call</h2>${c.alerts.map((a) => alertCard(a, { patient: false })).join("")}</div>` : ""}
      ${c.readings.length ? `<div class="card"><h2>Readings saved</h2><div class="chips">${c.readings.map((r) => `<span class="pill ${r.level >= 2 ? "l" + r.level : r.level ? "l1" : "ok"}">${esc(kindName(r.kind))} ${esc(fmtReading(r))}</span>`).join("")}</div><p class="note">Every number was read back to the patient and checked against their own words before it was saved.</p></div>` : ""}
      ${c.symptoms.length ? `<div class="card"><h2>Symptom checks</h2>${c.symptoms.map((x) => `<div><b>${esc(x.description)}</b> <span class="pill">${esc(x.severity)}</span>${x.sbar ? `<div class="sbar">${esc(x.sbar)}</div>` : ""}</div>`).join("")}</div>` : ""}
      ${c.care_answers.length ? `<div class="card"><h2>Your questions</h2>${c.care_answers.map((a) => `<div><b>${esc(a.ask)}:</b> ${esc(a.answer)} ${a.concern ? `<span class="pill l2">worrying</span>` : ""}</div>`).join("")}</div>` : ""}
      ${c.tickets.length ? `<div class="card"><h2>Questions sent to you</h2>${ticketList(c.tickets, false)}</div>` : ""}
    </div>
    <div class="card"><h2>Transcript</h2>${c.recording_url ? `<audio controls src="${esc(c.recording_url)}" style="width:100%;margin-bottom:10px"></audio>` : ""}
      <div class="chat${c.status === "in_progress" ? " live" : ""}">${c.messages.map((m) => `<div class="msg ${m.role === "patient" ? "patient" : "agent"}"><div class="who">${m.role === "patient" ? "Patient" : m.role === "agent" ? "Nalam" : "System"} · ${esc(fmtTime(m.at))}</div>${esc(m.text)}</div>`).join("") || `<div class="empty">No messages.</div>`}</div></div></div>`);
  wireAlerts(document.getElementById("main"), () => renderCall(id));
  wireTickets(document.getElementById("main"), () => renderCall(id));
}

// ---------- daily report ----------
async function renderReport(day) {
  const d = day || new Date().toLocaleDateString("en-CA", IST);
  const r = await api(`/api/report?day=${enc(d)}`);
  shell("report", `<div class="top"><div><h1>Daily report</h1><div class="muted">Everything raised on one day, by patient - including what did not need an SMS.</div></div>
      <div class="row"><input type="date" id="day" value="${esc(d)}" style="width:auto"><button onclick="window.print()">Print</button></div></div>
    ${r.patients.map((p) => `<div class="card"><div class="spread"><h2><a href="#/patients/${esc(p.patient_id)}">${esc(p.patient_name)}</a></h2><span class="muted small">${p.alerts.length} item(s)</span></div>
      ${p.alerts.map((a) => `<div style="margin-bottom:6px">${lvPill(a.level)} ${esc(a.reason)} <span class="small muted">${esc(fmtTime(a.created_at))} · ${esc(a.status)}</span></div>`).join("")}</div>`).join("") || `<div class="card empty">Nothing was raised on this day.</div>`}`);
  document.getElementById("day").onchange = (e) => (location.hash = `#/report/${e.target.value}`);
}

// ---------- live updates: the voice bot writes to the database while a call goes on ----------
const live = { v: null, calls: [] };
function renderLiveBanner() {
  const el = document.getElementById("live-banner");
  if (!el) return;
  el.innerHTML = live.calls.map((c) => `<a class="live-call" href="#/calls/${esc(c.conversation_id)}">
      <span class="live-dot" aria-hidden="true"></span><b>Live call</b> · ${esc(c.patient_name)}
      ${c.last_line ? `<span class="live-line">${c.last_line.role === "patient" ? "Patient" : "Nalam"}: ${esc(c.last_line.text)}</span>` : ""}
      <span class="live-open">Open →</span></a>`).join("");
}
const editing = () => ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)
  || document.querySelector("dialog[open]");
async function pollLive() {
  if (!state.me || document.hidden) return;
  try {
    const res = await fetch("/api/live", { credentials: "same-origin" });
    if (!res.ok) return;
    const d = await res.json();
    const changed = live.v !== null && d.v !== live.v;
    live.v = d.v;
    live.calls = d.calls;
    renderLiveBanner();
    if (changed && !editing()) {   // new words, a reading, an alert...: show it without a reload
      const y = window.scrollY;
      await refreshCounts();
      await route();
      window.scrollTo(0, y);
      const chat = document.querySelector(".chat.live");
      if (chat) chat.scrollTop = chat.scrollHeight;
    }
  } catch { /* offline for a moment: try again next time */ }
}
setInterval(pollLive, 3000);

// ---------- router ----------
async function route() {
  const parts = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  if (parts[0] === "login") return renderLogin();
  if (!state.me) {
    try { state.me = await api("/api/auth/me"); } catch { return; }
  }
  try {
    const [page, a, b] = parts;
    if (!page || page === "today") return await renderToday();
    if (page === "patients" && a) return await renderPatient(a, b);
    if (page === "patients") return await renderPatients();
    if (page === "alerts") return await renderAlerts(a || "open");
    if (page === "inbox") return await renderInbox(a === "answered" ? "answered" : "open");
    if (page === "calls" && a) return await renderCall(a);
    if (page === "calls") return await renderCalls();
    if (page === "report") return await renderReport(a);
    location.hash = "#/today";
  } catch (e) {
    if (e.message !== "login") { shell("", `<div class="card"><h2>Something went wrong</h2><p class="muted">${esc(e.message)}</p><a href="#/today">Back to Today</a></div>`); }
  }
}
window.addEventListener("hashchange", route);
route();
