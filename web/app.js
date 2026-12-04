const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

fetch("/api/health").then((r) => r.json()).then((h) => {
  $("#health").textContent = h.llm ? "AI: " + h.model : "AI offline · heuristic mode";
  if (h.ffmpeg_problems && h.ffmpeg_problems.length) {
    $("#health").textContent += " · ffmpeg problem: " + h.ffmpeg_problems.join("; ");
    $("#health").style.color = "#e5484d";
  }
});

// ---------- file pickers with drag & drop
function picker(dropSel, listSel) {
  const drop = $(dropSel), input = drop.querySelector("input"), list = $(listSel);
  const render = () => {
    list.innerHTML = [...input.files].map((f) => `<li>${esc(f.name)} · ${(f.size / 1e6).toFixed(1)} MB${f.size > 1024 ** 3 ? ' <b class="bad">over 1 GB</b>' : ""}</li>`).join("");
  };
  input.addEventListener("change", render);
  ["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (ev) => { input.files = ev.dataTransfer.files; render(); });
}
picker("#drop-raw", "#list-raw");
picker("#drop-ref", "#list-ref");

// ---------- voice brief (browser speech recognition)
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
if (!SR) $("#mic").classList.add("hidden");
else {
  let rec = null;
  $("#mic").onclick = () => {
    if (rec) { rec.stop(); return; }
    rec = new SR(); rec.continuous = true; rec.interimResults = false;
    rec.onresult = (e) => { for (let i = e.resultIndex; i < e.results.length; i++) $("#brief").value += (($("#brief").value ? " " : "") + e.results[i][0].transcript); };
    rec.onend = () => { rec = null; $("#mic").classList.remove("on"); $("#mic").textContent = "🎙 Speak"; };
    rec.start(); $("#mic").classList.add("on"); $("#mic").textContent = "■ Stop";
  };
}

// ---------- create project
$("#form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  const fd = new FormData(ev.target);
  for (const k of ["references", "music", "logo"]) {
    const vals = fd.getAll(k).filter((f) => f && f.size);
    fd.delete(k); vals.forEach((v) => fd.append(k, v));
  }
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/projects");
  $("#go").disabled = true; $("#upload-progress").classList.remove("hidden");
  xhr.upload.onprogress = (e) => {
    const p = e.lengthComputable ? (100 * e.loaded) / e.total : 0;
    $("#upload-bar").style.width = p + "%"; $("#upload-text").textContent = `Uploading ${p.toFixed(0)}%`;
  };
  xhr.onload = () => {
    $("#go").disabled = false;
    if (xhr.status !== 200) { alert("Upload failed: " + xhr.responseText); return; }
    const { id } = JSON.parse(xhr.responseText);
    history.pushState({}, "", "?p=" + id); open(id);
  };
  xhr.onerror = () => { $("#go").disabled = false; alert("Network error during upload"); };
  xhr.send(fd);
});

// ---------- project view
let timer = null, shownIter = null, rating = null, lastStatus = null;
const STAGES = ["analysis", "directing", "rendering", "evaluating", "done"];

function open(id) {
  $("#create").classList.add("hidden"); $("#project").classList.remove("hidden");
  const tick = async () => {
    const r = await fetch(`/api/projects/${id}`); if (!r.ok) return;
    const p = await r.json(); draw(p);
    if (["ready", "review", "approved", "failed"].includes(p.status)) { clearInterval(timer); timer = null; }
  };
  tick(); timer = setInterval(tick, 2000);
  window._pid = id;
}

function draw(p) {
  const si = STAGES.indexOf(p.stage);
  document.querySelectorAll("#stepper div").forEach((d, i) => {
    const finished = ["ready", "review", "approved"].includes(p.status);
    d.classList.toggle("active", i === si && !finished);
    d.classList.toggle("done", i < si || finished);
  });
  $("#status-msg").innerHTML = (p.status === "failed" ? `<span class="bad">Failed: ${esc(p.error)}</span>` : esc(p.message))
    + (p.link_errors || []).map((e) => `<br><span class="warn">⚠ ${esc(e.url)}: ${esc(e.action)}</span>`).join("");
  $("#events").innerHTML = (p.events || []).slice().reverse().map((e) => `<li>${new Date(e.t * 1000).toLocaleTimeString()} · ${esc(e.msg)}</li>`).join("");
  $("#iters").innerHTML = (p.iterations || []).map((it) =>
    `<li data-n="${it.n}" title="Click to watch this version (and improve from it)"><b class="${it.score >= 90 && it.guardrails_passed ? "ok" : "warn"}">${it.score.toFixed(1)}</b> · ${esc(it.summary)}${it.feedback_round ? " · after feedback" : ""}${(it.warnings || []).length ? ` <span class="warn" title="${esc(it.warnings.join("\n"))}">⚠</span>` : ""}</li>`).join("");
  document.querySelectorAll("#iters li").forEach((li) => (li.onclick = () => showIteration(p, +li.dataset.n)));
  const a = p.analysis_summary;
  if (a) {
    const b = a.brief;
    $("#understanding").innerHTML = `<dl>
      <dt>Goal</dt><dd>${esc(b.goal)}</dd>
      <dt>Format</dt><dd>${esc(b.platform)} · ${b.target_duration ?? "?"}s · ${esc(b.aspect_ratio)} · hook by ${b.hook_deadline_s}s</dd>
      <dt>Tone / pacing</dt><dd>${esc((b.tone || []).join(", "))} ${esc(b.pacing)}</dd>
      <dt>Requirements we will check</dt><dd>${(b.explicit_requirements || []).map((x) => "• " + esc(x)).join("<br>")}</dd>
      <dt>Assumptions</dt><dd>${(b.assumptions || []).map((x) => "• " + esc(x)).join("<br>") || "—"}</dd>
      <dt>Gap vs. what you want</dt><dd>${(a.gaps.items || []).map((x) => "• " + esc(x)).join("<br>") || "—"}</dd>
      <dt>Footage</dt><dd>${a.raw.map((r) => esc(r.summary || r.file)).join("<br>")}</dd>
    </dl>`;
  }
  if (["ready", "review", "approved"].includes(p.status) && lastStatus !== p.status) {
    shownIter = null; showIteration(p, p.current_iteration || p.best_iteration, true);
    $("#feedback-card").classList.toggle("hidden", p.status === "approved");
    const sg = p.suggestions || [];
    $("#sugg-wrap").classList.toggle("hidden", !sg.length);
    $("#suggestions").innerHTML = sg.map((x) => `<li><label><input type="checkbox" value="${esc(x.id)}" checked> ${esc(x.fix)} <span class="hint">(${esc(x.id)}, ${x.score}/100)</span></label></li>`).join("");
  }
  if (p.status === "running") $("#feedback-card").classList.add("hidden");
  window._project = p;
  lastStatus = p.status;
}

async function showIteration(p, n, final = false) {
  if (shownIter === n) return; shownIter = n;
  const src = final ? `/api/projects/${p.id}/video?t=${Date.now()}` : `/api/projects/${p.id}/video?iteration=${n}`;
  $("#player-wrap").classList.remove("hidden");
  $("#player").src = src; $("#download").href = src;
  const it = p.iterations.find((x) => x.n === n);
  $("#score").textContent = `Iteration ${n} · score ${it.score.toFixed(1)} · ${it.size} · ${it.fps}fps · ${it.duration.toFixed(1)}s`;
  window._baseIter = n;
  $("#review-base").textContent = `Reviewing version ${n}. Improvements start from the version you are watching (click another one in Iterations to switch).`;
  const mc = it.music_credit;
  $("#music").innerHTML = !mc ? "No music" : mc.provider === "jamendo"
    ? `Music: “${esc(mc.title)}” by ${esc(mc.artist)} · <a href="${esc(mc.license)}" target="_blank" rel="noopener">licence</a>`
    : `Music: ${esc(mc.title)}${mc.note ? ` <span class="warn">· ${esc(mc.note)}</span>` : ""}${mc.sfx_cues ? ` · ${mc.sfx_cues} sound effects` : ""}`;
  const dm = it.director || {};
  $("#director").innerHTML = dm.mode === "claude" ? "Edited by the Claude director"
    : dm.mode ? `<span class="warn">Edited by the offline director: Claude was unavailable (${esc(dm.reason || "unknown")}). It can only follow simple notes like "music louder".</span>` : "";
  const fa = it.feedback_applied || [];
  $("#notes-applied").classList.toggle("hidden", !(it.notes || fa.length));
  $("#notes-list").innerHTML = (it.notes ? `<li class="hint">Your notes: “${esc(it.notes)}”</li>` : "") +
    fa.map((f) => `<li><b>${esc(f.note)}</b> → ${esc(f.change)}</li>`).join("");
  fetch(`/api/projects/${p.id}/iterations/${n}/script`).then((r) => r.json()).then((sc) => {
    const sk = sc.skills_used || [];
    $("#music").innerHTML += sk.length ? `<br>Editing skills used: ${sk.map((x) => `<span class="pill">${esc(x)}</span>`).join(" ")}` : "";
  }).catch(() => {});
  const r = await fetch(`/api/projects/${p.id}/iterations/${n}/eval`); const ev = await r.json();
  $("#checks").innerHTML = `<table class="checks">${ev.checks.map((c) => `<tr><td class="${c.passed ? "ok" : "bad"}">${c.passed ? "✓" : "✗"}</td><td><b>${esc(c.name)}</b> <span class="pill">${c.kind}</span><br><span class="hint">${esc(c.detail)}</span>${!c.passed && c.fix ? `<br><i>Fix: ${esc(c.fix)}</i>` : ""}</td><td>${Math.round(c.score)}</td></tr>`).join("")}</table>`;
}

// ---------- feedback
$("#stars").innerHTML = [1, 2, 3, 4, 5].map((i) => `<button type="button" data-v="${i}">★</button>`).join("");
document.querySelectorAll("#stars button").forEach((b) => (b.onclick = () => {
  rating = +b.dataset.v;
  document.querySelectorAll("#stars button").forEach((x) => x.classList.toggle("on", +x.dataset.v <= rating));
}));
$("#fb-send").onclick = async () => {
  const fd = new FormData();
  fd.append("text", $("#fb-text").value); fd.append("improve", "true");
  if (rating) fd.append("rating", rating);
  if (window._baseIter) fd.append("base_iteration", window._baseIter);
  const picked = [...document.querySelectorAll("#suggestions input:checked")].map((x) => x.value);
  fd.append("suggestions", picked.join(","));
  const r = await fetch(`/api/projects/${window._pid}/feedback`, { method: "POST", body: fd });
  if (!r.ok) { alert(await r.text()); return; }
  $("#fb-text").value = ""; lastStatus = "running"; $("#feedback-card").classList.add("hidden"); open(window._pid);
};
$("#approve").onclick = async () => {
  const fd = new FormData(); if (window._baseIter) fd.append("iteration", window._baseIter);
  if (rating) fd.append("rating", rating);
  const r = await fetch(`/api/projects/${window._pid}/approve`, { method: "POST", body: fd });
  if (!r.ok) { alert(await r.text()); return; }
  lastStatus = null; open(window._pid);
};

const pid = new URLSearchParams(location.search).get("p");
if (pid) open(pid);
