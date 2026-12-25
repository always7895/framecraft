"use strict";
// The token leaves the address bar and the history at once and lives in this variable only. After a reload, open the address of the terminal again.
const token = new URLSearchParams(location.hash.slice(1)).get("token") || "";
history.replaceState(null, "", location.pathname);

const $ = (id) => document.getElementById(id);
const say = (text, bad) => { $("status").textContent = text; $("status").className = bad ? "error" : ""; };
let mediaToken = "", current = null, was = "";

// Everything from files is untrusted and goes in as text, never as markup.
function el(tag, text, set = {}) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  return Object.assign(e, set);
}

async function api(path, body) {
  const r = await fetch(path, {
    method: body ? "POST" : "GET",
    headers: { "X-ReelForge-Token": token, ...(body && { "Content-Type": "application/json" }) },
    body: body && JSON.stringify(body),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error);
  return data;
}

const act = (fn) => async (...a) => { try { await fn(...a); } catch (e) { say(e.message, true); } };
const media = (file, version) => "/media?" + new URLSearchParams({ project: current.name, file, v: version, token: mediaToken });
const dirty = () => current && $("brief").value !== current.shown;

async function list() {
  const r = await api("/api/projects");
  mediaToken = r.media_token;
  $("projects").replaceChildren(...r.projects.map((name) => {
    const b = el("button", name, { type: "button", onclick: act(() => open(name)) });
    if (current && current.name === name) b.setAttribute("aria-current", "true");
    const li = el("li");
    li.append(b);
    return li;
  }));
  if (!r.projects.length) say("No folder with a brief.json here 此處沒有專案");
}

function figure(node, caption) {
  const f = el("figure");
  f.append(node, el("figcaption", caption));
  return f;
}

function hold(p) {
  $("hold").hidden = !p.publish;
  $("stale").hidden = !p.stale;
  $("folder").textContent = p.publish ? p.publish.folder : "";
  $("commands").textContent = p.publish ? p.publish.commands.join("\n") : "";
}

async function open(name, keepText) {
  if (!keepText && dirty() && current.name !== name) return say("Save or reload the brief first 請先儲存或重新載入企劃", true);
  const text = $("brief").value, unsaved = keepText && dirty();
  const p = await api("/api/project?" + new URLSearchParams({ name }));
  if (unsaved) p.shown = current.shown;  // a run only fills in what the brief left open, so saving over it loses nothing
  current = p;
  $("project").hidden = false;
  $("name").textContent = p.name;
  if (!unsaved) { $("brief").value = p.brief; p.shown = $("brief").value; } else $("brief").value = text;

  const films = ["film_A.mp4", "film_B.mp4", "draft_A.mp4", "draft_B.mp4", "autocut/vertical.mp4", "autocut/film.mp4"].filter((f) => f in p.files);
  $("films").replaceChildren(...films.map((f) => {
    const v = el("video", undefined, { src: media(f, p.files[f]), controls: true, preload: "metadata", playsInline: true });
    v.dataset.file = f;
    v.setAttribute("aria-label", f);
    return figure(v, f + (f.startsWith("draft") ? " (draft, not checked 草稿，未檢查)" : ""));
  }));
  if (!films.length) $("films").textContent = "No film yet 尚無成片";
  $("both").hidden = !("film_A.mp4" in p.files && "film_B.mp4" in p.files);

  hold(p);

  const stages = (p.report && p.report.stages) || [];
  $("stages").replaceChildren(...stages.map((s) => {
    const tr = el("tr");
    const waiting = Object.entries(s.waiting || {}).map(([k, v]) => k + ": " + v).join("; ");
    tr.append(el("td", s.name), el("td", s.status, { className: s.status }), el("td", [s.error_code, s.detail || waiting || s.note].filter(Boolean).join(" ")));
    return tr;
  }));
  const gates = [];
  for (const s of stages) for (const [v, f] of Object.entries(s.films || {})) {
    if (!f.technical) continue;
    const facts = ["encoder_used: " + (f.encoder_used || "libx264"), ...(f.fallback_reason ? ["fallback_reason: " + f.fallback_reason] : []),
      ...f.fails.map((x) => "FAIL " + x), ...f.warnings.map((x) => "warning: " + x)];
    gates.push(el("h4", "Film " + v), el("pre", facts.join("\n")));
    const png = "report_" + v + ".png";
    if (png in p.files) gates.push(el("img", undefined, { src: media(png, p.files[png]), alt: "Measurements of film " + v, loading: "lazy" }));
  }
  if (p.report) {
    const all = el("details");
    all.append(el("summary", "report.json"), el("pre", JSON.stringify(p.report, null, 1)));
    gates.push(all);
  }
  $("gates").replaceChildren(...gates);

  const covers = [];
  for (const [v, r] of Object.entries(p.covers)) for (const c of (r && r.covers) || [])
    covers.push(figure(el("img", undefined, { src: media("covers_" + v + "/" + c.file, c.frame), alt: "Cover " + c.rank + " of film " + v }), v + " " + c.rank + ", cover_s " + c.at_s));
  $("covers").replaceChildren(...covers);
  if (!covers.length) $("covers").textContent = "None yet; use the buttons above 尚無，請用上方按鈕產生";
  document.querySelectorAll("[data-variant]").forEach((b) => { b.hidden = !("film_" + b.dataset.variant + ".mp4" in p.files); });
  populateRerollShots(p.brief);
  $("reroll-note").textContent = "";
  $("bench-result").replaceChildren();
  const wf = await api("/api/workflows?" + new URLSearchParams({ name: p.name }));
  if ($("workflows-list")) {
    $("workflows-list").textContent = wf.workflows.length
      ? "Project ComfyUI workflows: " + wf.workflows.map((w) => w.name + " (" + w.nodes + " nodes)").join(", ")
      : "No project workflows in workflows/ (offline safe mode)";
  }
  await list();
}

function populateRerollShots(briefText) {
  const sel = $("reroll-shot");
  if (!sel) return;
  const opts = [];
  try {
    const parsed = JSON.parse(briefText);
    const hooks = Array.isArray(parsed.hooks) ? parsed.hooks : [];
    const shots = Array.isArray(parsed.shots) ? parsed.shots : [];
    hooks.forEach((h, idx) => {
      const sid = h.id || ("hook-" + (idx === 0 ? "a" : "b"));
      opts.push(el("option", sid + " (" + String(h.picture || "").slice(0, 32) + ")", { value: sid }));
    });
    shots.forEach((s, idx) => {
      const sid = s.id || ("shot-" + String(idx + 2).padStart(2, "0"));
      opts.push(el("option", sid + " (" + String(s.picture || "").slice(0, 32) + ")", { value: sid }));
    });
  } catch (_) {}
  sel.replaceChildren(...opts);
}

function renderBenchmark(data) {
  const box = $("bench-result");
  if (!box) return;
  const summary = el("p");
  summary.append(
    el("strong", data.verdict + " ", { className: data.verdict }),
    el("span", "track: " + data.track + " | forecast: " + ((data.forecast && data.forecast.status) || "UNVERIFIED")),
  );
  const table = el("table");
  const thead = el("thead");
  const hr = el("tr");
  ["Gate 閘門", "Status 狀態", "Detail 說明", "Advice 建議"].forEach((h) => hr.append(el("th", h)));
  thead.append(hr);
  const tbody = el("tbody");
  for (const g of data.gates || []) {
    const tr = el("tr");
    tr.append(el("td", g.id), el("td", g.status, { className: g.status }), el("td", g.detail || ""), el("td", g.advice || ""));
    tbody.append(tr);
  }
  table.append(thead, tbody);
  const wrap = el("div", undefined, { className: "scroll" });
  wrap.append(table);
  box.replaceChildren(summary, wrap);
}

async function jobs() {
  const rows = (await api("/api/jobs")).jobs, now = JSON.stringify(rows);
  if (now === was) return;
  const ended = was && JSON.parse(was).some((o) => ["queued", "running"].includes(o.state) && !rows.some((r) => r.job === o.job && r.state === o.state) && o.state === "running");
  was = now;
  $("jobs").replaceChildren(...rows.slice().reverse().map((j) => {
    const box = el("div"), line = el("p");
    line.append(el("span", j.project + ", " + j.action + ": "), el("span", j.state, { className: j.state }), " ");
    if (["queued", "running"].includes(j.state)) line.append(el("button", "Cancel 取消", { type: "button", onclick: act(async () => { await api("/api/cancel", { job: j.job }); await jobs(); }) }));
    box.append(line);
    if (j.log.length) box.append(el("pre", j.log.join("\n")));
    return box;
  }));
  if (ended && current) await open(current.name, true);
}

$("save").onclick = act(async () => {
  const text = $("brief").value;
  current.sha256 = (await api("/api/save", { project: current.name, text, sha256: current.sha256 })).sha256;
  current.shown = text;
  hold(await api("/api/project?" + new URLSearchParams({ name: current.name })));
  say("Saved 已儲存");
});
$("reload").onclick = act(async () => { $("brief").value = current.shown; await open(current.name); say("Reloaded 已重新載入"); });
document.querySelectorAll("[data-action]").forEach((b) => {
  b.onclick = act(async () => {
    if (dirty()) return say("Save the brief first 請先儲存企劃", true);
    await api("/api/run", { project: current.name, action: b.dataset.action, variant: b.dataset.variant || "A" });
    say("");
    await jobs();
  });
});
$("both").onclick = act(async () => {
  const pair = [...document.querySelectorAll('video[data-file^="film_"]')];
  pair.forEach((v, i) => { v.pause(); v.currentTime = 0; v.muted = i > 0; });
  await Promise.all(pair.map((v) => v.play()));
});
$("reroll-btn").onclick = act(async () => {
  if (!current) return;
  if (dirty()) return say("Save the brief first 請先儲存企劃", true);
  const shotId = $("reroll-shot").value;
  if (!shotId) return say("Select a shot first 請先選擇鏡頭", true);
  const payload = { project_dir: current.name, shot_id: shotId };
  const seedRaw = $("reroll-seed").value.trim();
  if (seedRaw !== "") payload.seed = Number(seedRaw);
  const promptRaw = $("reroll-prompt").value.trim();
  if (promptRaw !== "") payload.prompt_override = promptRaw;
  const r = await api("/api/reroll-shot", payload);
  $("reroll-note").textContent = "Rerolled " + r.shot_id + " (status: " + r.status + ", backup: " + r.backup + ")";
  say("Single-shot reroll queued (HOLD) 單鏡重抽已排程");
  await open(current.name, true);
  await jobs();
});
$("bench-btn").onclick = act(async () => {
  if (!current) return;
  say("Running 12-gate benchmark... 診斷中...");
  const r = await api("/api/benchmark", {
    project_dir: current.name,
    variant: $("bench-variant").value,
    track: $("bench-track").value,
  });
  renderBenchmark(r);
  say("Benchmark " + r.verdict + " (forecast: " + ((r.forecast && r.forecast.status) || "UNVERIFIED") + ")");
});

$("autocut-btn").onclick = act(async () => {
  if (!current) return;
  const r = await api("/api/autocut", {
    project: current.name,
    source: $("autocut-source").value.trim(),
    action: $("autocut-action").value,
    layout: $("autocut-layout").value,
  });
  say("Autocut queued (job #" + r.job + ", HOLD) 自動剪片已排程");
  await jobs();
});

async function refreshVram() {
  const b = $("vram-badge");
  if (!b) return;
  try {
    const v = await api("/api/vram");
    const mem = v.free_mib != null ? v.free_mib + " MiB free" : "CPU mode";
    b.textContent = "Tier: " + v.effective_local_tier + " | " + mem + " | ComfyUI: " + (v.comfy_local_online ? "online" : "offline");
  } catch (_) {}
}

act(async () => {
  if (!token) return say("Open the address that the terminal shows 請開啟終端機顯示的網址", true);
  await list();
  await refreshVram();
  const poll = async () => { try { await jobs(); } catch (e) { say(e.message, true); } setTimeout(poll, 1500); };
  poll();
  setInterval(refreshVram, 6000);
})();
