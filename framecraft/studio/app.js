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
    headers: { "X-FrameCraft-Token": token, ...(body && { "Content-Type": "application/json" }) },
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

  const films = ["film_A.mp4", "film_B.mp4", "draft_A.mp4", "draft_B.mp4"].filter((f) => f in p.files);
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
  await list();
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

act(async () => {
  if (!token) return say("Open the address that the terminal shows 請開啟終端機顯示的網址", true);
  await list();
  const poll = async () => { try { await jobs(); } catch (e) { say(e.message, true); } setTimeout(poll, 1500); };
  poll();
})();
