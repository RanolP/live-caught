/** Ground-truth range editor: local video, a gapless timeline of labelled ranges, saved after every edit. */
import { Gt, GtRange, UNKNOWN, NOT_SINGING, STEP, fillGaps, indexAt, moveBoundary, setEdge, addRange, splitAt, relabel, mergeNotSinging, validate, exportGt, fmt, allReviewed, isSinging } from "./gt";
import { api, object, rows, textValue } from "./shared";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const video = $<HTMLVideoElement>("video"), picker = $<HTMLInputElement>("label"), select = $<HTMLSelectElement>("gt-list");
const zoomed = $<HTMLCanvasElement>("zoomed"), whole = $<HTMLCanvasElement>("whole"), approve = $<HTMLInputElement>("approve");
const WAVE_HZ = 50, MAX_SPAN = 1800, MIN_SPAN = 4;

interface Song { id: string; name: string; search: string }
interface SetlistEntry { index: number; title: string; artist: string; label?: string }
let gt: Gt | null = null;
let songs = new Map<string, Song>();
let wave = new Uint8Array();
let sel = 0;
let view = { start: 0, span: 120 };
let undo: string[] = [], redo: string[] = [];
let markedStart: number | null = null; // first press of "new range"
let draft: [number, number] | null = null; // range being drawn with shift+drag
let drag: { boundary: number; moved: boolean; from: number } | null = null;
let stale = true; // canvases need a redraw

const normal = (s: string) => s.normalize("NFKC").toLowerCase().replace(/\s+/g, "");
const setlist = () => (gt?.setlist ?? []) as SetlistEntry[];
const entryOf = (r: GtRange) => setlist().find((s) => s.index === r.setlist_index);
const nameOf = (r: GtRange) => {
  const s = entryOf(r);
  if (r.label === UNKNOWN) return s ? `${s.title} / ${s.artist} (not in DB)` : UNKNOWN;
  return songs.get(r.label)?.name ?? r.label;
};
const say = (text: string, bad = false) => { $("msg").textContent = text; $("msg").className = bad ? "bad" : ""; };

// ---------------------------------------------------------------- links: #gt=<video id>&t=2:58:46
/** The recording a link names and the time to open it at, in seconds; the time is h:mm:ss, m:ss or seconds. */
function link() {
  const q = new URLSearchParams(location.hash.slice(1)), t = /^\d+(:\d+){0,2}(\.\d+)?/.exec(q.get("t") ?? "");
  return { id: q.get("gt") ?? "", at: t ? t[0].split(":").reduce((sum, n) => sum * 60 + Number(n), 0) : null };
}
function visit(t: number | null) {
  if (!gt || t === null) return;
  sel = indexAt(gt, t); seek(t); setView(t - view.span / 2, view.span); render();
}
window.addEventListener("hashchange", () => {
  const to = link();
  if (!to.id || $("ground-truth").hidden) return;
  if (to.id === gt?.video_id) return visit(to.at);
  select.value = to.id;
  void open(to.id).catch((e) => say(String(e), true));
});

// ---------------------------------------------------------------- load and save
export async function listGroundTruth() {
  const [files, works] = await Promise.all([api("/gt"), api("/works?q=")]);
  songs = new Map(rows(works).map((v) => {
    const w = object(v), id = textValue(w.id), titles = Object.values(object(w.title)).flat().filter((t) => typeof t === "string");
    const name = `${titles.join(" / ")} - ${Array.isArray(w.artist_names) ? w.artist_names.join(", ") : ""}`;
    return [id, { id, name, search: normal(name) }];
  }));
  const keep = gt?.video_id ?? link().id;
  select.replaceChildren(new Option("Choose a recording", ""));
  for (const g of rows(files) as Gt[]) {
    const done = g.ranges.filter((r) => r.reviewed).length;
    select.add(new Option(`${g.streamer ?? ""} ${g.video_id} | ${g.split} | ${fmt(g.duration_s).slice(0, 4)} | ${done}/${g.ranges.length}`, g.video_id));
  }
  select.value = keep;
  if (!gt && select.value) await open(select.value);
}
select.onchange = () => { void open(select.value).catch((e) => say(String(e), true)); };

async function open(id: string) {
  await flush();
  if (unsaved) { select.value = gt!.video_id; return; } // the save error stays on screen
  if (!id) return;
  const loaded = await api("/gt/" + encodeURIComponent(id)) as Gt;
  if (select.value !== id) return;
  gt = loaded; fillGaps(gt);
  undo = []; redo = []; markedStart = null; wave = new Uint8Array();
  approve.checked = gt.pairing?.approved === true;
  $("app").hidden = false;
  const to = link();
  if (to.id !== id) history.replaceState(null, "", "#gt=" + encodeURIComponent(id));
  video.src = `/api/gt/${encodeURIComponent(id)}/media`;
  sel = Math.max(0, gt.ranges.findIndex((r) => !r.reviewed));
  render(); goTo(sel, "start");
  if (to.id === id) visit(to.at);
  say(gt.status === "confirmed" ? "Confirmed" : "Draft");
  select.blur();
  const bytes = await fetch(`/api/gt/${encodeURIComponent(id)}/wave`);
  if (bytes.ok && gt?.video_id === id) { wave = new Uint8Array(await bytes.arrayBuffer()); stale = true; }
}
video.onerror = () => say("Media did not load: " + (video.error?.message ?? ""), true);

let timer = 0, unsaved = false, saving: Promise<void> = Promise.resolve();
function changed() { unsaved = true; clearTimeout(timer); timer = window.setTimeout(() => void flush(), 500); }
function flush(): Promise<void> {
  clearTimeout(timer);
  return (saving = saving.then(async () => {
    if (!unsaved || !gt) return;
    const errors = validate(gt);
    if (errors.length) return say("Not saved: " + errors.join(", "), true);
    unsaved = false;
    try {
      await api("/gt/" + encodeURIComponent(gt.video_id), "PUT", JSON.parse(exportGt(gt, approve.checked)));
      const left = gt.ranges.filter((r) => !r.reviewed).length;
      say(allReviewed(gt) && approve.checked ? "Saved, confirmed" : `Saved, ${left} to check${approve.checked ? "" : ", setlist not approved"}`);
    } catch (e) { unsaved = true; say("Not saved: " + String(e), true); }
  }));
}
window.addEventListener("beforeunload", (e) => { if (unsaved) { void flush(); e.preventDefault(); } });
approve.onchange = () => { changed(); approve.blur(); };

/** Every edit goes through here, so every edit can be undone and is saved. */
function edit(change: (g: Gt) => void) {
  if (!gt) return;
  remember(); change(gt); finish();
}
const remember = () => { undo.push(JSON.stringify({ ranges: gt!.ranges, sel })); if (undo.length > 300) undo.shift(); redo = []; };
const finish = () => { sel = Math.max(0, Math.min(sel, gt!.ranges.length - 1)); render(); changed(); };
function travel(from: string[], to: string[]) {
  const state = from.pop();
  if (!gt || !state) return;
  to.push(JSON.stringify({ ranges: gt.ranges, sel }));
  ({ ranges: gt.ranges, sel } = JSON.parse(state)); finish();
}

// ---------------------------------------------------------------- moving around
const now = () => video.currentTime;
function seek(t: number) {
  video.currentTime = Math.max(0, Math.min(t, gt?.duration_s ?? 0));
  stale = true;
}
const inView = (t: number) => t >= view.start && t <= view.start + view.span;
function show(t: number) {
  if (!inView(t)) setView(t - view.span * 0.2, view.span);
}
function setView(start: number, span: number) {
  if (!gt) return;
  span = Math.max(MIN_SPAN, Math.min(span, MAX_SPAN, gt.duration_s));
  view = { span, start: Math.max(0, Math.min(start, gt.duration_s - span)) };
  stale = true;
}
function goTo(i: number, edge: "start" | "end") {
  if (!gt) return;
  sel = Math.max(0, Math.min(i, gt.ranges.length - 1));
  const r = gt.ranges[sel], t = r[edge];
  seek(edge === "start" ? t - 2 : Math.max(r.start, t - 4));
  if (t < view.start + view.span * 0.1 || t > view.start + view.span * 0.9) setView(t - view.span / 2, view.span);
  render();
}

// ---------------------------------------------------------------- commands
const label = (l: string) => edit((g) => {
  const r = g.ranges[sel], at = r.start;
  relabel(r, l); mergeNotSinging(g); sel = indexAt(g, at);
});
const edgeHere = (edge: "start" | "end") => edit((g) => { sel = setEdge(g, sel, edge, now()); });
function nudge(d: number) { // the boundary of the selected range nearest the playhead
  if (!gt) return;
  const r = gt.ranges[sel], k = Math.abs(now() - r.start) <= Math.abs(now() - r.end) ? sel - 1 : sel;
  if (k < 0 || k >= gt.ranges.length - 1) return;
  edit((g) => { seek(moveBoundary(g, k, g.ranges[k].end + d)); });
}
function newRange() {
  if (markedStart === null) { markedStart = now(); tools(); return; }
  const from = markedStart; markedStart = null;
  if (Math.abs(now() - from) < STEP) { tools(); return; }
  edit((g) => { sel = Math.max(0, addRange(g, from, now(), UNKNOWN)); });
  pick();
}
function check() {
  if (!gt) return;
  edit((g) => { g.ranges[sel].reviewed = true; });
  const after = gt.ranges.findIndex((r, i) => i > sel && !r.reviewed), any = after < 0 ? gt.ranges.findIndex((r) => !r.reviewed) : after;
  if (any >= 0) goTo(any, "start");
}
const pick = () => { picker.focus(); picker.select(); };

type Command = { name: string; key: string; codes: string[]; run: () => void; on?: () => boolean };
const commands: Command[] = [
  { name: "Play", key: "Space", codes: ["Space"], run: () => void (video.paused ? video.play() : video.pause()) },
  { name: "Start here", key: "I", codes: ["KeyI"], run: () => edgeHere("start") },
  { name: "End here", key: "O", codes: ["KeyO"], run: () => edgeHere("end") },
  { name: "New range", key: "A", codes: ["KeyA"], run: newRange, on: () => markedStart !== null },
  { name: "Split", key: "S", codes: ["KeyS"], run: () => edit((g) => { sel = splitAt(g, now()); }) },
  { name: "Song", key: "F", codes: ["KeyF", "Slash"], run: pick },
  { name: "Unknown song", key: "U", codes: ["KeyU"], run: () => label(UNKNOWN) },
  { name: "Not singing", key: "N", codes: ["KeyN", "Delete", "Backspace"], run: () => label(NOT_SINGING) },
  { name: "Checked, next", key: "Enter", codes: ["Enter", "NumpadEnter"], run: check },
  { name: "Hear start", key: "Q", codes: ["KeyQ"], run: () => goTo(sel, "start") },
  { name: "Hear end", key: "E", codes: ["KeyE"], run: () => goTo(sel, "end") },
  { name: "Boundary -0.1", key: ",", codes: ["Comma"], run: () => nudge(-STEP) },
  { name: "Boundary +0.1", key: ".", codes: ["Period"], run: () => nudge(STEP) },
  { name: "Undo", key: "Z", codes: ["KeyZ"], run: () => travel(undo, redo) },
  { name: "Redo", key: "Y", codes: ["KeyY"], run: () => travel(redo, undo) },
  ...[1, 1.5, 2].map((v, i) => ({ name: `${v}x`, key: String(i + 1), codes: ["Digit" + (i + 1)], run: () => { video.playbackRate = v; tools(); }, on: () => video.playbackRate === v })),
];
const clock = document.createElement("output");
const buttons = commands.map((c) => {
  const b = document.createElement("button"), k = document.createElement("kbd");
  b.type = "button"; k.textContent = c.key; b.append(c.name, k);
  b.onclick = () => { c.run(); tools(); };
  b.onpointerdown = (e) => e.preventDefault(); // a mouse click leaves the keyboard with the editor
  return b;
});
$("tools").append(clock, ...buttons);
function tools() { commands.forEach((c, i) => buttons[i].classList.toggle("on", c.on?.() ?? false)); stale = true; }

// e.code, not e.key: the shortcuts have to work while the Korean input method is on.
document.addEventListener("keydown", (e) => {
  const at = e.target as HTMLElement;
  if (!gt || $("ground-truth").hidden || at === picker || at === select || e.altKey) return;
  if (at.tagName === "INPUT" || (at.tagName === "BUTTON" && (e.code === "Enter" || e.code === "Space"))) return;
  if (e.ctrlKey || e.metaKey) {
    if (e.code !== "KeyZ" && e.code !== "KeyY") return;
    e.preventDefault();
    if (e.code === "KeyY" || e.shiftKey) travel(redo, undo); else travel(undo, redo);
    return;
  }
  const step = e.shiftKey ? 0.1 : 2;
  const move: Record<string, () => void> = {
    ArrowLeft: () => { seek(now() - step); show(now()); }, ArrowRight: () => { seek(now() + step); show(now()); },
    KeyJ: () => { seek(now() - 10); show(now()); }, KeyL: () => { seek(now() + 10); show(now()); },
    ArrowUp: () => goTo(sel - 1, "start"), ArrowDown: () => goTo(sel + 1, "start"),
    Escape: () => { markedStart = null; tools(); },
  };
  const run = move[e.code] ?? commands.find((c) => c.codes.includes(e.code))?.run;
  if (!run || (e.repeat && !move[e.code] && e.code !== "Comma" && e.code !== "Period")) return;
  e.preventDefault(); e.stopPropagation(); run(); tools();
}, true);

// ---------------------------------------------------------------- label picker: this setlist first, then the catalog
type Option_ = { text: string; note: string; used?: boolean; choose: () => void };
let options: Option_[] = [], active = 0;
function fillOptions() {
  if (!gt) return;
  const typing = document.activeElement === picker && picker.value !== nameOf(gt.ranges[sel]);
  const q = typing ? normal(picker.value) : "";
  const set = (l: string, index?: number) => edit((g) => {
    const r = g.ranges[sel], at = r.start;
    relabel(r, l, index); mergeNotSinging(g); sel = indexAt(g, at);
  });
  const placed = new Set(gt.ranges.map((r) => r.setlist_index));
  options = [
    ...setlist().filter((s) => normal(s.title + s.artist + (songs.get(s.label ?? "")?.name ?? "")).includes(q)).map((s) => ({
      text: `${s.title} / ${s.artist}`, note: `setlist ${s.index + 1}${s.label && s.label !== UNKNOWN ? "" : ", not in DB"}`,
      used: placed.has(s.index), choose: () => set(s.label ?? UNKNOWN, s.index),
    })),
    ...(q ? [...songs.values()].filter((s) => s.search.includes(q)).slice(0, 60).map((s) => ({ text: s.name, note: "DB", choose: () => set(s.id) })) : []),
    { text: UNKNOWN, note: "U", choose: () => label(UNKNOWN) }, { text: NOT_SINGING, note: "N", choose: () => label(NOT_SINGING) },
  ];
  // Untyped Enter keeps the current setlist song, or takes the next unplaced one for a range without a song.
  const r = gt.ranges[sel], here = r.setlist_index, open = r.label === UNKNOWN || r.label === NOT_SINGING;
  active = q ? 0 : setlist().findIndex((s) => here === undefined ? open && !placed.has(s.index) : s.index === here);
  $("options").replaceChildren(...options.map((o, i) => {
    const li = document.createElement("li"), note = document.createElement("small");
    li.textContent = o.text; note.textContent = o.note; li.append(note);
    li.classList.toggle("used", !!o.used); li.classList.toggle("on", i === active);
    li.onpointerdown = (e) => e.preventDefault();
    li.onclick = () => { o.choose(); picker.blur(); };
    return li;
  }));
  $("options").children[active]?.scrollIntoView({ block: "nearest" });
}
picker.oninput = fillOptions;
picker.onblur = () => render();
picker.onkeydown = (e) => {
  if (e.isComposing) return;
  if (e.key === "Escape") { e.preventDefault(); picker.blur(); }
  if (e.key === "Enter") { e.preventDefault(); options[active]?.choose(); picker.blur(); }
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    const list = $("options").children;
    list[active]?.classList.remove("on");
    active = e.key === "ArrowDown" ? (active + 1) % options.length : active > 0 ? active - 1 : options.length - 1;
    list[active].classList.add("on"); list[active].scrollIntoView({ block: "nearest" });
  }
};

function render() {
  if (!gt) return;
  const list = $("ranges");
  list.replaceChildren(...gt.ranges.map((r, i) => {
    const li = document.createElement("li"), t = document.createElement("time"), n = document.createElement("span"), d = document.createElement("small");
    li.className = (i === sel ? "cur " : "") + (isSinging(r) ? "" : "ns");
    t.textContent = fmt(r.start); n.textContent = nameOf(r); n.title = n.textContent;
    d.textContent = `${(r.end - r.start).toFixed(1)}s ${r.reviewed ? "✓" : "·"}`;
    li.append(t, n, d); li.onclick = () => goTo(i, "start");
    return li;
  }));
  const on = list.children[sel] as HTMLElement | undefined;
  if (on) list.scrollTop = on.offsetTop - list.offsetTop - list.clientHeight / 2;
  if (document.activeElement !== picker) picker.value = nameOf(gt.ranges[sel]);
  fillOptions(); tools();
}

// ---------------------------------------------------------------- timeline
const hue = (s: string) => { let h = 0; for (const c of s) h = (h * 31 + c.charCodeAt(0)) % 360; return h; };
const dark = matchMedia("(prefers-color-scheme:dark)");
const fillOf = (r: GtRange, alpha: number) => r.label === NOT_SINGING ? "transparent"
  : r.label === UNKNOWN ? `rgb(128 128 140 / ${alpha})` : `hsl(${hue(r.label)} 65% ${dark.matches ? 60 : 45}% / ${alpha})`;

function surface(c: HTMLCanvasElement) {
  const k = devicePixelRatio, w = c.clientWidth, h = c.clientHeight;
  if (c.width !== Math.round(w * k) || c.height !== Math.round(h * k)) { c.width = Math.round(w * k); c.height = Math.round(h * k); }
  const g = c.getContext("2d")!;
  g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, w, h);
  return { g, w, h };
}
function draw() {
  if (!gt) return;
  const css = getComputedStyle(document.documentElement), color = (n: string) => css.getPropertyValue(n).trim();
  const { g, w, h } = surface(zoomed), x = (t: number) => (t - view.start) / view.span * w;
  const RULER = 18, NAMES = 22, mid = RULER + NAMES + (h - RULER - NAMES) / 2, amp = (h - RULER - NAMES) / 2 - 4;
  g.font = "12px system-ui"; g.textBaseline = "middle";
  const tick = [0.5, 1, 2, 5, 10, 30, 60, 120, 300].find((s) => s / view.span * w > 80) ?? 600;
  for (let t = Math.ceil(view.start / tick) * tick; t < view.start + view.span; t += tick) {
    g.fillStyle = color("--line"); g.fillRect(x(t), 0, 1, RULER);
    g.fillStyle = color("--mut"); g.fillText(tick < 1 ? fmt(t) : fmt(t).slice(0, -2), x(t) + 4, RULER / 2);
  }
  gt.ranges.forEach((r, i) => {
    const a = Math.max(-2, x(r.start)), b = Math.min(w + 2, x(r.end));
    if (b < 0 || a > w) return;
    g.fillStyle = fillOf(r, i === sel ? 0.4 : 0.2); g.fillRect(a, RULER, b - a, h - RULER);
    if (i === sel) { g.strokeStyle = color("--acc"); g.lineWidth = 2; g.strokeRect(a + 1, RULER + 1, b - a - 2, h - RULER - 2); }
    g.save(); g.beginPath(); g.rect(a, RULER, b - a - 4, NAMES); g.clip();
    g.fillStyle = isSinging(r) ? color("--fg") : color("--mut");
    g.fillText((r.reviewed ? "✓ " : "") + nameOf(r), Math.max(a, 0) + 6, RULER + NAMES / 2); g.restore();
  });
  g.fillStyle = color("--mut");
  const per = view.span * WAVE_HZ / w;
  for (let px = 0; px < w; px++) {
    const from = Math.floor(view.start * WAVE_HZ + px * per), to = Math.max(from + 1, Math.floor(view.start * WAVE_HZ + (px + 1) * per));
    let m = 0;
    for (let i = from; i < to && i < wave.length; i++) if (wave[i] > m) m = wave[i];
    const y = Math.max(0.5, m / 255 * amp); g.fillRect(px, mid - y, 1, 2 * y);
  }
  g.fillStyle = color("--fg");
  for (const r of gt.ranges.slice(1)) if (x(r.start) >= 0 && x(r.start) <= w) g.fillRect(x(r.start) - 1, RULER, 2, h - RULER);
  const open_: [number, number] | null = draft ?? (markedStart === null ? null : [markedStart, now()]);
  if (open_) { g.fillStyle = "rgb(225 29 72 / .25)"; g.fillRect(x(Math.min(...open_)), RULER, Math.abs(x(open_[1]) - x(open_[0])), h - RULER); }
  g.fillStyle = "#e11d48"; g.fillRect(x(now()) - 1, 0, 2, h);

  const o = surface(whole), X = (t: number) => t / gt!.duration_s * o.w;
  for (const r of gt.ranges) { o.g.fillStyle = fillOf(r, r.reviewed ? 0.9 : 0.4); o.g.fillRect(X(r.start), 4, Math.max(1, X(r.end) - X(r.start) - 0.5), o.h - 12); }
  o.g.fillStyle = "#16a34a";
  for (const r of gt.ranges) if (r.reviewed) o.g.fillRect(X(r.start), o.h - 5, X(r.end) - X(r.start), 3);
  o.g.strokeStyle = color("--acc"); o.g.lineWidth = 2; o.g.strokeRect(X(view.start), 1, Math.max(3, X(view.span)), o.h - 2);
  o.g.fillStyle = "#e11d48"; o.g.fillRect(X(now()) - 1, 0, 2, o.h);
}
let shown = -1;
(function frame() {
  if (gt && !$("ground-truth").hidden) {
    const t = now();
    if (t !== shown) { if (!drag && (video.paused || inView(shown))) show(t); shown = t; stale = true; clock.value = fmt(t); }
    if (stale) { stale = false; draw(); }
  } else if (!video.paused) video.pause();
  requestAnimationFrame(frame);
})();
new ResizeObserver(() => { stale = true; }).observe(zoomed);
dark.addEventListener("change", () => { stale = true; });

const timeAt = (e: MouseEvent) => view.start + (e.clientX - zoomed.getBoundingClientRect().left) / zoomed.clientWidth * view.span;
const boundaryAt = (e: MouseEvent) => {
  let best = -1, gap = 7 / zoomed.clientWidth * view.span;
  const t = timeAt(e);
  gt?.ranges.slice(0, -1).forEach((r, k) => { if (Math.abs(r.end - t) < gap) { best = k; gap = Math.abs(r.end - t); } });
  return best;
};
zoomed.onpointerdown = (e) => {
  if (!gt || e.button) return;
  picker.blur(); zoomed.setPointerCapture(e.pointerId);
  if (e.shiftKey) { drag = { boundary: -1, moved: false, from: timeAt(e) }; draft = [timeAt(e), timeAt(e)]; return; }
  const k = boundaryAt(e);
  if (k >= 0) { drag = { boundary: k, moved: false, from: timeAt(e) }; if (sel !== k && sel !== k + 1) { sel = k + 1; render(); } return; }
  sel = indexAt(gt, timeAt(e)); seek(timeAt(e)); render();
};
zoomed.onpointermove = (e) => {
  if (!gt) return;
  if (!drag) { zoomed.style.cursor = boundaryAt(e) >= 0 ? "ew-resize" : e.shiftKey ? "crosshair" : "pointer"; return; }
  if (draft) { draft = [drag.from, timeAt(e)]; stale = true; return; }
  if (!drag.moved) { if (Math.abs(timeAt(e) - drag.from) / view.span * zoomed.clientWidth < 2) return; remember(); drag.moved = true; video.pause(); }
  seek(moveBoundary(gt, drag.boundary, timeAt(e)));
};
zoomed.onpointerup = zoomed.onpointercancel = () => {
  const d = drag, span = draft; drag = null; draft = null; stale = true;
  if (!gt || !d) return;
  if (span) { if (Math.abs(span[1] - span[0]) >= 0.5) { edit((g) => { sel = Math.max(0, addRange(g, span[0], span[1], UNKNOWN)); }); pick(); } }
  else if (d.moved) finish(); else seek(gt.ranges[d.boundary].end);
};
zoomed.addEventListener("wheel", (e) => {
  e.preventDefault();
  if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) { setView(view.start + (e.deltaX || e.deltaY) / zoomed.clientWidth * view.span, view.span); return; }
  const t = timeAt(e), span = Math.max(MIN_SPAN, Math.min(MAX_SPAN, view.span * Math.exp(e.deltaY * 0.002)));
  setView(t - (t - view.start) / view.span * span, span);
}, { passive: false });
const jump = (e: PointerEvent) => {
  if (!gt) return;
  const t = (e.clientX - whole.getBoundingClientRect().left) / whole.clientWidth * gt.duration_s;
  seek(t); setView(t - view.span / 2, view.span);
};
whole.onpointerdown = (e) => { whole.setPointerCapture(e.pointerId); jump(e); };
whole.onpointermove = (e) => { if (e.buttons) jump(e); };
whole.onpointerup = () => { if (gt) { sel = indexAt(gt, now()); render(); } };
