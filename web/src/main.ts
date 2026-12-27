import "./how";

interface Range { start_s: number; end_s: number; label: string; name?: string } // name: a hand-labelled song outside the DB
interface Step { c: number; k: { s: string; v: number }[] }
/** Written by scripts/export_site_timelines.py, only for recordings where a person checked every range. */
interface Recording {
  title: string; duration_s: number; hop_s: number; ranges: Range[]; steps: Step[];
  hand: Range[]; score: { now: number; before: number };
}
type Works = Record<string, { title: string; artist: string | null }>;

const UNKNOWN = "Unknown Song", NOT_SINGING = "Not Singing";
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const boxEl = $("tl"), trackEl = $("track"), titleEl = $("title");
const picked = () => document.querySelector<HTMLInputElement>("#videos input:checked")!.value;

let works: Works = {};
let rec: Recording | null = null;
let player: YT.Player | null = null;
let curT = 0;
let lastUserScroll = 0;

const fmt = (s: number) => {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = Math.floor(s % 60);
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(x).padStart(2, "0")}` : `${m}:${String(x).padStart(2, "0")}`;
};
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
const isSong = (r: Range) => r.label !== UNKNOWN && r.label !== NOT_SINGING;
const rangeName = (r: Range) => {
  if (r.name) return r.name;
  if (r.label === UNKNOWN) return "Unknown song";
  if (r.label === NOT_SINGING) return "Not singing";
  const w = works[r.label];
  return w.artist ? `${w.title} - ${w.artist}` : w.title;
};
/** Marks singing of a song the database does not have. */
const NOT_IN_DB = `<svg class="ask" viewBox="0 0 16 16" role="img" aria-label="Not in the database"><circle cx="8" cy="8" r="6.75"/><path d="M6.1 6.2a1.95 1.95 0 1 1 2.6 1.85c-.45.17-.7.5-.7.95v.6"/><circle cx="8" cy="11.4" r=".2"/></svg>`;
const pct = (x: number) => `${(x * 100).toFixed(1)}%`;

// Golden-angle hue rotation per distinct song, in order of first appearance.
const hues = new Map<string, number>();
const hue = (id: string) => {
  if (!hues.has(id)) hues.set(id, (hues.size * 137.508) % 360);
  return hues.get(id)!.toFixed(1);
};

const PPS_STEPS = [0.5, 1, 2, 4]; // px per second; below 0.5 is fit-all
let pps = 0.5;
const fitPps = () => (rec ? boxEl.clientWidth / rec.duration_s : pps);

function renderTimeline() {
  if (!rec) return;
  const dur = rec.duration_s;
  trackEl.style.width = `${Math.floor(dur * pps)}px`;
  trackEl.setAttribute("aria-valuemax", String(Math.round(dur)));
  const step = [10, 30, 60, 300, 600, 1800, 3600].find((x) => x * pps >= 70) ?? 3600;
  let html = "";
  for (let x = 0; x * pps < dur * pps - 48; x += step) html += `<span class="tick" style="left:${x * pps}px">${fmt(x)}</span>`;
  const attrs = (r: Range) =>
    `title="${esc(`${fmt(r.start_s)} - ${fmt(r.end_s)}  ${rangeName(r)}`)}" style="left:${r.start_s * pps}px;${isSong(r) ? `--h:${hue(r.label)};` : ""}`;
  const bar = (r: Range, cls: string, i: number) =>
    `<div class="bar ${cls}${isSong(r) ? "" : " unk"}" data-i="${i}" ${attrs(r)}width:${Math.max(1, (r.end_s - r.start_s) * pps)}px"></div>`;
  // Not singing is left empty. The model's names go above the bars, the hand labels' below; each is cut before the next.
  const row = (rs: Range[], cls: string, key: string, place: string) => {
    const shown = rs.map((r, i) => ({ r, i })).filter((e) => e.r.label !== NOT_SINGING);
    shown.forEach(({ r, i }, k) => {
      html += bar(r, cls, key === "i" ? i : -1);
      const room = ((shown[k + 1]?.r.start_s ?? dur) - r.start_s) * pps - 6;
      if (room < 12) return;
      html += `<span class="lbl ${place}${isSong(r) ? "" : " unk"}" data-${key}="${i}" ${attrs(r)}max-width:${room}px">${isSong(r) ? esc(rangeName(r)) : `${NOT_IN_DB}${esc(r.name ?? "")}`}</span>`;
    });
  };
  row(rec.ranges, "", "i", "up");
  row(rec.hand, "hand", "h", "down");
  // Where the model and the hand labels differ, a thin red line between the two rows
  const label = (rs: Range[], t: number) => rs.find((r) => t < r.end_s)?.label ?? NOT_SINGING;
  const cuts = [...new Set([0, dur, ...[...rec.ranges, ...rec.hand].flatMap((r) => [r.start_s, r.end_s])])].sort((a, b) => a - b);
  let from = -1;
  cuts.forEach((t) => {
    const wrong = t < dur && label(rec!.ranges, t) !== label(rec!.hand, t);
    if (wrong && from < 0) from = t;
    if (!wrong && from >= 0) {
      html += `<div class="wrong" title="${esc(`${fmt(from)} - ${fmt(t)}  The model differs from the hand label`)}" style="left:${from * pps}px;width:${Math.max(1, (t - from) * pps)}px"></div>`;
      from = -1;
    }
  });
  trackEl.innerHTML = `${html}<div id="head" class="head"></div>`;
  on = onHand = -1;
  renderNow(curT, true);
}

let on = -1, onHand = -1;
function renderNow(t: number, forceScroll = false) {
  if (!rec) return;
  curT = t;
  const i = Math.max(0, rec.ranges.findIndex((r) => t < r.end_s));
  const r = rec.ranges[i];
  const song = isSong(r) ? works[r.label] : null;
  const h = rec.hand.findIndex((r) => t < r.end_s);
  if (h !== onHand) {
    onHand = h;
    trackEl.querySelectorAll<HTMLElement>("[data-h]").forEach((l) => l.classList.toggle("on", Number(l.dataset.h) === h));
  }
  if (i !== on) {
    on = i;
    trackEl.querySelectorAll<HTMLElement>("[data-i]").forEach((b) => b.classList.toggle("on", Number(b.dataset.i) === i));
    titleEl.className = song ? "title song" : "title";
    titleEl.innerHTML = `<span>${esc(song ? song.title : rangeName(r))}</span>`;
    if (song) titleEl.style.setProperty("--h", hue(r.label));
    $("artist").textContent = song?.artist ?? "";
  }
  const len = r.end_s - r.start_s, at = Math.min(len, Math.max(0, t - r.start_s));
  titleEl.style.setProperty("--w", `${((at / len) * 100).toFixed(2)}%`);
  $("pos").textContent = `${fmt(at)} of ${fmt(len)}`;
  const st = rec.steps[Math.min(rec.steps.length - 1, Math.floor(t / rec.hop_s))];
  const quiet = r.label === NOT_SINGING;
  $("candh").hidden = quiet;
  renderCands(quiet ? [] : st.k);

  const x = t * pps, left = boxEl.scrollLeft, w = boxEl.clientWidth;
  $("head").style.left = `${x}px`;
  trackEl.setAttribute("aria-valuenow", String(Math.round(t)));
  trackEl.setAttribute("aria-valuetext", `${fmt(t)}, ${rangeName(r)}`);
  if ((forceScroll || Date.now() - lastUserScroll > 3000) && (x < left + w * 0.1 || x > left + w * 0.9)) boxEl.scrollLeft = x - w * 0.3;
}

const candsEl = $("cands"), still = matchMedia("(prefers-reduced-motion:reduce)");
/** The closest songs, each kept as the same item while it stays in the list: a song that rises or falls slides to its
 * new place, a song that comes in fades in from below, and one that drops out fades out downwards. */
function renderCands(next: Step["k"]) {
  const items = [...candsEl.querySelectorAll<HTMLLIElement>("li:not(.out)")];
  if (items.map((li) => li.dataset.s).join() === next.map((c) => c.s).join()) {
    next.forEach((c, i) => (items[i].lastElementChild!.textContent = c.v.toFixed(2)));
    return;
  }
  const box = candsEl.getBoundingClientRect(), was = new Map(items.map((li) => [li.dataset.s!, li.getBoundingClientRect().top]));
  const old = new Map(items.map((li) => [li.dataset.s!, li]));
  const lis = next.map((c) => {
    let li = old.get(c.s);
    if (!li) {
      const w = works[c.s];
      li = document.createElement("li");
      li.dataset.s = c.s;
      li.innerHTML = `<span><b>${esc(w.title)}</b> ${esc(w.artist ?? "")}</span><span></span>`;
    }
    li.lastElementChild!.textContent = c.v.toFixed(2);
    return li;
  });
  const gone = items.filter((li) => !next.some((c) => c.s === li.dataset.s));
  candsEl.querySelectorAll("li.out").forEach((li) => li.remove());
  candsEl.replaceChildren(...lis);
  if (still.matches) return;
  const ease = { duration: 280, easing: "cubic-bezier(.2,.7,.3,1)" };
  for (const li of lis) {
    const from = was.get(li.dataset.s!);
    if (from === undefined) li.animate([{ opacity: 0, transform: "translateY(0.75em)" }, { opacity: 1, transform: "none" }], ease);
    else if (from !== li.getBoundingClientRect().top) li.animate([{ transform: `translateY(${from - li.getBoundingClientRect().top}px)` }, { transform: "none" }], ease);
  }
  for (const li of gone) {
    li.className = "out";
    li.style.top = `${was.get(li.dataset.s!)! - box.top}px`;
    candsEl.append(li);
    li.animate([{ opacity: 1, transform: "none" }, { opacity: 0, transform: "translateY(0.75em)" }], ease).onfinish = () => li.remove();
  }
}

function seek(t: number) {
  if (!rec) return;
  t = Math.min(rec.duration_s - 1, Math.max(0, t));
  player?.seekTo(t, true);
  player?.playVideo();
  lastUserScroll = 0;
  renderNow(t);
}

async function load(id: string) {
  const next: Recording = await (await fetch(`./timelines/${id}.json`)).json();
  if (id !== picked()) return; // another recording was chosen while this one loaded
  rec = next;
  hues.clear();
  curT = rec.hand.find(isSong)?.start_s ?? 0; // open on the first song a person confirmed
  lastUserScroll = 0;
  renderTimeline();
  player?.cueVideoById?.(id, curT);
}

function setZoom(next: number) {
  const w = boxEl.clientWidth, center = (boxEl.scrollLeft + w / 2) / pps;
  pps = next;
  renderTimeline();
  boxEl.scrollLeft = center * pps - w / 2;
}
$("zin").addEventListener("click", () => { const n = PPS_STEPS.find((x) => x > pps + 1e-6); if (n) setZoom(n); });
$("zout").addEventListener("click", () => setZoom([...PPS_STEPS].reverse().find((x) => x < pps - 1e-6) ?? fitPps()));
$("zfit").addEventListener("click", () => setZoom(fitPps()));
["wheel", "touchstart", "pointermove"].forEach((ev) =>
  boxEl.addEventListener(ev, () => { lastUserScroll = Date.now(); }, { passive: true }));
trackEl.addEventListener("click", (e) => seek((e.clientX - trackEl.getBoundingClientRect().left) / pps));
// Left and right move 10 s; up and down go to the next and previous sung range.
trackEl.addEventListener("keydown", (e) => {
  if (!rec) return;
  const starts = rec.ranges.filter((r) => r.label !== NOT_SINGING).map((r) => r.start_s);
  const to = {
    ArrowRight: curT + 10, ArrowLeft: curT - 10, Home: 0, End: rec.duration_s,
    ArrowUp: starts.find((s) => s > curT + 0.5), ArrowDown: starts.reverse().find((s) => s < curT - 3),
  }[e.key];
  if (to === undefined) return;
  e.preventDefault();
  seek(to);
});
$("videos").addEventListener("change", () => load(picked()));
// Each recording's score beside its name, before its timeline is loaded
// Score colours: 100% green, 85% yellow, 0% red. The power curve gives most of the hue range
// to 85-100%, where the models and recordings differ.
const SCORE_CURVE = Math.log(0.5) / Math.log(0.85);
fetch("./timelines/index.json").then((r) => r.json()).then((scores: Record<string, number>) => {
  for (const el of document.querySelectorAll<HTMLElement>("#videos .acc")) {
    const score = scores[el.dataset.video!];
    if (score === undefined) continue;
    el.textContent = pct(score);
    el.style.setProperty("--h", String(score ** SCORE_CURVE * 120));
  }
});

// Eval table: below 0% a darker red down to -100%.
// The best score in each row is bold; a tie marks every cell that has it.
for (const tr of document.querySelectorAll<HTMLElement>("#eval table:not(.prior) tbody tr")) {
  const cells: [HTMLElement, number][] = [];
  for (const td of tr.querySelectorAll<HTMLElement>("td")) {
    const m = /^(−?)(\d+(?:\.\d+)?)%$/.exec((td.textContent ?? "").trim());
    if (!m) continue;
    const v = (m[1] ? -1 : 1) * Number(m[2]) / 100;
    const neg = Math.min(1, Math.max(0, -v));
    td.classList.add("pct");
    td.classList.toggle("dk", neg > 0.35);
    td.style.setProperty("--h", String(Math.max(0, v) ** SCORE_CURVE * 120));
    td.style.setProperty("--neg", String(neg));
    cells.push([td, v]);
  }
  const top = Math.max(...cells.map(([, v]) => v));
  for (const [td, v] of cells) td.classList.toggle("top", v === top);
}

// Cost rows (data-lower): the smaller the greener, on a log scale between the row's min and max.
for (const tr of document.querySelectorAll<HTMLElement>("#eval tr[data-lower]")) {
  // Cells that are not a positive number (N/A, empty) stay uncoloured.
  const cells = [...tr.querySelectorAll<HTMLElement>("td")]
    .map((td) => [td, Number.parseFloat((td.textContent ?? "").replace(/,/g, ""))] as const)
    .filter(([, v]) => Number.isFinite(v) && v > 0);
  const logs = cells.map(([, v]) => Math.log(v));
  const lo = Math.min(...logs), hi = Math.max(...logs);
  for (const [td, v] of cells) {
    const t = hi > lo ? (Math.log(v) - lo) / (hi - lo) : 0;
    td.classList.add("pct");
    td.style.setProperty("--h", String((1 - t) * 120));
    td.style.setProperty("--neg", "0");
    td.classList.toggle("top", Math.log(v) === lo);
  }
}

// Mark the section under the sticky bar.
const links = [...document.querySelectorAll<HTMLAnchorElement>('#nav a[href^="#"]')];
const markSection = () => {
  const atEnd = innerHeight + scrollY >= document.documentElement.scrollHeight - 2;
  const passed = links.filter((a) => document.querySelector(a.hash)!.getBoundingClientRect().top < innerHeight * 0.4);
  const cur = atEnd && scrollY > 0 ? links.at(-1) : passed.at(-1);
  links.forEach((a) => (a === cur ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current")));
};
addEventListener("scroll", markSection, { passive: true });
addEventListener("resize", markSection);
markSection();

(async () => {
  works = await (await fetch("./works.json")).json();
  // The artist line already names featured singers.
  for (const w of Object.values(works)) w.title = w.title.replace(/\s*[(\[]?\bfeat\. .*$/i, "") || w.title;
  await load(picked());
  (window as any).__renderNow = renderNow; // headless checks drive the position without a player
  (window as any).onYouTubeIframeAPIReady = () => {
    player = new YT.Player("yt", { videoId: picked(), playerVars: { rel: 0, playsinline: 1, start: Math.floor(curT) } });
    setInterval(() => {
      // Before playback starts, keep the last chosen position.
      const s = player?.getPlayerState?.();
      if (s === 1 || s === 2 || s === 3) renderNow(player!.getCurrentTime());
    }, 250);
  };
  const s = document.createElement("script");
  s.src = "https://www.youtube.com/iframe_api";
  document.head.appendChild(s);
})();
