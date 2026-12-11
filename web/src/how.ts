// The opening screen: title, steps and figure stay where they are while scrolling advances the steps.
// The figure shows real data, written by scripts/export_site_example.py.
import example from "./example.json";
import dbmap from "./dbmap.json";

const { start, wave, embed } = example;
const HOP = 2, WIN = 8, ZOOM = 44; // seconds; ZOOM is how much of the stream step 3 shows

const section = document.querySelector<HTMLElement>(".how")!;
const pin = section.querySelector<HTMLElement>(".pin")!;
const steps = [...section.querySelectorAll<HTMLElement>("li")];
const canvas = section.querySelector("canvas")!;
const ctx = canvas.getContext("2d")!;
const still = matchMedia("(prefers-reduced-motion:reduce)");

const clamp = (v: number) => Math.min(1, Math.max(0, v));
const ease = (v: number) => { const c = clamp(v); return c * c * (3 - 2 * c); };
const mix = (a: number, b: number, k: number) => a + (b - a) * k;
const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

/** Where step 1 puts its rows: the whole waveform first, then one row per window. */
function songRows(w: number, h: number) {
  const TEXT = 40, pad = 10; // width of the times on the left
  const n = Math.max(3, Math.min(embed.emb.length, Math.floor((h - 20) / 32) - 1)); // rows tall enough to read, one of them for the whole waveform
  const secs = (n - 1) * HOP + WIN, full = w - TEXT - pad;
  const rowH = (h - pad * 2) / (n + 1), size = rowH * 0.74, wholeY = pad + (rowH - size) / 2;
  return { TEXT, pad, n, secs, full, rowH, size, wholeY, width: (WIN / secs) * full };
}

/** Step 1: a song's waveform is cut into windows, then a bar scans across them and leaves their vectors behind. */
function drawSong(at: number, alpha: number, w: number, h: number, c: { fg: string; mut: string; line: string; well: string }) {
  const RATE = 16; // loudness values per second
  const { TEXT, n, secs, full, rowH, size, wholeY, width } = songRows(w, h);
  ctx.globalAlpha = alpha;
  ctx.fillStyle = c.well;
  ctx.fillRect(0, 0, w, h);

  const scan = clamp((at - 0.5) / 0.42), bar = TEXT + scan * full;
  const clip = (from: number, count: number, x: number, y: number, width: number) => {
    ctx.fillStyle = c.line;
    ctx.fillRect(x, y, width, size);
    ctx.fillStyle = c.fg;
    const step = width / count, mid = y + size / 2, half = size * 0.46;
    for (let i = 0; i < count; i++) {
      const a = Math.max(0.5, (embed.wave[from + i] / 99) * half);
      ctx.fillRect(x + i * step, mid - a, Math.max(0.6, step * 0.65), a * 2);
    }
  };

  // Each window slides out of the bottom edge of the one before, which is still moving down itself.
  const lag = 0.43 / (n + 2);
  let edge = wholeY + size, y = wholeY; // bottom of the window before, and where this one is
  for (let i = 0; i < n; i++) {
    const out = ease((at - 0.01 - i * lag) / (lag * 3));
    if (i) edge = y + size;
    y += rowH * out;
    if (out <= 0) break;
    const x = TEXT + ((i * HOP) / secs) * full;
    ctx.globalAlpha = alpha * clamp(out * 4 - 3); // as the window reaches its row
    ctx.fillStyle = c.mut;
    ctx.fillText(clock(embed.start + i * HOP), 8, y + size / 2 + 4);

    // Waveform ahead of the bar, vector behind it
    ctx.globalAlpha = alpha;
    ctx.save();
    ctx.beginPath();
    ctx.rect(scan ? bar : 0, out < 1 ? edge : 0, w, h);
    ctx.clip();
    if (scan < 1) clip(i * HOP * RATE, WIN * RATE, x, y, width);
    ctx.restore();
    const cell = width / embed.emb[i].length, passed = Math.min(width, bar - x);
    ctx.fillStyle = c.fg;
    for (let k = 0; k < embed.emb[i].length && k * cell < passed; k++) {
      ctx.globalAlpha = (alpha * (Number(embed.emb[i][k]) + 0.5)) / 11;
      ctx.fillRect(x + k * cell, y, Math.min(cell + 0.2, passed - k * cell), size);
    }
  }
  // The whole waveform starts to go once the fourth window has settled, and is gone as the last one settles.
  const goFrom = 0.01 + (3 + 3) * lag, goTo = 0.01 + (n - 1 + 3) * lag;
  ctx.globalAlpha = alpha * (1 - ease((at - goFrom) / (goTo - goFrom)));
  if (ctx.globalAlpha > 0) clip(0, secs * RATE, TEXT, wholeY, full);
  if (scan > 0 && scan < 1) {
    ctx.save();
    ctx.globalAlpha = alpha * clamp(Math.min(scan, 1 - scan) * 25);
    ctx.shadowColor = "rgb(0 0 0/.45)"; // keeps white visible on the light background
    ctx.shadowBlur = 10 * (devicePixelRatio || 1);
    ctx.fillStyle = "#fff";
    ctx.fillRect(bar - 3, 0, 6, h);
    ctx.restore();
  }

  ctx.globalAlpha = 1;
}

/** Where a point of the map is drawn: the map takes the middle, between step 3's closest songs above and its stream below. */
function mapXY(w: number, h: number) {
  const pad = 24, top = 84, bottom = h * 0.62;
  return { x: (v: number) => pad + clamp(v / 999) * (w - pad * 2), y: (v: number) => top + (1 - clamp(v / 999)) * (bottom - top) };
}
const dot = (x: number, y: number, r: number) => { ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill(); };

/** Step 2: step 1's vectors shrink into points of a 2-d map, then the other songs fill the database around them. */
/** The colour of a point of the figure's song, by how far into the song its window starts: progress reads as a gradient. */
const SONG_END = Math.max(...dbmap.o.filter((_, i) => !dbmap.s[i]));
const tintOf = (c: { tint: (k: number) => string }, j: number) => c.tint(dbmap.o[j] / SONG_END);

function drawDb(at: number, alpha: number, w: number, h: number, c: { fg: string; mut: string; rest: string; well: string; song: string; tint: (k: number) => string }) {
  const { TEXT, n, secs, full, rowH, size, wholeY, width } = songRows(w, h);
  ctx.globalAlpha = alpha;
  ctx.fillStyle = c.well;
  ctx.fillRect(0, 0, w, h);
  const side = Math.min(w, h) < 400 ? 1.3 : 1.8, m = mapXY(w, h);
  const px = (i: number) => m.x(dbmap.x[i]), py = (i: number) => m.y(dbmap.y[i]);
  const songs = Math.max(...dbmap.s);

  // The other songs come in one after another.
  ctx.fillStyle = c.rest;
  dbmap.s.forEach((s, i) => {
    if (!s) return;
    const k = clamp((at - 0.45 - ((s - 1) / songs) * 0.4) / 0.05);
    if (k <= 0) return;
    ctx.globalAlpha = alpha * k;
    dot(px(i), py(i), side);
  });
  // The rest of the song's windows
  const more = clamp((at - 0.3) / 0.15);
  dbmap.s.forEach((s, i) => {
    if (s || dbmap.mine.includes(i) || !more) return;
    ctx.globalAlpha = alpha * more;
    ctx.fillStyle = tintOf(c, i);
    dot(px(i), py(i), side * 1.2);
  });

  // Step 1's vectors, from their rows to their points
  ctx.globalAlpha = alpha * (1 - ease(at / 0.08));
  ctx.fillStyle = c.mut;
  for (let i = 0; i < n && ctx.globalAlpha > 0; i++) ctx.fillText(clock(embed.start + i * HOP), 8, wholeY + rowH * (i + 1) + size / 2 + 4);
  for (let i = 0; i < n; i++) {
    const k = ease((at - 0.02 - i * 0.02) / 0.22), j = dbmap.mine[i];
    const x0 = TEXT + ((i * HOP) / secs) * full, y0 = wholeY + rowH * (i + 1), r = side * 1.2;
    const x = mix(x0, px(j) - r, k), y = mix(y0, py(j) - r, k), ww = mix(width, r * 2, k), hh = mix(size, r * 2, k);
    const cell = ww / embed.emb[i].length;
    ctx.fillStyle = c.fg;
    for (let d = 0; d < embed.emb[i].length && k < 1; d++) {
      ctx.globalAlpha = (alpha * (1 - k) * (Number(embed.emb[i][d]) + 0.5)) / 11;
      ctx.fillRect(x + d * cell, y, cell + 0.2, hh);
    }
    ctx.globalAlpha = alpha * clamp(k * 4 - 3); // as the vector reaches its point
    ctx.fillStyle = tintOf(c, j);
    dot(x + ww / 2, y + hh / 2, r);
  }

  // The song's name beside its points
  const mine = dbmap.s.flatMap((s, i) => (s ? [] : [i]));
  const cx = mine.reduce((a, i) => a + px(i), 0) / mine.length, top = Math.min(...mine.map(py));
  ctx.globalAlpha = alpha * clamp((at - 0.35) / 0.1);
  ctx.fillStyle = c.song;
  ctx.textAlign = "center";
  ctx.strokeStyle = c.well; // keeps the name readable over the grey points
  ctx.lineWidth = 4;
  ctx.strokeText(embed.title, cx, Math.max(14, top - 8));
  ctx.fillText(embed.title, cx, Math.max(14, top - 8));
  ctx.textAlign = "start";
  ctx.globalAlpha = 1;
}

/** Step 3: the stream goes by below the map, and every 2 s its last 8 s become one point on it. The closest song
 * windows around that point are picked and lined up above the map, closest first. */
type Colors = { fg: string; mut: string; rest: string; well: string; song: string; line: string; live: string; tint: (k: number) => string };
/** The stream's time axis: in step 3 it follows the live edge; `zoom` widens it to the whole stream for step 4. */
function streamAxis(at: number, w: number, zoom: number) {
  const n = dbmap.stream.x.length, span = (n - 1) * HOP + WIN + HOP; // the last window gets 2 s to land
  const now = start + clamp((at - 0.02) / 0.92) * span; // the live edge
  const view = mix(ZOOM, span + 2, zoom), left = mix(Math.max(start, now - ZOOM * 0.85), start, zoom);
  return { n, now, view, left, x: (t: number) => ((t - left) / view) * w };
}

function drawStream(at: number, alpha: number, w: number, h: number, c: Colors, zoom = 0) {
  drawDb(1, alpha, w, h, c);
  const { n, now, view, left, x } = streamAxis(at, w, zoom), m = mapXY(w, h), small = Math.min(w, h) < 400;
  const top = h * 0.64, bottom = h - 24, mid = (top + bottom) / 2, amp = (bottom - top) * 0.42;

  ctx.globalAlpha = alpha;
  for (let t = Math.ceil(left / 10) * 10; t < left + view; t += 10) {
    ctx.fillStyle = c.line;
    ctx.fillRect(Math.round(x(t)), top, 1, bottom - top);
    ctx.fillStyle = c.mut;
    if (x(t) + 40 < w) ctx.fillText(clock(t), x(t) + 5, h - 8);
  }
  // Nothing after the live edge is known yet.
  const barW = Math.max(1, (w / view) * 0.25 * 0.6);
  ctx.fillStyle = c.mut;
  for (let i = Math.floor((left - start) * 4); i < wave.length && start + i / 4 < now; i++) {
    const half = Math.max(0.5, (wave[i] / 99) * amp);
    ctx.fillRect(x(start + i / 4), mid - half, barW, half * 2);
  }
  ctx.fillStyle = c.fg;
  ctx.fillRect(x(now) - 1, top, 2, bottom - top);

  // Each window as it completes: its 8 s light up, then its point flies to the map.
  const r = small ? 2.2 : 3, at0 = (i: number) => start + i * HOP + WIN; // when window i completes
  let last = -1;
  for (let i = 0; i < n; i++) {
    const age = now - at0(i);
    if (age < 0) break;
    last = i;
    const from = at0(i) - WIN;
    ctx.fillStyle = c.live;
    if (age < 1.5) {
      ctx.globalAlpha = alpha * 0.22 * (1 - age / 1.5);
      ctx.fillRect(x(from), top, x(from + WIN) - x(from), bottom - top);
    }
    const k = ease(age / 0.8);
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = c.well;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(mix((x(from) + x(from + WIN)) / 2, m.x(dbmap.stream.x[i]), k), mix(mid, m.y(dbmap.stream.y[i]), k), r, 0, 7);
    ctx.stroke();
    ctx.fill();
  }

  // Around each landed point its closest song windows light up, then rise above the map into the window's own
  // time, closest highest.
  const rankH = Math.min(12, 60 / dbmap.stream.top[0].length);
  for (let i = 0; i <= last; i++) {
    const age = now - at0(i), cx = x(at0(i) - WIN / 2);
    if (age < 0.8) continue;
    const px = m.x(dbmap.stream.x[i]), py = m.y(dbmap.stream.y[i]);
    if (age < 1.8) {
      ctx.globalAlpha = alpha * clamp((age - 0.8) * 5) * (1 - clamp((age - 1.4) * 2.5));
      ctx.strokeStyle = c.live;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(px, py, small ? 9 : 14, 0, 7);
      ctx.stroke();
    }
    const k = ease((age - 1) / 0.6);
    dbmap.stream.top[i].forEach((j, rank) => {
      ctx.globalAlpha = alpha;
      ctx.fillStyle = dbmap.s[j] ? c.mut : tintOf(c, j); // grey for other songs, as on the map
      dot(mix(m.x(dbmap.x[j]), cx, k), mix(m.y(dbmap.y[j]), 16 + rank * rankH, k), mix(r * 0.8, r, k));
    });
  }
  ctx.globalAlpha = 1;
}

/** Step 4 links each window's closest points to those of the one or two windows before it, when they are of the same song
 * and as far into it as the stream moved on: 2 s per window. Most links are short. A song whose links chain over 4
 * windows is being sung, from the first window of the chain, and the bottom timeline shows it from there. */
const CHAIN = 4;
const links = (() => {
  const { top } = dbmap.stream, { s, o } = dbmap;
  const len: Map<number, number>[] = [], from: Map<number, [number, number]>[] = [];
  top.forEach((row, i) => {
    len.push(new Map());
    from.push(new Map());
    for (const p of row) {
      let best = 1;
      for (const k of [1, 2]) for (const q of top[i - k] ?? [])
        if (s[q] === s[p] && Math.abs(o[p] - o[q] - HOP * k) <= 1 && len[i - k].get(q)! + 1 > best) {
          best = len[i - k].get(q)! + 1;
          from[i].set(p, [i - k, q]);
        }
      len[i].set(p, best);
    }
  });
  return { len, from };
})();

function drawJudge(at: number, alpha: number, w: number, h: number, c: Colors) {
  const zoom = ease(at / 0.2);
  drawStream(1, alpha, w, h, c, zoom);
  const { n, x } = streamAxis(1, w, zoom), mid = (i: number) => x(start + i * HOP + WIN / 2);
  const top = h * 0.64, bottom = h - 24, rankH = Math.min(12, 60 / dbmap.stream.top[0].length);
  const ry = (i: number, p: number) => 16 + dbmap.stream.top[i].indexOf(p) * rankH;
  ctx.globalAlpha = alpha * 0.6 * zoom; // the map steps back
  ctx.fillStyle = c.well;
  ctx.fillRect(0, 80, w, top - 84);

  const upto = Math.min(n - 1, Math.floor(clamp((at - 0.2) / 0.65) * (n - 1)) + 1); // the window being judged
  ctx.lineWidth = 1.5;
  for (let i = 1; i <= upto; i++)
    for (const [p, [k, q]] of links.from[i]) {
      ctx.globalAlpha = alpha * (dbmap.s[p] ? 0.7 : 1);
      ctx.strokeStyle = dbmap.s[p] ? c.mut : tintOf(c, p);
      ctx.beginPath();
      ctx.moveTo(mid(k), ry(k, q));
      ctx.lineTo(mid(i), ry(i, p));
      ctx.stroke();
    }
  if (at > 0.2 && at < 0.85) { // the windows being linked
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = c.live;
    const a = mid(Math.max(0, upto - 2)) - 6, b = mid(upto) + 6;
    ctx.beginPath();
    ctx.roundRect(a, 8, b - a, 16 + (dbmap.stream.top[0].length - 1) * rankH, 6);
    ctx.stroke();
  }
  let first = -1, held = -1; // the first window of the first chain that is long enough, and its song
  for (let i = 0; i <= upto && first < 0; i++)
    for (const [p, l] of links.len[i]) {
      if (l < CHAIN) continue;
      let at: [number, number] = [i, p];
      while (links.from[at[0]].has(at[1])) at = links.from[at[0]].get(at[1])!;
      [first, held] = [at[0], dbmap.s[p]];
      break;
    }
  if (first >= 0) {
    const t0 = mid(first), t1 = mid(upto), color = held ? c.mut : c.song;
    ctx.globalAlpha = alpha * 0.14;
    ctx.fillStyle = color;
    ctx.fillRect(t0, top, t1 - t0, bottom - top);
    ctx.globalAlpha = alpha;
    ctx.fillRect(t0, bottom - 7, t1 - t0, 5);
    ctx.fillText(dbmap.names[held], t0 + 5, top + 14);
    ctx.strokeStyle = color; // the boundary
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(t0, 8);
    ctx.lineTo(t0, bottom);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.globalAlpha = 1;
}

/** Draws the figure. The whole part of `step` is the current step, counted from 0, and the rest is the progress through it. */
function draw(step: number) {
  const w = canvas.clientWidth, h = canvas.clientHeight, dpr = devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const css = getComputedStyle(canvas), v = (n: string) => css.getPropertyValue(n).trim();
  const fg = v("--fg"), mut = v("--mut"), line = v("--line"), rest = v("--rest"), well = v("--well"), song = `hsl(0 ${v("--ss")} ${v("--sl")})`;

  ctx.font = `12px ${css.fontFamily}`;
  if (step < 1) return drawSong(step, 1, w, h, { fg, mut, line, well });
  const tint = (k: number) => `hsl(${mix(-25, 25, k)} ${v("--ss")} ${v("--sl")})`; // the song's start a little pink, its end a little orange
  if (step < 2) return drawDb(step - 1, 1, w, h, { fg, mut, rest, well, song, tint });
  const live = `hsl(210 ${v("--ss")} ${v("--sl")})`;
  if (step < 3) return drawStream(step - 2, 1, w, h, { fg, mut, rest, well, song, line, live, tint });
  drawJudge(Math.min(1, step - 3), 1, w, h, { fg, mut, rest, well, song, line, live, tint });
}

const show = (i: number) => steps.forEach((li, j) => (i === j ? li.setAttribute("aria-current", "step") : li.removeAttribute("aria-current")));
let tall = 0; // height of the pinned part with its longest step open
/** Scroll position where the steps end and the page starts to move. They start at 0. */
const finish = () => section.offsetHeight - tall;
// The first step has four parts, so it takes twice the scrolling of the others.
const toStep = (share: number) => { const u = share * (steps.length + 1); return u < 2 ? u / 2 : u - 1; };
const toShare = (step: number) => (step < 1 ? step * 2 : step + 1) / (steps.length + 1);

let queued = false;
function update() {
  queued = false;
  const scrolls = section.classList.contains("scrolls");
  const at = scrolls ? toStep(clamp(scrollY / finish())) : steps.length;
  show(Math.min(steps.length - 1, Math.floor(at)));
  steps.forEach((li, i) => li.style.setProperty("--done", String(clamp(at - i))));
  draw(at);
}
const queue = () => { if (!queued) { queued = true; requestAnimationFrame(update); } };

/** Pins the screen at its own position, only when every step fits on it. Otherwise the steps and the finished figure are shown as a plain section. */
function layout() {
  section.classList.add("scrolls");
  tall = Math.max(...steps.map((_, i) => (show(i), pin.offsetHeight)));
  section.style.setProperty("--tall", `${tall}px`);
  section.style.setProperty("--at", `${section.offsetTop}px`);
  const scrolls = tall <= document.documentElement.clientHeight - section.offsetTop && !still.matches;
  section.classList.toggle("scrolls", scrolls);
  steps.forEach((li) => (li.querySelector("button")!.disabled = !scrolls));
  update();
}

// A step's button goes to where its drawing is complete.
steps.forEach((li, i) => li.querySelector("button")!.addEventListener("click", () =>
  scrollTo({ top: finish() * toShare(i + (i ? 0.92 : 0.98)) })));
addEventListener("scroll", queue, { passive: true });
addEventListener("resize", layout);
still.addEventListener("change", layout);
matchMedia("(prefers-color-scheme:dark)").addEventListener("change", queue);
document.fonts.ready.then(layout);
layout();
