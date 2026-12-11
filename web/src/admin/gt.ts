/** LiveSingRangeEval ground-truth model and pure edit operations (format: docs/live-sing-range-eval.md). */
export const UNKNOWN = "Unknown Song";
export const NOT_SINGING = "Not Singing";
export const STEP = 0.1;

export interface GtRange {
  start: number;
  end: number;
  label: string; // song_id | "Unknown Song" | "Not Singing"
  proposed_start: number | null;
  proposed_end: number | null;
  [extra: string]: unknown; // setlist_index, support, reviewed ... preserved as-is
}
export interface Gt {
  video_id: string;
  split: "dev" | "test";
  duration_s: number;
  status?: string;
  pairing?: { approved?: boolean; [k: string]: unknown };
  ranges: GtRange[];
  [extra: string]: unknown;
}

export const r1 = (x: number) => Math.round(x * 10) / 10;
export const isSinging = (r: GtRange) => r.label !== NOT_SINGING;

const same = (a: number, b: number) => Math.abs(a - b) < 1e-6;
const blank = (start: number, end: number, label: string): GtRange =>
  ({ start, end, label, proposed_start: null, proposed_end: null });

/** The editor works on a gapless timeline: time no range covers is Not Singing. */
export function fillGaps(gt: Gt): void {
  const out: GtRange[] = [];
  let t = 0;
  for (const r of [...gt.ranges].sort((a, b) => a.start - b.start)) {
    if (r.start > t + 1e-6) out.push(blank(t, r.start, NOT_SINGING));
    out.push(r);
    t = Math.max(t, r.end);
  }
  if (t < gt.duration_s - 1e-6) out.push(blank(t, gt.duration_s, NOT_SINGING));
  gt.ranges = out;
}

export const indexAt = (gt: Gt, t: number) => {
  const i = gt.ranges.findIndex((r) => t < r.end);
  return i < 0 ? gt.ranges.length - 1 : i;
};

/** Move the boundary between ranges k and k+1; it stops one step short of swallowing either. */
export function moveBoundary(gt: Gt, k: number, t: number): number {
  const a = gt.ranges[k], b = gt.ranges[k + 1];
  const to = Math.max(a.start + STEP, Math.min(r1(t), b.end - STEP));
  a.end = b.start = r1(to);
  return a.end;
}

/** Cut [a, b) out of every range but `keep`, dropping what it covers fully. */
function carve(gt: Gt, a: number, b: number, keep?: GtRange): void {
  gt.ranges = gt.ranges.flatMap((r) => {
    if (r === keep || r.end <= a || r.start >= b) return [r];
    const parts: GtRange[] = [];
    if (r.start < a) parts.push({ ...r, end: a });
    // The right-hand piece of a split was never proposed as such.
    if (r.end > b) parts.push(r.start < a ? { ...r, start: b, proposed_start: null, proposed_end: null } : { ...r, start: b });
    return parts;
  });
}

/** Put one edge of range i at t. Growing takes time from whatever is there; shrinking gives it to the neighbour. */
export function setEdge(gt: Gt, i: number, edge: "start" | "end", t: number): number {
  const r = gt.ranges[i], to = r1(Math.max(0, Math.min(t, gt.duration_s)));
  if (edge === "start" ? to >= r.end : to <= r.start) return i;
  const old = r[edge], grows = edge === "start" ? to < old : to > old;
  if (grows) carve(gt, Math.min(to, old), Math.max(to, old), r);
  r[edge] = to;
  if (!grows) {
    const nb = gt.ranges[edge === "start" ? i - 1 : i + 1];
    if (nb) nb[edge === "start" ? "end" : "start"] = to;
    else gt.ranges.push(edge === "start" ? blank(0, to, NOT_SINGING) : blank(to, gt.duration_s, NOT_SINGING));
  }
  gt.ranges.sort((x, y) => x.start - y.start);
  return gt.ranges.indexOf(r);
}

/** New range over [a, b), taking that time from the ranges under it. */
export function addRange(gt: Gt, a: number, b: number, label: string): number {
  const r = blank(r1(Math.max(0, Math.min(a, b))), r1(Math.min(gt.duration_s, Math.max(a, b))), label);
  if (r.end - r.start < STEP) return -1;
  carve(gt, r.start, r.end);
  gt.ranges.push(r);
  gt.ranges.sort((x, y) => x.start - y.start);
  return gt.ranges.indexOf(r);
}

/** Cut the range under t in two; returns the right-hand piece. */
export function splitAt(gt: Gt, t: number): number {
  const i = indexAt(gt, t), r = gt.ranges[i], at = r1(t);
  if (at <= r.start || at >= r.end) return i;
  const right: GtRange = { ...r, start: at, proposed_start: null, proposed_end: null };
  delete right.reviewed;
  gt.ranges.splice(i + 1, 0, right);
  r.end = at;
  return i + 1;
}

export function relabel(r: GtRange, label: string, setlistIndex?: number): void {
  if (r.label !== label || setlistIndex !== undefined) delete r.setlist_index;
  if (r.label !== label) delete r.support;
  r.label = label;
  if (setlistIndex !== undefined) r.setlist_index = setlistIndex;
}

/** Join touching Not Singing ranges; the joined range counts as reviewed only when both were. */
export function mergeNotSinging(gt: Gt): void {
  const out: GtRange[] = [];
  for (const r of gt.ranges) {
    const l = out[out.length - 1];
    if (l && l.label === NOT_SINGING && r.label === NOT_SINGING && same(l.end, r.start)) {
      l.end = r.end;
      if (!r.reviewed) delete l.reviewed;
      if (l.proposed_end != null && r.proposed_end != null) l.proposed_end = r.proposed_end;
      else l.proposed_start = l.proposed_end = null;
    } else out.push(r);
  }
  gt.ranges = out;
}

export function validate(gt: Gt): string[] {
  const errs: string[] = [];
  gt.ranges.forEach((r, i) => {
    if (!(r.end > r.start)) errs.push(`#${i + 1}: end must be after start`);
    if (i > 0 && r.start < gt.ranges[i - 1].end - 1e-6) errs.push(`#${i + 1}: overlaps #${i}`);
    if (!r.label) errs.push(`#${i + 1}: no label`);
  });
  return errs;
}

export const allReviewed = (gt: Gt) => gt.ranges.every((r) => r.reviewed === true);

/** JSON in the spec format: start/end/label/proposed_start/proposed_end per range, other fields untouched. */
export function exportGt(gt: Gt, approvePairing: boolean): string {
  const out: Gt = JSON.parse(JSON.stringify(gt));
  out.pairing = { ...(out.pairing ?? {}), approved: approvePairing };
  out.status = approvePairing && allReviewed(gt) ? "confirmed" : "draft";
  out.ranges = out.ranges.map((r) => {
    const { reviewed, ...rest } = r;
    return { ...rest, ...(reviewed ? { reviewed: true } : {}) } as GtRange;
  });
  return JSON.stringify(out, null, 1);
}

export function fmt(t: number): string {
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t - h * 3600 - m * 60;
  return `${h}:${String(m).padStart(2, "0")}:${s.toFixed(1).padStart(4, "0")}`;
}
