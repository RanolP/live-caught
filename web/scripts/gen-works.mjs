// Generates public/works.json ({song_id: {title, artist}}) from ../catalog/works.jsonl + artists.jsonl.
// Display rule: title = first `ko` title, else original; artist = artist name `ko`, else original.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
const readJsonl = (u) =>
  readFileSync(u, "utf8")
    .split("\n")
    .filter((l) => l.trim())
    .map((l) => JSON.parse(l));
const artists = {};
for (const a of readJsonl(new URL("../../catalog/artists.jsonl", import.meta.url))) {
  artists[a.id] = a.name.ko ?? a.name.original ?? null;
}
const out = {};
for (const w of readJsonl(new URL("../../catalog/works.jsonl", import.meta.url))) {
  const t = w.title ?? {};
  const title =
    t.ko?.[0] ?? t.original ?? Object.values(t).flat().find((x) => typeof x === "string" && x) ?? w.id.slice(0, 8);
  const names = Object.keys(w.artists ?? {})
    .map((id) => artists[id])
    .filter(Boolean);
  out[w.id] = { title, artist: names.length ? names.join(", ") : null };
}
const dst = new URL("../public/works.json", import.meta.url);
mkdirSync(new URL("../public/", import.meta.url), { recursive: true });
writeFileSync(dst, JSON.stringify(out));
console.log(`works.json: ${Object.keys(out).length} works`);
