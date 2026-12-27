# Catalog metadata

## Decided

- **Identity is the UUID only** ("uuid만이 진리").
- **`song_id`.** What kind of id it is does not matter; it must be unique. The DB (model vectors, HTTP DB) carries only the `song_id`; the `song_id` → metadata map is managed separately by this project (`catalog/works.jsonl`, published as `web/public/works.json`).
- **One song, one `song_id`.** A song known under several titles (original, Japanese, Korean translation or transliteration) is one work whose metadata lists those titles; it never becomes several `song_id`s.
- **Localized titles**: `title` is an object keyed by language, with the original title under `original`:

  ```json
  { "song_id": "…", "title": { "original": "白日", "ja": ["白日"], "ko": ["백일"] } }
  ```

- **Artists are normalized the same way.** An artist is identified by an `artist_id` UUID only; works reference artists by `artist_id`, never by a name string. Artist names live in the artist's metadata, keyed by language like `title` (e.g. `{ "original": "King Gnu", "ko": "킹누" }`).
- **Rebuild, never remap** ("그냥 재구축을 하자"). A merge or a fixed source changes the metadata; the DB is then rebuilt from the metadata, reusing the local opus cache (`data/opus/`, `docs/db-build.md`) so only new audio is downloaded. DB vectors are never remapped in place.
- **Metadata and the download URL index are one linked record** ("이 metadata랑 그 다운로드를 위한 url index? 그거랑 아예 연관을 시켜버리자고"). Every source URL used to build the DB is tied to exactly the work it belongs to in the metadata, so the DB is fully derived from the metadata. Metadata refining comes before the rebuild ("그 전에 metadata refining을 잘 해야 함").
- **Work record shape** (the user's notation, verbatim). Metadata and download URLs live in one record; `catalog/sources.jsonl` stops being a separate index:

  ```
  { id: ..., title: { original: ..., ko: ..., ja: ..., en: ... }, artists: { [uuid]: [role, role, role], ...  }, sources: { original: url, karaoke_tj: ..., karaoke_ky: ... } }
  ```

- **A source URL belongs to one work only.** The same YouTube video attached to two works fails the catalog check before any build. (Of the v0.5.0+SongStudio sources, 9 URLs are attached to more than one `song_id`; two of the three audio-dedup false positives at score 1.0 came from such shared URLs.)
- **Source keys are free labels.** "사실 kind는 중요하지 않기 때문에 original_1, original_2 해도 되고, original_2013ver, original_2020remake 이런식으로 해도 됨". A key only has to be unique within the work's `sources` map; several URLs of the same kind get distinct keys.
- **A separately released version is its own work, linked to the original** ("related but different", 2026-12-10). A remix, a "movie ver.", or a cover single with its own title, arrangement and lyrics (e.g. `モニタリング` vs `モニタリング (Best Friend Remix)`, `前前前世` vs `前前前世 (movie ver.)`) keeps its own work id and records its relation to the original. A plain cover of the same composition, or the original artist's re-recording, stays the same work.
- **A translated version of the same song is the same work** (2026-12-28). `フクロウ` (KOKIA) and `부엉이` (이오몽), listed on 2026-12-10 as "related but different", are one work (`04b7e411`) after the user asked "중복 곡은 제발 normalization". The same request merged 14 other duplicate records. The catalog check now compares source URLs by video id, since `youtu.be/X` and `watch?v=X` had hidden three of those duplicates.
  > Draft: the relation's storage shape (a `related` field on the work vs a separate relations file) and its kind names are undecided.
- **Source URLs come from reputable channels only**: "유튜브 영상은 웬만해선 공신력 있는 채널을 쓴다. 아티스트 공식 채널, TJ/KY 노래방 공식 채널 등등. 불펌 계정을 찾지 않는다." (2026-12-10). The artist's or label's official channel and the official TJ/KY karaoke channels; re-upload and fan lyric channels are never used. Official live-feel performances and the original artist's remakes are allowed as extra sources: "라이브 현장감을 담기 위한 THE F1RST TAKE나 원작자 리메이크 등은 허용."
- **Karaoke MR keys come from the video's channel.** Each existing `karaoke_mr` URL is classified by its YouTube channel: the TJ channel gives `karaoke_tj`, the KY (금영) channel gives `karaoke_ky`, anything else is set aside for a human to decide.
- **Artist roles**: start from a minimal set (`vocal`, `composer`, `lyricist`, `arranger`, `feat`); any other string is allowed but the catalog check warns on it ("최소 집합에서 시작, 자유 문자열을 허용하되 warn.").
- **Language keys** (the keys of `title` and of an artist's name, besides `original`) follow the standard language tags (BCP 47, confirmed by the user, as in HTML `lang`: `ko`, `ja`, `en`, …). Reasonable extensions of that standard are accepted, e.g. a script subtag such as `ja-Latn` for romanized Japanese ("기본적으로 그 표준에 있는 lang 따를 거긴 함. 합리적인 확장은 받을것.").
- **Artist record** holds only the UUID and a localized `name` for now; more fields come later ("artist는 일단 name만 있고 나중에 추가."):

  ```
  { id: ..., name: { original: ..., ko: ..., ja: ..., en: ... } }
  ```

- **A medley is its own work.** A medley video is registered as a "메들리" work of its own, not attached to the works of the songs it contains.
- **External links**: a work record carries `externalLinks: { melon, spotify, ... }`, a map from service name to that service's page for the work. The v0.5.0 `external_ids` field holds only SongStudio song ids (`{"songstudio": 80702}`, 407 works); those move out of the work record (below), so `external_ids` goes away.
- **No SongStudio link in `externalLinks`** ("song studio는 굳이?"). SongStudio is an evaluation and DB-building reference, not a link shown with a work.
- **SongStudio ids leave the work record.** The SongStudio id → `song_id` map moves to a separate internal file (e.g. `catalog/songstudio_map.jsonl`). SongStudio is verification data for the first data mining, not data the catalog keeps long term ("song studio는 첫 데이터 mining에서 검증용이지 장기적으로 가져갈 데이터가 아님"). The map exists only for `scripts/import_songstudio.py` idempotency and for mapping LiveSingRangeEval setlist drafts to `song_id`s.
- **Merge keeps the work backed by the official upload**: "공식 살려 기존 데이터를 거의 다 판단 기준에 안 둬야 할듯" (2026-12-10). Existing data (an id's age, the v0.5.0 DB, demo timelines, local reference files) is not a criterion; the merged-away id is recorded in `catalog/merges.jsonl` and consumers are regenerated at the rebuild. Candidates come from audio similarity; a human confirms every merge.
- **`title.original` is one string; every language key is a list of titles, and its first entry is the display title.** Aliases become extra titles under their language ("original은 1개인데 ko같은건 여러개일 수 있겠다 alias 고려하면. \"혼자놀기 엔비, 한명찾기 엔비 등\""), e.g. `{ original: "…", ko: ["혼자놀기 엔비", "한명찾기 엔비"] }`.
- **Migration is an automatic draft**: `canonical_title`, `original_title` and `aliases` are sorted into `title` by an automatic draft ("자동 초안").
- **The migrated metadata is discarded and rebuilt by research** (2026-12-10). The scripted draft left 777 of 1031 works without `title.original` and filled titles from scraped SongStudio text and fan-translation upload titles; the user judged it contaminated: "이전 데이터베이스를 그냥 버리라는 거야", "생각이라는 걸 할 줄 아는 에이전트에게 parallel로 검색해서 위키가 됐든 좀 믿을만한 걸로 원본 텍스트 다시 검색하자", "이걸 대체 왜 스크립트로 데이터를 채우려고 한 거야". Every title and artist is re-established by a research agent from reliable sources (official channel or discography, Namuwiki, Wikipedia, VocaDB, Melon, Uta-Net), with the attached source URL as the work's identity and the old text only as a search hint; each value carries its evidence URL. Song facts are never filled by a script from an existing database.
- **The HTTP B+Tree DB is a read-only projection, never the primary store.** The sources of truth are the catalog (metadata with download URLs), the CQT feature cache, and the full-vector `.lcvdb.npz`; the HTTP DB is rebuilt from them for every release. Reasons (`src/live_caught/httpdb.py`): PQ compression cannot give the original vectors back, so it cannot be the source of truth; its packs are pinned by SHA-256 in `manifest.json` and served read-only over HTTP Range, so the format has no write path.

## Draft (not yet decided)

- **Known duplicates to merge** (present in the v0.5.0 catalog as separate `song_id`s): `白日` / `백일` (King Gnu); `晚餐歌` / `만찬가`.
- **Full human review of the catalog (metadata and source URLs) is planned** ("나중에 메타데이터/출처 디비도 한번 싹 인간 검수 해야겠네", 2026-12-10). Reason: list-A URL recovery showed many local reference files under `data/audio/originals/` do not fingerprint-match the official uploads (e.g. 온리 원더's local MR matches the official MV, its local "original" does not), so the source URLs inherited from them are unverified. Pending merges and title fixes go into that review.
- **Telling a medley from its component songs**: a medley shares audio with each song it contains, so a short window matches both; separating them needs longer context than one window ("좀 더 long context가 필요하다는 게 고민"). How detection gets that context is a long-term problem ("메들리-원곡 구분은 장기적 문제로 가보자"), not part of the catalog migration. Test material when it is picked up: the 팀파랑새 medley ("일단 팀파랑새 메들리를 테스트용도로 쓸 수 있긴 하다").
