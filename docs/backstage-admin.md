# Backstage admin

Design notes for the backstage admin. Build started 2026-12-10 ("ㅇㅇ 병렬로 진행"). The user's words are quoted where they set a rule.

Request (2026-12-10): "백스테이지 어드민을 슬슬 만들어야겠네. 1 디비관리 2 dev dataset 기반으로 모델 조정".

## Decided

- **Local only.** A page in the existing Vite app (`web/`) plus a small local Python API that writes `catalog/*.jsonl` directly. Every change stays a git diff of the catalog; no hosting, no login.
- **The human reviews; the agent edits** ("내가 UI로 수정을 하기보단 검토후 trustworthy or not을 전달하는 목적으로 쓰고싶어", 2026-12-10). The admin page shows catalog records and takes a verdict, trustworthy or not, plus an optional note; it has no edit form for works or artists. An AI agent reads the verdicts through the CLI and makes the fixes. The ground-truth tab keeps its boundary editor.
- **Verdicts are per field, recursively** ("필드마다, 재귀적으로"): any node of a work or artist record (the whole record, `title`, `title.ko[1]`, `sources.original`, one artist entry) can be judged. Judging a node records the verdict on every leaf under it; a node's shown status aggregates its leaves (all trusted -> trusted, any untrusted -> untrusted, otherwise partly reviewed).
- **A change resets the verdict** ("미검토로 초기화"): each verdict stores a hash of the value it was given on; when the value changes, that leaf is unreviewed again. Trustworthy only ever applies to a value a human saw.
- **Verdicts live in `catalog/reviews.jsonl`**, separate from `works.jsonl`.
- **A whole record can be rejected** ("당연히 reject 버튼도 있어야 할 거 같은데 곡이 아닌 건 걸러야 해서", 2026-12-10): a work that is not a song (an artist that is not an artist) gets a record-level "rejected" verdict, which an agent acts on by removing the record. A rejection is about identity, so a value edit does not clear it; "restored" undoes it.
- Source URLs play inline so a human can judge whether a URL is the official upload; the unrecovered list (`catalog/unrecovered_urls.jsonl`) is shown alongside.
- **Duplicates are prevented, not merged after the fact**: "중복 병합은 애초에 발생하면 안되고 AI 도움 받아야 함". The admin checks for an existing work, with AI help, before a work is created or renamed; there is no merge screen.
- **No build button**: "빌드 실행은 내가 안하고 스크립트로 배포할 때 해야 함". `scripts/build_db.py` runs inside the deploy script, not from the admin.
- **The admin exposes a CLI** ("그냥 저 어드민이 cli 노출하게 하셔"). Every admin operation (search works, create or rename a work, set a source URL, confirm ground truth, run a tuning pass) is also a CLI command (`scripts/admin.py`) calling the same `live_caught.admin` functions the HTTP API calls, so an AI agent such as Claude Code operates the catalog through it. The "AI 도움" for duplicate prevention is that agent using the CLI; the admin calls no AI API itself.
- **2. Model tuning on the dev dataset, in stages** ("둘 다 단계적으로"): first inference parameters (tracker lock conditions, stage thresholds) re-scored with LiveSingRangeEval on the dev set; retraining comes after. Each stage-1 run (parameters + scores) is saved and shown side by side with earlier runs, including per-VOD timeline differences.
- **`/confirm/` moves into the admin**: confirming LiveSingRangeEval ground truth becomes an admin tab; `/confirm/` goes away.

## Contract

One Python package `src/live_caught/admin/` holds every operation; `scripts/admin_server.py` (stdlib `ThreadingHTTPServer`, `127.0.0.1:5181`) and `scripts/admin.py` (CLI, JSON on stdout) are thin wrappers over it. The Vite dev server proxies `/api` to it; the page lives at `web/admin/`.

| Area | HTTP | CLI |
|---|---|---|
| works | `GET /api/works?q=`, `GET /api/works/{id}`, `POST /api/works`, `PATCH /api/works/{id}` | `admin.py works search/get/create/update` |
| duplicate check | `POST /api/works/dup-check {title, artists}` | `admin.py works dup-check` |
| artists | `GET /api/artists?q=`, `POST /api/artists`, `PATCH /api/artists/{id}` | `admin.py artists search/create/update` |
| unrecovered | `GET /api/unrecovered` | `admin.py unrecovered` |
| ground truth | `GET /api/gt`, `GET /api/gt/{video_id}`, `PUT /api/gt/{video_id}`, `GET /api/gt/{video_id}/media` (local video, byte ranges), `GET /api/gt/{video_id}/wave` (loudness, one byte per 20 ms) | `admin.py gt list/get/put` |
| tuning | `GET /api/tuning/params`, `POST /api/tuning/runs`, `GET /api/tuning/runs`, `GET /api/tuning/runs/{id}` | `admin.py tuning params/run/runs/show` |
| hints | `GET /api/hints?target=&status=open\|done\|all`, `POST /api/hints {target, text}`, `POST /api/hints/{id}/resolve {result}` | `admin.py hints list/add/resolve` |

The Ground truth tab opens at a place from its link: `/admin/#gt=<video_id>&t=2:58:46`. The player and the selected range move to that time.

- Reviews: `GET /api/reviews?target=work:<id>` (per-node status tree), `POST /api/reviews {target, path, verdict: "trusted"|"untrusted", note}`, `GET /api/reviews/queue?status=untrusted|unreviewed` (what an agent works from); CLI `admin.py reviews get/set/queue`. `catalog/reviews.jsonl` is append-only, one row per leaf: `{target, path: [..], value_sha, verdict, note, at}`; the latest row per (target, path) wins, and it counts only while `value_sha` equals the hash of the current value (canonical JSON, sha256). Rejection is one row `{target, path: [], verdict: "rejected"|"restored", note, at}` with no `value_sha`, accepted only at `path: []`; the latest such row per target decides. `GET /api/reviews` returns `rejected: {note, at} | null` beside `tree`; `queue?status=rejected` lists rejected records still in the catalog, and they drop out of the other queues. An agent deletes a rejected record from the catalog ("지워야지", 2026-12-10).
- Create and rename return HTTP 409 / CLI exit 3 with `{"duplicates": [...]}` when the duplicate check finds candidates, unless the request carries `"force": true`. The check is deterministic (normalized titles across all language keys, plus shared artists); judging the candidates is the agent's or the human's job.
- Every write validates the whole catalog with the `scripts/check_catalog.py` rules before replacing the file atomically (temp file + rename); an invalid result is rejected with the error list.
- Tuning runs are stored under `artifacts/tuning_runs/<run_id>/` (parameters, scores, per-VOD timelines); stage-1 parameters are the `StreamTrackerConfig` fields in `src/live_caught/tracking.py`.

- Ground-truth edits save themselves after each change. `PUT` refuses empty, overlapping or unknown-song timelines. The editor shows no model output beyond the draft ranges, so the labels stay independent of the model being scored.

Start it with `.venv/bin/python scripts/admin_server.py` and, in `web/`, `npx vite --port 5180`; the public page is at `http://localhost:5180/` and the editor at `http://localhost:5180/admin/#gt`. The user wants pages opened in the default browser, not a preview pane. Hints (`catalog/hints.jsonl`) are append-only research notes per record, independent of review verdicts.

An agent starts both as `systemd-run --user` units (`live-caught-api`, `live-caught-web`, `Restart=always`), because a server started inside an agent session is stopped with that session: on 2026-12-11 at 02:22 that cut playback while a recording was being labelled. `systemctl --user restart live-caught-api` restarts one; `systemctl --user stop live-caught-api live-caught-web` stops both. The units are transient, so start them again after a reboot.

Run both from the repository root:

```sh
systemd-run --user --unit=live-caught-api -p Restart=always -p RestartSec=1 -p WorkingDirectory=$PWD -p StandardOutput=append:$PWD/artifacts/admin_server.log -p StandardError=append:$PWD/artifacts/admin_server.log $PWD/.venv/bin/python -u scripts/admin_server.py
```

```sh
systemd-run --user --unit=live-caught-web -p Restart=always -p RestartSec=1 -p WorkingDirectory=$PWD/web -p StandardOutput=append:$PWD/artifacts/vite.log -p StandardError=append:$PWD/artifacts/vite.log $(mise which node) node_modules/vite/bin/vite.js --port 5180 --strictPort
```

`web/vite.config.ts` also builds `admin/index.html`, so the Pages build ships the admin page shell; without the local API it has no data.

## Draft (not yet decided)

> - Model tuning stage 2 (retraining): how a run is started and watched from the admin.
