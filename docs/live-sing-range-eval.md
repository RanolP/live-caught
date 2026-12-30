# LiveSingRangeEval

Evaluation of live-caught on full, uncut stream VODs: every time range of a VOD carries one ground-truth label, and the model's timeline is scored against those ranges.

## Decided (2026-12-09)

- **Name**: `LiveSingRangeEval`.
- **Dataset version**: `1.0.1` ("이 데이터셋을 1.0.1로 부르자", 2026-12-30). The hand-labelled VODs are `3TCowdo4WN4` and `8Xlc9NOKjMY` (`dev`) and `y6AVt4Q3aCg` (`test`, labelled 2026-12-30). The other files in `eval/live_sing_range/` are machine drafts.
- **Label per time range**: exactly one of `song_id` (a UUID in `catalog/works.jsonl`), `Unknown Song` (singing a song that is not in the DB), `Not Singing` (talk, silence, background music, and a recording of the streamer's own cover played on stream, however loud: "조금 크게 튼 자기 커버임. 가창이 아닌 것", 2026-12-30).
- **Data use**: evaluation only, never model training (see `docs/model-design.md` §5.1). VOD audio stays local and is never hosted or committed.
- **Ground-truth workflow**:
  1. The streamer's SongStudio setlist (`api.songstudio.live/api/v1/artist-profiles/<slug>/performances/<id>`) is the draft of which songs were sung and in what order. It carries no per-song timestamps and no VOD link.
  2. The model proposes start/end times for each setlist song, constrained to the SongStudio order (the model only places boundaries; it does not choose songs).
  3. A human confirms or edits every range, and adds ranges SongStudio missed.
  4. Both the model-proposed and the human-confirmed times are stored, so the boundary bias introduced by step 2 can be measured as the distribution of (confirmed − proposed).
- **Splits**: streamer-disjoint `dev` / `test`. Thresholds (null, singing) are chosen on `dev` only; `test` is scored once with the chosen thresholds and never used to adjust them. All VODs of one streamer go to the same split.

- **One streaming run**: the system runs once over the audio as it arrives. At time t it emits a live label using only audio up to t. Once part of the stream is in the past, it may revise that part's labels and boundaries with the audio that came after; the past of an online run is offline. The **final timeline** is the output after all revisions. Detection latency is scored on the live labels; boundary error is scored on the final timeline.
- **Metrics** (three axes):
  1. **Trustness**: no type I errors (a song is reported where the truth is `Unknown Song` / `Not Singing`) and no type II errors (a sung DB song is missed), plus **misidentification** (singing detected, but the wrong `song_id`). Reported as the 3×3 confusion matrix over `song_id` / `Unknown Song` / `Not Singing`, with wrong-`song_id` counted separately inside the `song_id` row.
  2. **Range Robustness**: small start/end error of each continuous range of the final timeline (target subsecond, i.e. |error| < 1 s at each boundary), plus **fragmentation** (how many predicted pieces one true range splits into, and label flips inside a true range).
  3. **Computation Efficiency**: CPU time and memory usage, plus **detection latency** (seconds from a true range's start to the first correct live prediction, target within 5 s).

- **CPU time and memory**: reported as the mean and the median across VODs.
- **No setlist-level metric**: setlist-level precision/recall is not reported.
- **VOD mapping**: SongStudio performances have no VOD link. Candidates are generated automatically by date (performance `performedAt` and the VOD's stream start on the same day), and a human approves the pair while confirming the ground truth. Example candidate: performance 15428 (2026-10-08) ↔ `y6AVt4Q3aCg`.
- **File format**: one JSON file per VOD at `eval/live_sing_range/<video_id>.json`, each range carrying `start`, `end`, `label`, `proposed_start`, `proposed_end`. No audio is stored.
- **Confirm tool**: the Ground truth tab of the backstage admin (`docs/backstage-admin.md`), a range editor on local video ("구간 에디터 달아서 로컬 비디오에 태깅해줄게", 2026-12-11) with 0.1 s steps. `scripts/fetch_vod_video.sh` builds that video from a 480p picture and the same `.opus` file the evaluation reads, so both share one clock. A file becomes `confirmed` when every range, `Not Singing` included, is checked and the setlist pairing is approved.

- **`test` streamers**: 두간 and 레드 are in `test`, so every VOD of theirs (including the demo VODs `y6AVt4Q3aCg` and `qeb-JSvRrsU`) is `test`. `dev` uses only other streamers.

## Site score table (2026-12-12)

The eval table on the site (`web/index.html`, section `#eval`) compares model versions, not VODs ("A1 A2에 대해 측정하지 말고 모델 버전에 대해 측정할 것"). `scripts/score_site_eval.py` computes it from the recordings of dataset `1.0.1` (`configs/lsreval.json`): the `dev` VODs A1 `3TCowdo4WN4` and A2 `8Xlc9NOKjMY` and the `test` VOD `y6AVt4Q3aCg`. Every row is the mean over the three. `eval/releases/<version>.json` holds the ranges and places each release printed for them; `scripts/release.py` writes the file of a new release. `v0.7.0` to `v0.7.2` share one set of weights and one DB, so one file (`v0.7.0.json`) stands for all three.

Scores published before 2026-12-30 were the mean over A1 and A2 only (`v0.8.0-pre.2` Overall 83.0).

- **Trust rows**
  - Time labelled correctly: share of the VOD (0.1 s grid) whose class matches the hand label.
  - Database songs found: share of hand DB-song ranges whose most-covering predicted label is that same `song_id`.
  - Songs outside the database flagged: share of hand `Unknown Song` ranges whose most-covering predicted label is `Unknown Song`.
  - No misidentification: 1 − (seconds a wrong `song_id` is named) / 10.
  - No false alarm: 1 − 10 × (seconds a DB song is named over hand `Not Singing` / `Unknown Song`) / (seconds of hand DB songs). A predicted range that also overlaps the same song in the hand labels is skipped: running past that song's end is a boundary error, scored only by Boundary Detection. This replaced the earlier "−100% per 20 s" form, which penalised one overrun in both this row and Boundary Detection.
- **Positions rows**
  - Boundary Detection: mean over every start and end of max(−1, 1 − |error| / 2.5 s).
  - Song Consolidation: share of hand ranges covered by exactly one predicted piece.
  - Position Detection: of the seconds a hand song is named inside its range, the share in which the shown place in the original is within 1 s of the true one. It uses the live output, so nothing at time t uses audio after t. A place shown for a recording the stream does not match counts as wrong. A song that is never named does not count here; Database songs found covers it.
    - Truth: `eval/song_positions.json`, the stream time at which each recording would have started, found by matching the stream audio with that recording. `null` marks a recording that does not match. A take is left out, and its time is not counted, when no recording's place could be confirmed; 18 of the 33 song takes of `y6AVt4Q3aCg` are left out.
    - Releases: every column runs that release's weights and DB through the current rule (`src/live_caught/song_position.py`). Only the `v0.8.0-pre.2` DB has band levels, so the older ones stop at the voting step.
    - The rule was corrected on A1 after its first score, which moved `v0.8.0-pre.2` from 79.5% to 96.4% on A1 and A2.
- **Overall**: half the mean of the Trust rows plus half the mean of Boundary Detection and Song Consolidation, each row clamped to [−1, 1]. Position Detection is left out, so Overall stays comparable with the values already published.

## Draft (not yet decided)

- **Subsecond vs. current resolution**: the current timelines step at `hop_s` = 2.0 s, so boundaries are quantized to 2 s; meeting the offline subsecond target needs a finer hop or a boundary-refinement pass. Ground-truth boundaries must be confirmed at finer than 1 s.
