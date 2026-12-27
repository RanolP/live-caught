# Prior work survey for live-caught

Survey date: 2026-12-18. Written by a research worker for positioning and comparison planning.

## How to read this

**What live-caught does.** It labels every moment of an uncut singing livestream, on a 0.1 s grid, as one of three things: a DB song_id, Unknown Song, or Not Singing.

- **Audio conditions:** live vocals over a karaoke MR, ±6 st key shifts, SYNCROOM collabs, chatter, and stream compression.
- **Reference DB:** official Originals plus karaoke MRs. v0.5.0 has 549 songs and 1,050 arrangements.
- **How it runs:** online, and it may revise past labels later.
- **Model:** 1.33M params, 128-d embeddings over 8 s shingles, 9.19 ms per shingle on 1 CPU thread. Matching widens progressively over 8, 16 and 24 s. Open-set rejection uses AS-Norm.

**Fields.** Each item lists:

- Cite/URL
- Task
- Assumptions: known artist, covers, open-set, online
- Query
- Reference DB
- Dataset and its availability
- Code/checkpoint
- Metrics and headline numbers
- Compute

**Marks.**

- **COMPARABLE-NOW:** we can run it today under the same DB conditions.
- **COMPARABLE-WITH-WORK:** possible, but something is missing; the item says what.
- **NOT-COMPARABLE:** the item says why.

**Verification.** "Verified" means I saw the paper or project page, or a search excerpt from it, in this session. Claims I could not check are tagged `[unverified]` and also collected in the last section.

**Overall finding.** No prior system matches all of live-caught's conditions at once:

- the whole uncut stream, labelled densely
- singing over karaoke MR
- key shifts
- an open-set Unknown Song label
- an explicit Not Singing label
- online operation with revision
- a CPU-only model of about 1 MB

Two families come closest:

- **Setlist identification** (Wang 2014, ASID 2021, Nowon 2026): whole concerts, but offline. The windows are 120 s or longer, and no labels are dense.
- **VTuber hobby tools** (vsong, AutoSlicer-v2): find the singing regions but name songs through metadata or Shazam, not through a content-based cover model.

---

## A. Setlist identification and live-song ID

### A1. Wang, Yang, et al., "Automatic set list identification and song segmentation for full-length concert videos", ISMIR 2014

- **Cite/URL:** https://homepage.iis.sinica.edu.tw/papers/whm/17691-F.pdf
- **Task:**
  - Given a full concert video and the artist's studio catalogue, output the ordered setlist and each song's start and end.
  - This is the closest task definition to ours: whole-stream segmentation plus ID.
- **Assumptions:**
  - Known artist: the DB is that artist's studio tracks.
  - The live versions are covers of the studio versions.
  - Closed-set for songs, but it handles non-song parts such as talk and encores implicitly through the segmentation.
  - Offline.
- **Query:** the full concert. Fragments are matched by a greedy search over the whole concert.
- **Reference DB:** 1,152 studio tracks over 10 artists, for example Coldplay 96, Green Day 184 and Bon Jovi 205.
- **Dataset:** 20 concerts. The audio is not distributed: the concerts came from YouTube and the IDs are not published `[unverified: no public list found]`.
- **Code/checkpoint:** none found.
- **Metrics:** for live song ID, MAP and P@1 against random (MAP 0.046):

  | Method | MAP | P@1 |
  |---|---|---|
  | Landmark audio fingerprint | 0.060 | 0.048 |
  | Chroma CSID | 0.915 | 0.904 |

  They also score setlist edit distance and boundary deviation.
- **Compute:** not reported in a comparable way.
- **Mark:** NOT-COMPARABLE, because the data is unavailable.
  - The protocol of setlist accuracy plus boundary error is a good template for our boundary score.
  - The AF vs CSID gap (0.06 vs 0.92) is the canonical citation for why fingerprinting fails on live and sung versions.

### A2. Rafii, Coover, Han, "An audio fingerprinting system for live version identification using image processing techniques", ICASSP 2014

- **Cite/URL:** https://zafarrafii.com/Documents/Conferences/Rafii-Coover-Han%20-%20An%20Audio%20Fingerprinting%20System%20for%20Live%20Version%20Identification%20using%20Image%20Processing%20Techniques%20-%202014.pdf
- **Task:** identify which studio song a short live recording is.
- **Assumptions:** known artist (50–100 songs per artist, 10 artists), closed-set, single query.
- **Query:** 6–9 s excerpts from live albums.
- **Method:**
  - CQT from C3 to C8 at quarter-tone resolution, 0.13 s frames.
  - Binarised with an adaptive median threshold over a 35x15 window.
  - Hamming similarity searched over ±10 quarter-tones (±5 st) and over ±20% tempo with a Hough transform.
  - Same idea as our key-shift handling, in a fingerprint.
- **Reference DB:** studio albums of the 10 artists.
- **Dataset:** Gracenote-internal, proprietary.
- **Code:** none.
- **Metrics:** top-1 0.77 at 6 s and 0.86 at 9 s.
- **Compute:** about 10 s per query, as reported by Tsai.
- **Mark:** NOT-COMPARABLE (data proprietary, no code).
  - It is reimplementable from the paper as a pitch-shift-aware CQT fingerprint baseline on our DB.

### A3. Tsai, Prätzlich, Müller, "Known-artist live song ID: a hashprint approach", ISMIR 2016; extended in IEEE TMM 2017

- **Cite/URL:** https://archives.ismir.net/ismir2016/paper/000098.pdf and https://pages.hmc.edu/ttsai/assets/LiveSongID_TMM17.pdf
- **Task:** same as A2, with phone recordings at a concert. GPS and the event schedule are assumed to give the artist.
- **Assumptions:** known artist, closed-set, single short query.
- **Query:** 6 s cellphone recordings.
- **Reference DB:** the artist's studio tracks, each augmented with 9 pitch shifts (±4 quarter tones).
- **Dataset:** the Gracenote live song ID benchmark, proprietary.
- **Code:** https://github.com/evhub/live-song-id is a third-party Python replication of the TMM 2017 hashprint (no license file, last push 2018-04-13).
  - It ships code only. Its data comes from https://github.com/evhub/song-annotation-db, whose README says to copy the `data`, `songs` and `db` folders from `/home/evhub/ttemp/song-annotation-db/`, a path on the author's own machine; the repo holds no audio or labels (checked 2026-12-18 04:16 KST).
  - So it gives the hashprint method, not the Gracenote benchmark.
- **Metrics:** MRR 0.68 (Rafii) vs 0.79 (hashprint2). Runtime 10 s vs 0.9 s per query.
- **Compute:** CPU, sub-second per query.
- **Mark:** NOT-COMPARABLE (data). The method is reimplementable, and the hashprint is CPU-light, which makes it a fair "light baseline".

### A4. Yesiler, Molina, Serrà, Gómez, "Investigating the efficacy of music version retrieval systems for setlist identification", ICASSP 2021 (ASID dataset)

- **Cite/URL:** arXiv 2101.02098; https://github.com/furkanyesiler/setlist_id (AGPL-3.0)
- **Task:** setlist ID (SLI) on whole concerts with a sliding window, using a VI system as the matcher.
- **Assumptions:**
  - The reference set is a fixed catalogue, either the concert artists' songs or 56.8k refs with distractors.
  - Open-set in practice: windows over talk or unknown songs must score low.
  - Offline.
- **Query:** windows of 120, 180 or 240 s, with hops of 15, 30 or 60 s.
- **Reference DB:** 1,298 refs (90.1 h) in the base set; a 56.8k-ref distractor set for the scale test.
- **Dataset: ASID**
  - 75 concerts (10 dev, 65 eval), 99.5 h in total, 21.7 min to 2.5 h each, 5 genres.
  - Each concert has an audio-quality class: AQ-A, AQ-B or AQ-C.
  - What is released:
    - pre-extracted cremaPCP features and onset envelopes
    - YouTube and SoundCloud links
    - timestamp annotations: ASID-Annotations.xlsx and the dev/eval groundtruth CSVs
  - `download_asid.py` pulls the files from Google Drive or Zenodo.
  - Raw audio is not released. A 2026 re-run (A5) rebuilt 62 of the 65 eval concerts, so a few links have died.
- **Code:** the setlist_id repo has the pipeline for Re-MOVE, Qmax and 2D-FTM.
- **Metrics:**
  - DAP and DLP: detection precision over segments and over the length.
  - Industrial-style metrics.
  - Headline: 68% of segments identified (35–77% by genre), and 56% with the 56.8k refs.
- **Compute:** Qmax is the slowest; Re-MOVE is cheap once features are extracted.
- **Mark:** COMPARABLE-WITH-WORK.
  - Missing: re-download the concert and reference audio from the links (cremaPCP alone does not fit our CQT front end).
  - Map our 0.1 s labels to their segment-level DAP/DLP.
  - Re-run with 8–24 s windows as well as their 120 s.
  - Highest-value public benchmark for "whole performance, open catalogue".
- **Access status (checked 2026-12-18 00:34 KST, rechecked 04:20 KST):** blocked.
  - All six Google Drive files in `setlist_id/asid_paths.json` (HEAD `9304dd8`) return HTTP 404: `ASID_metadata.zip`, `ASID_{development,eval}_{concerts,references}.zip` and `ASID_onsets.zip`.
  - No mirror turned up on Zenodo, on the two GitHub forks, on HuggingFace or in Wayback CDX.
  - Without `ASID_metadata.zip` (`ASID-Annotations.xlsx` with the concert YouTube URLs, plus `ASID_{eval,development}_groundtruth.csv`) there are no links and no ground truth. The only public scrap is the Metallica sheet in `ASID-annotations_notebook.ipynb` (`IA9xKr_Dmek`).
  - Ferraro and Correya (arXiv 2611.17070, 2026-11) also write that "the ASID dataset was not available at the time of conducting this work". They rebuilt the audio themselves: 62 of 65 eval concerts plus the 10 dev concerts. The rebuilt set and its links are not released.
  - The user decided not to contact the authors ("메일 보내지 마", 2026-12-18), so the ASID comparison is shelved until the metadata reappears publicly.
  - Scorer: `create_result_reports.py` still works (AGPL, run from its own checkout).
    - Results CSV: no header, columns `concert, q_start, q_end, ref_name, r_start, r_end, conf`, higher `conf` wins overlaps.
    - Ground-truth CSV: `concert, ref, start, end`.
    - The no-SVM figures are the block printed "before the classifier".
    - FP lowers neither DAP nor DLP, so report TP and FP beside them.
  - `concert_subsets.json` lists the 65 eval concert slugs by AQ class and genre (AQ-A 32, AQ-B 18, AQ-C 15).

### A5. Ferraro, Correya (Nowon), "Evaluation of music version retrieval methods for setlist identification in live concerts", arXiv 2611.17070 (2026)

- **Cite/URL:** https://arxiv.org/abs/2611.17070
- **Task:** re-run ASID SLI with modern VI models.
- **Assumptions:** same as A4.
- **Query:** windows of 120 s with a 30 s hop.
- **Reference DB:** ASID refs.
- **Dataset:** ASID rebuilt to 62 eval concerts. They note that ASID audio "was not available at the time", so they rebuilt it from the links.
- **Code:** none for their internal model, NAVE. The public CLEWS checkpoint was used as-is (1024-d).
- **Metrics:**

  | System | DAP | DLP | TP / FP / FN |
  |---|---|---|---|
  | Re-MOVE (paper) | 0.803 | 0.605 | |
  | Re-MOVE (re-run) | 0.779 | 0.573 | |
  | CLEWS | 0.903 | 0.689 | 975 / 272 / 109 |
  | NAVE (internal, 256-d) | 0.910 | 0.705 | |

  - NAVE by audio quality: AQ-A 0.897, AQ-B 0.971, AQ-C 0.862.
  - A music-presence gate gave modest gains.
  - They say ASID metrics ignore boundary precision, the same gap our boundary score targets.
- **Compute:** GPU for CLEWS and NAVE; not detailed.
- **Mark:** COMPARABLE-WITH-WORK, same work as A4.
  - These are the current SOTA reference numbers. Running our model in their protocol gives a direct line in their table.

### A6. Hakala, Kincy, Virtanen, "Automatic live music song identification using multi-level deep sequence similarity learning", EUSIPCO 2024

- **Cite/URL:** arXiv 2501.08129; https://eurasip.org/Proceedings/Eusipco/Eusipco2024/pdfs/0000031.pdf
- **Task:** live recording to studio track ID, with whole tracks as queries.
- **Assumptions:** known catalogue, closed-set, offline, whole-track queries.
- **Reference DB:** 678 tracks, 37 artists.
- **Dataset:** custom live set, private `[unverified: no release found]`.
- **Code:** none found.
- **Metrics:** MAP 0.902 and top-1 87.4% on the live set; Covers80 MAP 0.641.
- **Compute:** GPU training; not reported for inference.
- **Mark:** NOT-COMPARABLE (private data, whole-track closed-set).

### A7. MIREX 2015 Set List Identification task

- **Cite/URL:** https://music-ir.org/mirex/wiki/2015:Set_List_Identification
- **Task:** setlist and boundary output for full concerts, given an artist catalogue.
- **Assumptions:** known artist, offline.
- **Dataset:** MIREX-internal (evaluated on the server side), not distributed. The task ran briefly.
- **Code:** submissions are not archived publicly.
- **Metrics:** setlist edit distance and boundary error, as in Wang 2014.
- **Mark:** NOT-COMPARABLE (data unavailable).
  - Its metric definitions are worth borrowing for a setlist-level score next to our per-0.1 s score.

---

## B. Version / cover song identification models with public weights

### B1. CLEWS: Serrà, Araz, Bogdanov, Mitsufuji, "Supervised contrastive learning from weakly-labeled audio segments for musical version matching", ICML 2025

- **Cite/URL:** https://github.com/sony/clews (MIT); checkpoints at https://zenodo.org/records/15045900 (20.6 GB)
- **Task:** segment-level version matching.
  - Trained on segments, with best-pair/segment-level losses.
  - Retrieves with segment queries or whole tracks.
- **Assumptions:** covers; closed-set retrieval; offline; GPU.
- **Query:** 20 s segments up to whole tracks; the paper evaluates both.
- **Reference DB:** SHS100K-test and DVI-Test.
- **Dataset:** SHS100K and Discogs-VI-YT. Both are YouTube-ID based, so the audio must be self-collected.
- **Code/checkpoint:** Zenodo bundle with:
  - clews.zip (8.7 GB)
  - reimplementations, each trained on SHS and on DVI: bytecover2x.zip (8.9 GB), coverhunterc (906 MB), cqtnet (1.6 GB) and dvinetp (514 MB)
  - `inference.py` runs on folders of audio.
- **Metrics:**
  - SOTA MAP on SHS100K and DVI, both for segments and whole tracks.
  - On ASID: DAP 0.903, DLP 0.689 (A5).
- **Compute:** large CQT-based ResNet; GPU-class. Embeddings are 1024-d per Nowon `[unverified: exact param count]`.
- **Mark:** COMPARABLE-NOW.
  - Code and weights are downloadable under MIT and run on raw audio, so it can embed our DB and our eval streams directly.

### B2. Re-MOVE: Yesiler, Serrà, Gómez, "Less is more: faster and better music version identification with embedding distillation", ISMIR 2020

- **Cite/URL:** https://github.com/furkanyesiler/re-move (AGPL-3.0)
- **Task:** whole-track VI with compact embeddings, distilled down to 256-d or lower.
- **Assumptions:** covers, closed-set, offline.
- **Query:** whole track as cremaPCP (hop 4096 at 44.1 kHz), extracted via acoss.
- **Reference DB:** Da-TACOS.
- **Dataset:** Da-TACOS (C2).
- **Code/checkpoint:** pretrained weights are in `saved_models`.
- **Metrics:** Da-TACOS MAP about 0.52 at 256-d `[unverified: exact figure]`; ASID DAP 0.803 / DLP 0.605.
- **Compute:** light. 5.77 s per query per the ByteCover3 table, dominated by feature extraction.
- **Mark:** COMPARABLE-NOW.
  - Needs a cremaPCP extractor (acoss) on our audio.
  - AGPL is fine for evaluation, but do not link it into the product.

### B3. ByteCover3, Du et al., ICASSP 2023

- **Cite/URL:** arXiv 2303.11692
- **Task:** short-query VI with local features and a local alignment loss (LAL), 512-d.
- **Assumptions:** covers, closed-set.
- **Query:** whole tracks, or 30 s segments for the short-query result.
- **Reference DB:** SHS100K-test, Da-TACOS, Covers80.
- **Dataset:** SHS100K (YouTube IDs only), Da-TACOS (features), Covers80 (audio).
- **Code:** not released. The nearest public proxy is the CLEWS bytecover2x reimplementation (B1).
- **Metrics:**

  | Benchmark | ByteCover3 MAP | ByteCover2 MAP |
  |---|---|---|
  | Covers80 | 0.927 | |
  | Da-TACOS | 0.703 | |
  | SHS100K-test, full | 0.824 | |
  | SHS100K, 30 s queries | 0.734 | 0.430 |

- **Compute:** 731 ms total vs Re-MOVE 5,772 ms (their table).
- **Mark:** NOT-COMPARABLE as itself (no code). Use the CLEWS bytecover2x checkpoint as a stand-in.

### B4. ByteCover reimplementation (Orfium)

- **Cite/URL:** https://github.com/Orfium/bytecover ; checkpoint https://orfium-research-papers.s3.amazonaws.com/bytecover/orfium-bytecover.pt
- **Task:** whole-track VI, ByteCover1/2 style (ResNet-IBN on CQT, 2048-d by default) `[unverified: dim]`.
- **Assumptions:** covers, closed-set.
- **Dataset:** trained on SHS100K.
- **Code/checkpoint:** public repo and an S3 checkpoint. The license was not checked `[unverified]`.
- **Metrics:** reported in the repo README as close to the paper `[unverified]`.
- **Compute:** ResNet50-class, GPU.
- **Mark:** COMPARABLE-NOW (raw audio in, embedding out). Second choice after CLEWS's bytecover2x.

### B5. CoverHunter, Liu et al., 2023

- **Cite/URL:** arXiv 2306.09025; https://github.com/Liu-Feng-deeplearning/CoverHunter
- **Task:** VI with a Conformer and a coarse-to-fine alignment for chunked training. Embeddings are 128-d, the same size as ours.
- **Assumptions:** covers, closed-set.
- **Dataset:** SHS100K, Da-TACOS, Covers80.
- **Code/checkpoint:** the official PyTorch code is public. The license was not seen `[unverified]`, and a pretrained checkpoint from the authors was not confirmed `[unverified]`. The CLEWS Zenodo bundle has a reimplementation, coverhunterc.
- **Metrics:** paper SOTA on SHS100K-test at the time (MAP about 0.86 `[unverified]`).
- **Compute:** Conformer, GPU.
- **Mark:** COMPARABLE-NOW through the CLEWS coverhunterc checkpoint. With the official code it is COMPARABLE-WITH-WORK (license and weights to confirm).

### B6. Discogs-VINet, Araz et al., ISMIR 2024 / MIREX 2024

- **Cite/URL:** https://github.com/raraz15/Discogs-VINet ; checkpoints in `logs/checkpoints`
- **Task:** VI trained on Discogs-VI-YT.
- **Assumptions:** covers, closed-set.
- **Dataset:** Discogs-VI-YT (C1).
- **Code/checkpoint:** public.
- **Metrics:** 2nd place in MIREX 2024 CSI.
- **Compute:** CQT CNN, moderate.
- **Mark:** COMPARABLE-NOW. It is trained on a broader, more pop-diverse set than SHS, which matters for J-pop and K-pop coverage.

### B7. CQTNet and DVINet+ (reimplementations in the CLEWS bundle)

- **Cite/URL:** https://zenodo.org/records/15045900 (cqtnet 1.6 GB, dvinetp 514 MB)
- **Task:** classic CQT CNN VI (Yu et al. 2020), and an improved DVINet.
- **Assumptions:** covers, closed-set.
- **Code/checkpoint:** in the CLEWS repo and Zenodo bundle, MIT.
- **Metrics:** baselines in the CLEWS paper.
- **Compute:** CQTNet is small, about 1–3M params `[unverified]`, close to our 1.33M.
- **Mark:** COMPARABLE-NOW. CQTNet is the fairest size-matched VI baseline against our model.

### B8. CoverDetectionHub (aggregator)

- **Cite/URL:** https://github.com/cncPomper/CoverDetectionHub
- **Task:** one interface to ByteCover, CoverHunter, LyriCover (Whisper ASR + n-grams) and Re-MOVE.
- **Assumptions:** pairwise cover detection, closed-set.
- **Code/checkpoint:** wrappers; weights point to the upstream checkpoints `[unverified: license]`.
- **Mark:** COMPARABLE-NOW as a harness for running several baselines and a lyrics-based detector on our pairs.

### B9. TME LyraC-Net (Interspeech 2022) and MuCrossCover (MIREX 2025)

- **Cite/URL:** https://futuremirex.com/portal/wp-content/uploads/2025/cover-song-identification/MuCrossCover3.pdf
- **Task:**
  - LyraC-Net: WideResNet VI, 1024-d.
  - MuCrossCover: a 512-d multimodal Transformer trained on SHS, submitted to MIREX 2025 CSI.
- **Assumptions:** covers, closed-set.
- **Code:** not released (Tencent Music).
- **Metrics:** MIREX 2025 leaderboard `[unverified: placement]`.
- **Mark:** NOT-COMPARABLE (closed). Cite it as the industrial Chinese state of the art.

### B10. QQ Music (Tencent) segment-level cover detection (industry write-up)

- **Cite/URL:** https://cloud.tencent.cn/developer/article/2274089
- **Task:** detect which song a segment covers, used for livestream "fake singing" (lip-sync) detection and copyright.
- **Assumptions:**
  - Online-ish segments; a closed DB of the QQ Music catalogue.
  - No tempo change is supported in the HPCP-offset matcher.
- **Method:**
  - HPCP embedding sequences matched with a fingerprint-style offset histogram.
  - Fused with a singing-ASR model trained on tens of thousands of hours (RTF < 0.3, CER about 15%).
- **Metrics:** fusion precision about 90%.
- **Code/data:** closed.
- **Mark:** NOT-COMPARABLE (closed).
  - The application (livestream singing) matches ours; this is the strongest evidence of industrial demand in Chinese live streaming.

### B11. Vaglio et al. (Deezer), "The words remain the same: cover detection with lyrics transcription", ISMIR 2021

- **Cite/URL:** https://archives.ismir.net/ismir2021/paper/000089.pdf
- **Task:** cover detection by fusing lyrics ASR with tonal features.
- **Assumptions:** covers with vocals, closed-set, offline.
- **Dataset:** internal Deezer data plus public test sets `[unverified: which]`.
- **Code:** not found `[unverified]`.
- **Metrics:** lyrics fusion improves over tonal-only.
- **Mark:** NOT-COMPARABLE (no code).
  - It is the design reference for adding a lyrics channel, which matters for Japanese and Korean karaoke where the melody is shared but the lyrics identify the song.

### B12. LIVI: lyrics-informed version identification (Springer LNCS, 2026)

- **Cite/URL:** https://link.springer.com/chapter/10.1007/978-3-032-21289-4_4
- **Task:** VI using lyrics embeddings.
- **Assumptions:** closed-set.
- **Code/data:** not checked `[unverified]`.
- **Mark:** NOT-COMPARABLE until code is found.

### B13. Levine and Levitan, generative retrieval for CSI, ICECCME 2026

- **Cite/URL:** https://github.com/gabelev/generative-retrieval-csi
- **Task:** a T5 decoder maps audio to semantic IDs built from CLEWS embeddings.
- **Assumptions:** fixed catalogue, closed-set.
- **Metrics:** MRR 0.71 on a 3,192-track catalogue; 0.000 on unseen songs.
- **Mark:** NOT-COMPARABLE.
  - It cannot add DB songs without retraining, while we add arrangements by embedding only.
  - Useful as a counter-example in positioning.

### B14. Hachmeier et al., robustness of CSI on YouTube covers (2025)

- **Cite/URL:** https://arxiv.org/html/2501.01333v1
- **Task:** evaluate CSI models (including CoverHunter and ByteCover reimplementations) on noisy YouTube versions (SHS-YT); also metadata plus audio fusion (NLP4MusA 2024).
- **Assumptions:** closed-set, offline.
- **Dataset:** SHS-YT metadata.
- **Metrics:** performance drops on user-generated covers.
- **Mark:** COMPARABLE-WITH-WORK. Their evaluation subset of user-generated covers is closest to our VTuber singing; we would need to collect the YouTube audio.

---

## C. Version-ID datasets

### C1. Discogs-VI and Discogs-VI-YT, Araz et al., ISMIR 2024

- **Cite/URL:** https://zenodo.org/records/13983028 (main.zip 1.4 GB); https://github.com/MTG/discogs-vi-dataset
- **Contents:**
  - Discogs-VI: about 1.9M versions in 348k cliques.
  - Discogs-VI-YT: 493k versions in 98k cliques.
- **Availability:** metadata, YouTube IDs and CQT features are released; audio is not. The license is on Zenodo `[unverified: exact CC terms]`.
- **Mark:** COMPARABLE-WITH-WORK.
  - Its CQT features do not match our front end (144-bin, 25 fps), so we need audio via the YouTube IDs.
  - Useful to test generic VI ability on the test split.

### C2. Da-TACOS, Yesiler et al., ISMIR 2019

- **Cite/URL:** https://mtg.github.io/da-tacos
- **Contents:** a 15k-song benchmark with 1k works of 13 versions each, plus a cover-analysis subset.
- **Availability:** features only (HPCP, cremaPCP, MFCC and others) on Google Drive; no audio.
- **Mark:** COMPARABLE-WITH-WORK. Our model needs audio, so only Re-MOVE-style feature baselines run as-is.

### C3. SHS100K (official 2025 release)

- **Cite/URL:** https://github.com/second-hand-songs/shs-100k
- **Contents:** about 10k works and 100k performances, as metadata plus YouTube IDs.
- **Availability:** audio must be self-downloaded, and link rot is known.
- **Mark:** COMPARABLE-WITH-WORK (audio collection). It is the de-facto benchmark: CLEWS, ByteCover and CoverHunter all report on it.

### C4. DiVers / YVI, Hachmeier 2026

- **Cite/URL:** https://zenodo.org/records/21396813 (data); https://zenodo.org/records/21819576 (benchmark checkpoints, DVINetX and fine-tuned CLEWS); arXiv 2608.04543; https://github.com/progsi/divers_benchmark
- **Contents:** DiVers-L has 1.10M versions over 95k works, adding 600k YouTube versions including user covers.
- **Availability:** metadata, IDs and checkpoints; no audio.
- **Mark:** COMPARABLE-WITH-WORK.
  - It is the newest and most UGC-heavy set, so the closest public distribution to VTuber covers.
  - The fine-tuned CLEWS checkpoint is a second CLEWS variant to run on our DB.

### C5. Covers80, Ellis 2007

- **Cite/URL:** http://labrosa.ee.columbia.edu/projects/coversongs/covers80
- **Contents:** 80 song pairs.
- **Availability:** audio downloadable (covers80.tgz, 164 MB, 32 kbps 16 kHz mono).
- **Mark:** COMPARABLE-NOW.
  - A tiny sanity benchmark that any VI claim is expected to report.
  - Hakala reports 0.641; ByteCover3 reports 0.927.

### C6. Kara1k, Bayle et al., IEEE ISM 2017

- **Cite/URL:** https://ieeexplore.ieee.org/document/8241597
- **Contents:** 1,000 Karafun karaoke covers paired with 1,000 originals. The abstract mentions instrumental and vocal tracks.
- **Availability:** features only, per the paper; the KaraMIR site was not checked `[unverified]`.
- **Metrics:** DTW cover detection 84–89%.
- **Mark:** COMPARABLE-WITH-WORK. Its originals-vs-karaoke-arrangement pairs mirror our Originals/MR DB, but we need audio (not released).

---

## D. Karaoke, singing and query-by-singing

### D1. DAMP family (Smule / Stanford CCRMA)

- **Cite/URL:**

  | Dataset | URL | Contents | Access |
  |---|---|---|---|
  | DAMP-VPB | https://zenodo.org/records/2616690 | 24,874 performances, 5,429 singers, 14 songs | restricted |
  | DAMP-MVP | https://zenodo.org/records/2747436 | 300 arrangements x 30 countries x 2 | restricted |
  | DAMP-VSEP | https://zenodo.org/records/3553059 | backing, vocal and mix stems over 11,494 compositions | restricted |
  | DAMP-VP1k | https://zenodo.org/records/2533419 | | restricted |
  | DAMP-S-AG | https://zenodo.org/records/3596940 | 17,582 "Amazing Grace" performances, 18.8 GB | open |

- **Task:** karaoke app recordings: amateur vocals over backing tracks. Acoustically closest to our "live vocals over MR".
- **Availability:** request-only, non-commercial, no redistribution. The CCRMA page says it no longer serves the vocal sets.
- **Mark:** COMPARABLE-WITH-WORK.
  - Request access to DAMP-VSEP, which has backing plus vocal plus mix.
  - Build queries as mix segments and refs as the original song, which we would need to source.
  - Good for a controlled "singer over MR" stress test.

### D2. MIREX Query-by-Singing/Humming (MIR-QBSH, IOACAS)

- **Cite/URL:** http://mirlab.org/dataset/public/MIR-QBSH.zip
- **Contents:**
  - MIR-QBSH: 4,431 queries against 48 MIDIs.
  - IOACAS: 759 queries against 298 MIDIs.
  - Plus 2,000–5,000 Essen MIDI distractors.
- **Task:** monophonic sung or hummed query to MIDI melody.
- **Assumptions:** closed-set; 8 s queries from the start of the song.
- **Metrics:** top-10 hit and MRR. Jang 2011: top-10 0.939–0.956, MRR 0.88–0.93.
- **Mark:** NOT-COMPARABLE (MIDI references, no accompaniment). It belongs in related work only.

### D3. CHAD, Amatov et al., ISMIR 2023, "A semi-supervised approach to cover song and humming detection"

- **Cite/URL:** arXiv 2312.01092; https://archives.ismir.net/ismir2023/paper/000077.pdf
- **Contents:** 5,494 originals, 31,630 covers and 5,164 hummings, as 8–20 s fragments.
- **Task:** short-fragment cover and hum retrieval.
- **Assumptions:** closed-set; short queries, like our 8–24 s.
- **Metrics:** singing queries (DAMP-VPB subset) top-10 0.904.
- **Availability:** release link and license not checked `[unverified]`.
- **Mark:** COMPARABLE-WITH-WORK.
  - Its fragment length and sung queries are the closest public match to our shingle setting.
  - Confirm the data release, then run our model on its fragment-to-original retrieval.

### D4. Yu, Tsai, Wang (Academia Sinica), query-by-singing for a karaoke jukebox

- **Cite/URL:** https://homepage.iis.sinica.edu.tw/papers/whm/2497-F.pdf
- **Task:** sung query to karaoke song, with a 1,071-song DB.
- **Assumptions:** closed-set, short queries, melody extraction from polyphonic karaoke audio.
- **Dataset:** not public `[unverified]`.
- **Mark:** NOT-COMPARABLE (no data). It is a historical precedent for karaoke-catalogue retrieval in Taiwan.

### D5. Unisoner, Tsuzuki, Nakano, Goto, SMC-ICMC 2014

- **Task:** align and mix many Niconico "utattemita" (sung cover) videos of the same song.
- **Dataset:** 4,941 vocal covers; not released `[unverified]`.
- **Mark:** NOT-COMPARABLE. Cite it as the Japanese UGC sung-cover precedent: the same song over the same karaoke backing.

---

## E. Singing-stream tools (VTuber / streamer, hobby)

### E1. vsong

- **Cite/URL:** https://github.com/END5876/Vsong
- **Task:** find singing segments in VTuber streams, then name them.
- **Assumptions:** offline over a VOD; naming relies on metadata and external services.
- **Method:**
  - Singing score from AST AudioSet scores (sing + music − speech) plus loudness, in 6 s windows every 3 s.
  - Segments need at least 60 s, with gaps of up to 8 s merged.
  - Naming cascade: Holodex song tags, then fan setlist comments, then Gemini lyric transcription with Google search, then Shazam. The README says covers are "almost not recognized" by Shazam.
- **Code:** public; license not seen `[unverified]`.
- **Metrics:** none reported.
- **Mark:** COMPARABLE-NOW for the singing-detection half: run its AST gate on our eval streams and score Not Singing vs singing on our 0.1 s grid.
  - The naming half is not reproducible offline, because it uses Gemini, Google and Shazam.

### E2. AutoSlicer-v2

- **Cite/URL:** https://github.com/anAtheist987/AutoSlicer-v2 (MIT)
- **Task:** cut Bilibili 歌回 (singing streams) into songs; singer-specific singing detection.
- **Assumptions:** offline; trained per streamer; no song ID.
- **Method:** a 2.1M-param log-mel CRNN (8 MB).
- **Metrics:**
  - Event F1 0.90 on 2 held-out VODs: 45 songs, 40 hit, 4 false cuts.
  - 3-fold CV F1 0.93 ± 0.03.
  - Runs at about 14,000x realtime.
- **Compute:** CPU-capable, tiny.
- **Mark:** COMPARABLE-NOW for segmentation.
  - Retrain or run it on our eval streams and compare its event F1 with our boundary score, and its singing/non-singing frame accuracy with our Not Singing label.
  - It is the closest open-source peer for the segmentation half.

### E3. HoloIndex

- **Cite/URL:** https://note.com/holoindex/n/n4c28b0fcc0fd
- **Task:** a setlist index scraped from fan timestamp comments.
- **Contents:** 2,843 singing streams and 36,276 setlist entries (April 2026); about 1,250 distinct songs.
- **Availability:** a public web index; no bulk dump or license `[unverified]`.
- **Mark:** COMPARABLE-WITH-WORK, as a ground-truth source rather than a system.
  - Fan timestamps can bootstrap song-level labels for many more eval streams.
  - Boundaries are coarse (start times only) and need refining.

### E4. Holodex song tags and the HoloSongs extension

- **Cite/URL:** https://holodex.net (community song tags with start and end); https://github.com/themintchoco/holosongs
- **Task:** community-annotated song start and end in Hololive and related streams, exposed through the Holodex API.
- **Availability:** API with a key; terms of service apply.
- **Mark:** COMPARABLE-WITH-WORK, as a ground-truth source: start/end tags give segment-level labels.
  - Precision is human-variable, a few seconds.
  - Best scalable source of extra eval data.

### E5. GetSongSetListTool

- **Cite/URL:** https://github.com/zero0r0/GetSongSetListTool (MIT)
- **Task:** use Gemini to produce setlists from singing-stream audio.
- **Assumptions:** offline; an LLM with world knowledge of songs; no DB.
- **Mark:** NOT-COMPARABLE as a reproducible system (paid API, non-deterministic).
  - It could serve as an "LLM baseline" if main approves API spend.

### E6. Tracklistify

- **Cite/URL:** https://github.com/betmoar/tracklistify
- **Task:** tracklists for DJ mixes and streams, by calling Shazam or ACRCloud on windows.
- **Assumptions:** exact-recording fingerprinting, so it fails on live singing.
- **Mark:** NOT-COMPARABLE as a method; COMPARABLE-NOW as a "fingerprint baseline" harness.
  - Expected near zero on live vocals, which replicates Wang 2014's AF result.

---

## F. Commercial services

### F1. ACRCloud Cover Song Identification and Broadcast Monitoring

- **Cite/URL:** https://docs.acrcloud.com/get-started/tutorials/broadcast-monitoring-for-music ; case study https://www.acrcloud.com/cover-song-identification-awa
- **Task:** cover and live-version ID inside broadcast monitoring of live streams, with a Timemap output.
- **Customer case:** AWA Lounge (Japan) runs it on archived audio live streams that include singing and karaoke, and reports to JASRAC and NexTone. This is the same use case as ours.
- **Assumptions:** their catalogue, or a custom bucket you upload; online stream monitoring.
- **Metrics:** not published.
- **Compute:** cloud, paid.
- **Mark:** COMPARABLE-WITH-WORK.
  - Needs a paid account and a custom bucket with our 1,050 arrangements, so main must approve the spend.
  - This is the one commercial system that claims our exact use case, so a head-to-head on our eval streams is high value.

### F2. Audible Magic Version ID

- **Cite/URL:** https://www.audiblemagic.com/newsroom/2024/02/07/identifying-cover-songs-live-performances-ai-clones-and-more ; patents US 11,294,954 B2 and US 11,816,151 B2 (the latter lyrics-based)
- **Task:** identify covers, live performances and AI clones for platforms.
- **Availability:** enterprise only.
- **Mark:** NOT-COMPARABLE (no access). Cite it for positioning.

### F3. Twitch, YouTube and Content ID audio recognition

- **Task:** platform-side recognition that mutes VODs. It is fingerprint-like, built for exact recordings and partial covers.
- **Mark:** NOT-COMPARABLE (no access).
  - Shows that platforms detect master recordings in MR-backed singing, which is the reason streamers use licensed MRs.

### F4. HM Munich and GEMA cover and live identification project

- **Task:** identify cover and live performances from separated vocal tracks, for royalty distribution `[unverified: publication details]`.
- **Mark:** NOT-COMPARABLE (no artefacts found).

---

## G. DJ mix, broadcast monitoring and robust fingerprinting

### G1. Sonnleitner, Arzt, Widmer, "Landmark-based audio fingerprinting for DJ mix monitoring", ISMIR 2016

- **Cite/URL:** https://archives.ismir.net/ismir2016/paper/000187.pdf
- **Task:** identify every track in continuous DJ mixes, with tempo and pitch changes. It uses a per-second evaluation, the same style as our grid.
- **Dataset:** a CC-licensed mixotic set of 10 mixes with 723 refs.
- **Code:** Qfp is not public `[unverified]`; Panako (AGPL) is related.
- **Metrics:** Qfp accuracy 0.876.
- **Mark:** COMPARABLE-WITH-WORK.
  - The audio is CC, but exact-recording matching is not our task.
  - Useful only as a per-second open-set protocol template.

### G2. UnmixDB, Schwarz and Fourer, ISMIR 2018

- **Cite/URL:** https://zenodo.org/records/1422385
- **Task:** DJ-mix reverse engineering, with synthetic mixes plus ground truth.
- **Mark:** NOT-COMPARABLE (exact recordings, synthetic).

### G3. Kim et al., "A computational analysis of real-world DJ mixes", ISMIR 2020

- **Cite/URL:** arXiv 2008.10267; data at https://zenodo.org/records/4245544
- **Task:** mix segmentation and alignment over 1,557 real mixes from 1001Tracklists `[unverified: count]`.
- **Mark:** NOT-COMPARABLE (exact recordings). The cue-point and boundary analysis method is relevant.

### G4. Raveform, TISMIR 2026

- **Cite/URL:** https://transactions.ismir.net/articles/10.5334/tismir.288
- **Task:** DJ-mix dataset and benchmark `[unverified: details]`.
- **Mark:** NOT-COMPARABLE (exact recordings).

### G5. BAF: broadcast audio fingerprinting dataset, Cortès et al., ISMIR 2022

- **Cite/URL:** https://zenodo.org/records/6868083
- **Contents:** 2,000 references and 3,425 TV queries, 88 of them with no match, so open-set.
- **Availability:** on request, non-commercial.
- **Metrics:** per-segment P/R for AFP baselines; a 2025 MTAP study adds source separation before AFP.
- **Mark:** COMPARABLE-WITH-WORK.
  - Request access. Exact-recording TV music with speech over it is relevant to our chatter condition, not to covers.

### G6. Cue-K-Drama, ETRI Journal 2024

- **Task:** music cue-sheet generation for Korean dramas: segment plus ID under dialogue. F1 rose from 0.887 to 0.905.
- **Availability:** not checked `[unverified]`.
- **Mark:** NOT-COMPARABLE (exact-recording, Korean broadcast). Cite it as the Korean cue-sheet precedent.

### G7. OpenBMAT (Meléndez-Catalán et al., TISMIR 2019) and TVSM (Hung et al. 2022)

- **Task:** music detection and relative loudness in broadcast audio (OpenBMAT), and speech/music detection in TV (TVSM).
- **Availability:** OpenBMAT on Zenodo (annotations plus audio, CC BY-NC) `[unverified: exact license]`; TVSM annotations and models public `[unverified]`.
- **Mark:** COMPARABLE-WITH-WORK for the Not Singing gate.
  - Train or evaluate a music/speech detector to compare with our gate.
  - Their "music" class differs from our "singing".

### G8. XTrack, SMC 2024 (Montreux Jazz archive)

- **Task:** segment and identify songs in archival concert recordings, using YAMNet segmentation plus matching `[unverified: details]`.
- **Mark:** NOT-COMPARABLE (private archive). Similar pipeline shape.

### G9. CueSheet, ACM MM 2026 demo (Yamaha)

- **Cite/URL:** https://github.com/yamaha-research/CueSheet `[unverified: repo exists]`
- **Task:** concert cue-sheet generation; mentions a CONCERT-10 manifest.
- **Mark:** COMPARABLE-WITH-WORK only if the repo and manifest exist. Not verified.

### G10. Pitch-shift-robust fingerprinting: PPF (IEEE MultiMedia 2021) and SIFT-based AFP (EURASIP JASMP 2015)

- **Task:** fingerprints invariant to pitch and tempo shift.
- **Mark:** NOT-COMPARABLE (exact-recording). Related work for our ±6 st equivariance.

### G11. Systems already in docs/model-design.md section 2 (not re-surveyed)

- NeuralFP, PeakNetFP, GraFPrint, Olaf and Panako (AGPL)
- BC-ResNet, EfficientAT
- AS-Norm

Of these, Olaf and Panako are COMPARABLE-NOW as fingerprint baselines on our streams. Expected near zero on live vocals, they confirm the AF failure mode.

---

## Comparison candidates

Ranked by value for positioning, weighed against cost. Each entry names the concrete run.

1. **CLEWS public checkpoint on our DB and eval streams (B1).** COMPARABLE-NOW, MIT.
   - Embed our 1,050 arrangements and the eval streams with `sony/clews` `inference.py`, using the Zenodo 15045900 `clews.zip` weights.
   - Use the same shingle geometry, or CLEWS's native 20 s segments, plus the same progressive 8/16/24 s matching and AS-Norm.
   - Score with docs/live-sing-range-eval.md: Overall, time labelled correctly, and boundary score.
   - Also log ms per shingle on 1 CPU thread and model size.
   - Answers: how much accuracy do we give up for being about 100x smaller and CPU-only?
2. **Our model on ASID in the Nowon protocol (A4 + A5).** COMPARABLE-WITH-WORK.
   - Re-download the 62 eval concerts and 1,298 refs from `setlist_id` links.
   - Run our model with 120 s / 30 s windows (and natively at 8–24 s).
   - Report DAP and DLP next to Re-MOVE 0.779/0.573, CLEWS 0.903/0.689 and NAVE 0.910/0.705, broken down by AQ-A/B/C.
   - Answers: does our model generalise beyond VTuber karaoke to the public SLI benchmark? It is also the only published line we can join directly.
3. **Size-matched and lineage baselines from the CLEWS bundle on our DB (B5, B7, B3 proxy).** COMPARABLE-NOW.
   - Run `cqtnet`, `coverhunterc`, `dvinetp` and `bytecover2x` from Zenodo 15045900 through the same harness as item 1.
   - CQTNet is the closest size match. CoverHunter has the same 128-d embedding.
   - Answers: is our gain from the architecture or from the domain-specific training?
4. **Discogs-VINet on our DB (B6).** COMPARABLE-NOW.
   - Same harness as item 1.
   - Answers: does training on broad pop diversity (Discogs-VI-YT) close the gap on J-pop and K-pop?
5. **Singing-segmentation peers on our eval streams (E2 AutoSlicer-v2, E1 vsong AST gate).** COMPARABLE-NOW.
   - Run both detectors over our eval streams.
   - Map their output to Not Singing vs singing on the 0.1 s grid.
   - Compute frame accuracy and our boundary score; also compute AutoSlicer's event F1 on our streams.
   - Answers: is our Not Singing and boundary quality better than dedicated detectors?
6. **Re-MOVE on our DB (B2).** COMPARABLE-NOW, AGPL, eval only.
   - Extract cremaPCP via acoss for our DB and stream windows, then embed with the `re-move` saved model and run the same matching.
   - Answers: places us against the original ASID baseline under our conditions.
7. **Covers80 sanity run (C5).** COMPARABLE-NOW.
   - Run our model's whole-track MAP on Covers80 (aggregating shingles) and compare with ByteCover3 0.927 and Hakala 0.641.
   - Answers: shows reviewers our generic VI ability with one number.
8. **ACRCloud Cover Song ID on our eval streams (F1).** COMPARABLE-WITH-WORK, paid; needs main's approval.
   - Upload our 1,050 arrangements to a custom bucket and stream the eval VODs through broadcast monitoring.
   - Convert the Timemap output to our labels and score.
   - Answers: the commercial system that claims our exact use case (AWA Lounge karaoke streams).
9. **Fingerprint floor (G11 Olaf/Panako, E6 Tracklistify-style Shazam).** COMPARABLE-NOW.
   - Run Olaf (or Panako) with our DB as the reference over our eval streams.
   - Answers: shows the AF failure on MR-plus-live-vocals, replicating Wang 2014's 0.06 vs 0.92, on our data.
10. **CHAD fragments (D3) and DAMP-VSEP (D1).** COMPARABLE-WITH-WORK.
    - Once data access is confirmed, run 8–20 s sung-fragment retrieval with our model.
    - Answers: a public short-query sung-cover number.
11. **More ground truth from HoloIndex / Holodex song tags (E3, E4).**
    - Pull timestamped setlists for several hundred streams whose songs are in our DB.
    - Auto-label at song level, then refine boundaries on a sample.
    - Answers: grows the eval set from a handful of streams to hundreds, at segment-level precision.
12. **DiVers fine-tuned CLEWS and DVINetX (C4).** COMPARABLE-NOW (weights on Zenodo 21819576).
    - Run through the item-1 harness.
    - Answers: whether UGC-heavy training (YouTube covers) beats SHS-trained CLEWS on VTuber singing.

---

## Not verified in this session

- **ASID:** whether the Google Drive or Zenodo links in `download_asid.py` are still alive. Nowon reported the audio unavailable and rebuilt 62 of 65 concerts.
- **CHAD:** the data release link and license.
- **Kara1k / KaraMIR:** whether the site and features are still downloadable.
- **CueSheet (yamaha-research):** whether the repo and the CONCERT-10 manifest exist.
- **Cue-K-Drama:** dataset availability.
- **Licenses:**
  - CoverHunter official repo: license, and whether the authors publish a checkpoint.
  - vsong: license.
  - Orfium ByteCover: license.
  - CoverDetectionHub: license.
- **Tsai TMM 2017:** whether code exists.
- **Hakala 2024:** whether the live dataset was released (none found).
- **Wang 2014:** whether the concert list was released (none found).
- **Paper figures:**
  - Re-MOVE: exact Da-TACOS MAP.
  - CoverHunter: SHS100K MAP.
  - CQTNet: parameter count.
  - CLEWS: parameter count.
- **MuCrossCover:** MIREX 2025 placement.
- **Other datasets and systems:**
  - Kim 2020 DJ-mix count.
  - Raveform details.
  - XTrack details.
  - OpenBMAT and TVSM exact licenses.
- **Access policies:**
  - HM Munich / GEMA: publication details.
  - HoloIndex: bulk access and terms.
- **D4 / D5:** whether the Yu/Tsai/Wang and Unisoner data were ever released.

Item count: 53 (A 7, B 14, C 6, D 5, E 6, F 4, G 11 including the G11 pointer). Fully verified (no [unverified] on task, data or code availability): about 35.
