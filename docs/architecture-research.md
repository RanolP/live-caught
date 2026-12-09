# LiveCaught 아키텍처 리서치 정리 (2026-12-08)

> **범위 업데이트 (2026-12-08)**: 이 문서는 전체 파이프라인(외부 VAD/AED 게이팅, SongStudio, 가사, 유저스크립트 통합)을 포함한 초기 리서치 초안이다. **`live-caught`의 핵심 목표는 VAD/AED가 아니라, 짧은 열화 오디오 클립에서 곡을 판별(`null | RealEntry`)하는 경량 CPU 모델**이다. VAD/AED는 외부 업스트림 파이프라인으로 취급한다. 핵심 모델 선행 연구, 아키텍처 설계 및 평가 벤치마크는 [`docs/model-design.md`](./model-design.md)를 기준으로 한다.

이 문서는 `docs/handoff.md`를 바탕으로 3개 트랙(코드베이스 통합, 오디오 MIR & CPU ML 파이프라인, 외부 데이터·가사·곡 ID 생태계)을 병렬 리서치해 정리한 설계 초안이다. 모든 수치 중 출처 링크가 없는 것은 계산 기반 추정치이며 실측이 필요하다.

---

## 1. 시스템 경계와 런타임 전략

### 저장소 역할 분리
- **`live-caught` (이 저장소)**: 연구, 데이터 마이닝·정제, 모델 학습·증류·INT8 양자화, 3계층 곡 ID 스키마, 브라우저/로컬 공용 추론 코어.
- **`chan-necessity` (유저스크립트 소비자, Apache-2.0)**: `live-caught`가 릴리스 자산으로 내보내는 모델 가중치·WASM 모듈·곡 ID 사전을 불러와 오디오 캡처, 노래방 자막 오버레이, 구간 북마크 UI를 연결.

### 런타임 환경 (1차: 브라우저 단일 스레드 SIMD WASM)
- `chan-necessity`의 기존 자막 파이프라인(`apps/monkey-script/src/shared/audio.ts`, `apps/monkey-script/src/captions/index.ts`)이 이미 **16 kHz 모노 PCM**을 두 경로로 추출한다.
  1. `SourceBuffer.prototype.appendBuffer` 버퍼 탭: 재생 위치보다 최대 8초 앞선 fMP4 디코드(볼륨·음소거 무관).
  2. `cbAudio` AudioWorklet 폴백: Chrome `captureStream()` / Firefox `MediaElementSource`.
- 치지직 응답 헤더에 COOP/COEP가 없어 `crossOriginIsolated === false`일 가능성이 높다. 따라서 **SharedArrayBuffer / 멀티스레드 WASM은 쓰지 않고 단일 스레드 SIMD WASM**을 전제로 설계한다.
- 워커와 UI 사이에는 `captions/protocol.ts`와 같은 메시지 경계(`PCM → { singing, entry | null, offsetMs, semitone }`)를 둔다. 추후 모델이 브라우저 CPU 예산을 넘거나 자막 전용 로컬 데몬과 통합할 때 구현만 WebSocket으로 교체할 수 있다.
- 라이선스 제약: `chan-necessity`는 Apache-2.0이므로 **AGPL 코드(Olaf, Panako 구현체)는 유저스크립트에 포함 금지**. Panako 등은 논문 알고리즘의 클린룸 구현만 허용.

---

## 2. 오디오 MIR & CPU ML 파이프라인 (1·2·3·7단계)

### 핵심 설계 축
1. **위치와 키의 분리**: "키 조절은 보통 박자를 유지한다"는 전제하에 3단계 정렬은 DTW가 아니라 **기울기 1 오프셋 추적**으로 단순화된다. 위치는 키 불변 리듬/온셋 특징으로 잡고, 키는 위치가 잡힌 뒤 크로마 13회전(−6~+6)으로 판별한다.
2. **3단계가 1·2단계를 최종 검증**: MR 위치가 잡히면 전주 시작 시각은 `wallTime − play_offset`으로 역산된다. 무작위 오탐 후보는 시간이 지나도 오프셋이 벽시계와 함께 늘어나지 않으므로, **오프셋-벽시계 동반 증가 여부**를 `null` 거부의 가장 강력한 기준으로 쓴다.

### 1단계: 노래 구간 판정
- **1순위 모델**: **FireRedVAD AED** (0.59M 파라미터 DFSMN, ONNX 2.4 MB, Apache-2.0). `speech`, `singing`, `music`을 독립 확률로 출력([GitHub](https://github.com/FireRedTeam/FireRedVAD), [arXiv](https://arxiv.org/abs/2603.10420)).
- **슬라이딩 윈도우 전략**: 비스트리밍이지만 DFSMN 수용 영역(`lorder`/`rorder`)은 유한하다. 시작값으로 **4초 창 / 1~2초 홉**(가운데 1~2초 확률만 사용, 지연 ~2.5초)을 두고, ONNX 그래프에서 수용 영역을 읽어 조각 결과 vs 전체 파일 결과 일치 여부를 먼저 검증한다.
- **상태 기계 & 30초 링버퍼**:
  ```text
  IDLE ─(singing 2/3s) 또는 (MR lock)─▶ CANDIDATE
  CANDIDATE ─(MR lock && singing ≥2s) 또는 (singing 누적 ≥6s)─▶ SONG
  SONG ─(singing off, MR lock 유지)─▶ SONG/간주 (유지)
  SONG ─(MR lock 잃음 && singing off ≥8s)─▶ ENDING ─(20s 내 같은 곡 lock)─▶ SONG(새 시도)
  ENDING ─(시간 초과)─▶ IDLE, 구간 확정
  SONG ─(offset 뒤로 >5s 점프)─▶ 시도 분리 (같은 곡 그룹)
  ```
- **예외 처리**:
  - 토크 + BGM(반주만): `singing` 낮음 → 노래 구간 제외.
  - 토크 중 보컬 포함 원곡 재생: 원곡 지문과 정확히 일치하면 음원 재생으로 제외.
  - 아카펠라: MR 기준 불가 → 2단계 임베딩만 사용, 노래방 효과 Off.
  - MR 전주·후주: 3단계 위치 확정 시 `wallTime − offset`으로 시작 시각 역산.
- **실패 시 대안**: 치지직 음질에서 FireRedVAD AED `singing` 재현율이 부족하면 `EfficientAT`(MIT, [GitHub](https://github.com/fschmid56/EfficientAT)) 소형 백본에 6클래스(`talk`, `talk+BGM`, `sing+MR`, `sing_acapella`, `MR_only`, `playback`) 헤드를 붙여 7단계 데이터로 직접 학습.

### 2단계: 곡 인식 (`null | RealEntry`)
- **계단식(Cascade) 구조**:
  1. **후보 축소**: 스트리머 SongStudio 노래책(100~1,000곡) ∪ 최근 가창 곡 ∪ (선택) SongStudio 실시간 제목. 실시간 제목이 있으면 검색이 아니라 검증 문제로 단순화된다.
  2. **거친 검색 (Top-5)**: 8~12초 창에서 증강 학습된 **1~3M 파라미터 INT8 학생 임베딩**(오프라인 교사: MIT 라이선스 **CLEWS** 196.8M 증류, [GitHub](https://github.com/sony/clews))으로 코사인 유사도 top-5 추출(1k곡 × 60세그먼트 × 128차원 내적 < 1 ms 추정). 학습 전 기준선으로는 2DFTM 크로마([ISMIR 2012](https://ismir2012.ismir.net/event/papers/241_ISMIR_2012.pdf)) 사용.
     - 키별 13벌 색인은 RAM 초과(~0.4 GB/1k곡)로 채택하지 않는다.
  3. **정밀 검증**: top-5 각각에 3단계 전역 포착(온셋 오프셋 + 크로마 13회전 키) 실행. 스트리머가 쓰는 정확한 MR을 확보한 경우 클린룸 CQT 상대 피크 해시(`(Δf12, Δf13, Δt12, Δt13)` → `(t_ref − t_live, f_ref − f_live)` 2D 히스토그램 투표, Panako 2014 논문 기반·절대 대역 제거로 ±6반음 대응)로 보강.
  4. **`null` 거부 조건 (3가지 모두 충족 시 `RealEntry` 반환)**:
     - 비대상 분포 대비 z-norm 점수 ≥ 임계값
     - Top-1과 Top-2 점수 마진 ≥ 기준치
     - 연속 3창이 같은 곡을 가리키고, 오프셋이 벽시계와 ±0.3초 이내로 동반 증가

### 3단계: 실시간 MR 위치(`play_offset_ms`) & 키 추정
- **공용 특징**: 16 kHz, STFT 1024, 홉 320(50 fps) → 로그 주파수(3빈/반음, C2~C7) → (i) 보컬 대역(300 Hz~3 kHz) 가중치를 낮춘 대역별 반파정류 온셋 변화량(키 불변) + (ii) 12빈 크로마(키 회전용).
- **전역 포착**: 8초 쿼리 온셋 특징을 기준 곡 전체와 FFT 상호상관 → 오프셋 후보 top-3 → 각 위치에서 크로마 13회전(−6~+6)으로 키 판별(곡당 수 ms 추정).
- **국소 추적**: 0.5초마다 예측 오프셋 ±1초 범위 국소 상관 + 등속 칼만 필터(기울기 기본 1.0, 30초 회귀로 0.9~1.1 속도 변화 허용).
- **재포착 & 다시 부르기**: 신뢰도 3초 이상 하락 시 전역 포착 재실행. 새 오프셋이 기존 대비 >2초 차이 시 점프 이벤트(뒤로 >5초면 retake 분리).
- **예상 성능**: 초기 포착 4~8초, 추적 오차 ±20~40 ms(목표 ≤80 ms). 표시 시점은 `AudioContext.outputLatency` 보정.

### 7단계: 데이터 정제 & 학습 순환
1. **수집**: 16 kHz 모노 오디오(대량 다운로드는 시작 전 사용자 승인 필수).
2. **약한 라벨**: SongStudio 타임라인 + 유튜브 댓글(`mm:ss 제목` 다수결 합의).
3. **경계 보정**: 약한 시각 ±90초에 AED + 기준 오디오와 오프라인 부분열 DTW → `ref_t=0`과 끝점으로 정확한 경계 산출, 경로 역점프로 retake 분리, 키 기록.
4. **보컬/MR 분리**: 정렬된 MR 스펙트로그램 기반 마스크 분리로 증강용 보컬 근사 신호 확보(Demucs 가중치는 연구용 제한이므로 내부 정제 전용·배포 금지).
5. **증강 레시피**: CQT ±6반음 / ±50 cent + rubberband 파형 피치 이동, 보컬 SNR −5~+10 dB 혼합, 리버브·딜레이·컴프레서·덕킹·EQ·AAC/Opus 48~128 kbps 2회 재인코딩, 키보드/게임 SFX/후원 TTS 잡음, ±250 ms 위치 오차.
6. **학습 & 평가**: (원곡 구간, 정렬된 라이브 구간) 쌍에 ArcFace + triplet/SupCon + CLEWS 코사인 증류 → 1~3M CNN, 방송 오디오 보정 정적 INT8 양자화. 평가 분할은 **스트리머 단위**, 열린 집합/키 변경/다시 부르기 부분집합 분리 측정.

### 추정 리소스 예산 (최신 CPU 코어 1개, 단일 스레드 SIMD WASM 기준)
| 구성요소 | 지속 CPU | RAM |
|---|---|---|
| FireRedVAD AED (4초 창, 2초 홉) | 2~5% | ~10 MB |
| 공용 STFT & 특징 | 1~2% | 수 MB |
| 학생 임베딩 (2초마다) | 1~3% (포착 순간 100~200 ms) | 5~15 MB |
| 추적 & 키 추정 | < 1% | 곡당 수십 KB |
| 기준 DB (노래책 300곡) | – | ~24 MB (~80 KB/곡, IndexedDB 캐시) |

---

## 3. 외부 데이터 생태계 & 스키마

### SongStudio (`songstudio.live`)
- `robots.txt`가 `/api/`, `/overlay/`, `/my/`를 차단한다. 공개 HTML은 `/@슬러그`(노래책), `/@슬러그/profile`, `/@슬러그/schedule`, `/explore/songbooks`.
- 아티스트 프로필에서 치지직 채널 ID, 공연 날짜, 노래책(예: `지금은 괜찮아(今はいいんだよ。)`처럼 원제 괄호 병기)을 관측할 수 있다.
- 프로필 공연 목록에는 곡별 시각과 다시보기 링크가 보이지 않으므로 **셋리스트 상세 페이지 관측**이 필요하다(`/api/` 직접 호출 금지).

### 시각이 붙은 가사 & 노래방 효과
- **1차 출처**: **LRCLIB** (줄 단위 LRC 기본, 일부 단어 단위, 길이 ±2초 매칭, 분당 ~45회 제한).
- **단어 단위 노래방 효과**: 비공식 출처(NetEase YRC, QQ QRC, Apple TTML)는 라이선스·법적 리스크가 있어 기본 제외하고, 줄 단위 LRC + **강제 정렬(forced alignment)**로 단어 시각을 생성하는 방향을 권장(한국어/일본어 별도 검증 필요).
- 노래방 MR과 원곡의 인트로 길이 차이에 따른 LRC 오프셋 보정 필요.

### 3계층 Canonical Song ID & 제목 정규화
- **계층**: `Work`(작품) → `Arrangement`(원곡 / 공식 MR / TJ·KY MR / 키 변형) → `Performance`(방송 가창 구간).
- **외부 별칭 테이블**: `(work_id, source, external_id, kind)` — MusicBrainz Work MBID(CC0), VocaDB(일본어/로마자/영어 별칭), SongStudio 곡 ID, TJ/KY 노래방 번호.
- **제목 정규화 파이프라인**: `NFKC → 버전 태그 제거(MR, Live, Prod. 등) → 괄호 원제 분리 → rapidfuzz 토큰 비율 → 다국어 S-BERT`. 기계 로마자화는 검색 키로만 사용하고 저장값에 쓰지 않는다.
- **기준 특징 배포**: 지문/임베딩 중앙 배포의 한·일 저작권 리스크가 미확정이므로 초기에는 **모델 + 곡 ID + 별칭만 배포**하고 기준 특징은 사용자 PC에서 생성하는 방식을 권장.

---

## 4. `chan-necessity` 통합 포인트 (참고)

- **북마크 (`apps/monkey-script/src/bookmarks/index.ts`)**: `Bookmark`에 `endWallTime?`, `songId?`, `takeGroupId?`, `source: "manual" | "auto"`, `editedAt?` 추가(하위 호환). 타임라인·다시보기 마커를 점 → `left + width` 막대로 확장.
- **오버레이 & 배타 제어**: 스플릿 뷰는 `.pzp-pc` 컨테이너를 공유하므로 GPU 충돌이 아닌 UI 겹침 방지를 위해 `cbStt`와 배타 제어 필요. 단독 영상 "영상 아래 빈 공간"은 새 마운트 호스트 필요.

---

## 5. 사용자 미확정 결정 사항

- **D1 기준 오디오 출처**: 스트리머 실제 MR 확보 vs 원곡 기본(권장: 원곡 기본 + MR 있으면 지문 보강)
- **D2 SongStudio 실시간 제목**: 2단계 사전 정보로 쓸지 여부(권장: 사용)
- **D3 실행 위치**: 브라우저 단일 스레드 WASM vs 로컬 데몬(CPU 실측 후 확정)
- **D4 다시 부르기 묶음**: 간격 `N`분 및 대표 시도 선택 기준
- **D5 갤러리 범위**: 노래책 한정 vs 전체 카탈로그
- **D6 정제용 가중치**: Demucs 등 연구용 가중치의 내부 정제 전용 허용 여부
- **가사 출처 정책**: LRCLIB + 강제 정렬 한정 vs 비공식 단어 단위 출처 허용
- **자막·가사 배타 범위**: 스플릿 뷰 칸 단위 vs 전체 단위

---

## 6. 추천하는 첫 검증 실험 (측정 우선)

1. **FireRedVAD AED 실측**: 치지직 노래 방송 다시보기 10분 샘플(토크·노래·다시 부르기 혼합)로 ① DFSMN ONNX 수용 영역(`lorder`/`rorder`) 확인 및 조각 vs 전체 결과 일치 검증, ② 단일 스레드 WASM/CPU 추론 속도 측정, ③ 구간 F1 확인.
2. **온셋 상호상관 + 크로마 키 추정 PoC**: 키를 바꾼 곡 5개로 3단계(온셋 FFT 상호상관 위치 포착 + 13회전 키 추정) 적중률과 오차 측정(원곡 기준 vs 실제 MR 기준 비교).
3. **SongStudio 셋리스트 상세 관측**: 공개 아티스트 셋리스트 상세 페이지 1개를 열어 곡별 시각·다시보기 연결 단서 유무 확인.
