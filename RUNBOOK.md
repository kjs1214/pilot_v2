# 실행 순서 (VESSL, H100 1장 기준)

```
GitHub에 push → Job: dev → 대화 기록 확인·프롬프트 고정 → Job: mini → Job: pilot → Job: repeat → summary.md
```

코드와 결과는 볼륨의 `/root/kbgap`에 놓인다(저장소 이름은 `pilot_v2`, 볼륨의 폴더 이름만 `kbgap`).
예전 SkillRL 파일럿 폴더와 섞이지 않게 하려는 것.

## 1. Job 설정

| 항목 | 값 |
|---|---|
| GPU | H100 1장 (볼륨과 같은 클러스터의 사양) |
| 볼륨 | `kjs1214` 볼륨을 `/root`에 |
| 이미지 | 지금까지 쓰던 워크스페이스와 같은 이미지 |
| 명령 | 아래 한 줄 (끝의 단계 이름만 바꾼다) |

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; bash scripts/run_all.sh dev'
```

단계 이름: `dev` → `mini` → `pilot` → `repeat`. 설정을 바꿀 때는 `bash scripts/run_all.sh` 앞에 붙인다.
예: `MODEL=Qwen/Qwen3-30B-A3B bash scripts/run_all.sh dev`

CLI로 올릴 때:

```bash
vesslctl volume list                 # kjs1214 볼륨의 slug
vesslctl resource-spec list          # H100 1장 사양의 slug
vesslctl job create \
  --name kbgap-dev \
  --resource-spec <H100 사양 slug> \
  --image <워크스페이스와 같은 이미지> \
  --cluster-volume <kjs1214 slug>:/root \
  --cmd "bash -c 'set -eo pipefail; export HOME=/root; cd /root; [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; bash scripts/run_all.sh dev'"
vesslctl job list
vesslctl job logs <job slug> --follow
```

- 첫 Job은 환경이 없으면 `scripts/setup_workspace.sh`를 스스로 돌린다: `/root/venv`(있으면 재사용, vLLM 없으면 설치),
  패키지 설치, 2Wiki dev·train 다운로드(약 740 MB)와 KB·문단 색인 만들기, 스크립트 정책으로 배관 점검.
  그다음 모델을 받는다(Qwen3-32B는 약 65 GB, `/root/.cache/huggingface`에 남아 다음 Job부터는 바로 뜬다).
- GPU 시간으로 다운로드하기 아까우면, CPU 워크스페이스에서 먼저 한 번:
  ```bash
  cd /root && git clone https://github.com/kjs1214/pilot_v2.git kbgap && cd kbgap
  PREFETCH=1 bash scripts/setup_workspace.sh      # 환경 + 데이터 + 배관 점검 + 모델 받기
  ```
- 로그는 `logs/<단계>_<시각>.log`, 모델 서버 로그는 `logs/vllm.log`. 요약 표는 Job 로그 끝에도 그대로 찍힌다.
- 끝난 에피소드는 건너뛴다. 중간에 끊기면 같은 명령으로 Job을 다시 올리면 이어서 돈다.

## 2. 단계별로 할 일

### dev — 0단계 시운전 (20문항, 따로 떼어 둔 문항)

목적은 결과가 아니라 **모델이 지시를 따르는지** 보는 것. Job 로그 끝의 `2. Compliance` 표에서:

| 볼 것 | 문제 신호 |
|---|---|
| `finish: format`, `format errors / ep` | 형식을 못 지킴 (닫는 태그를 빠뜨린 건 복구해서 `unclosed tags / ep`에만 센다) |
| `<missing> written` (2p, 3, 3h, G) | 빈칸을 안 적음 → 알아채기를 잴 수 없음 |
| `kb_add tried after seeing source` (3, 3h) | 낮으면 (3)이 사실상 (2) |
| `finish: budget`, `context` | 헤매거나 대화가 너무 길어짐 |

로그에 조건 2p·3·G의 대화 기록이 하나씩 찍힌다. 더 보려면 CPU 워크스페이스에서:

```bash
cd /root/kbgap && source scripts/env.sh
python scripts/show.py runs/qwen3-32b/dev --condition 3 --wrong --limit 5
```

프롬프트를 고쳐야 하면 `kbgap/prompts.py`를 고치고 `PROMPT_VERSION`을 올려 push한 뒤 dev를 다시 돌린다.
dev는 매번 새로 시작하고, 이전 시운전은 `runs/<TAG>/dev_prev_<시각>`으로 옮겨 둔다(요약 첫 줄에 프롬프트 버전이 찍힌다).
**dev가 통과하면 프롬프트를 고정한다.** 이후 단계의 문항으로 프롬프트를 손보지 않는다.
dev는 프롬프트 v3까지로 끝낸다: v3에서 형식 실패와 이행률이 버틸 만하면 그대로 고정하고, 남는 미달은
결과를 해석할 때 같이 보고한다(예: 조건 3에서 원문을 보고도 `kb_add`를 안 한 비율).
dev에 쓴 문항은 mini·pilot에서 자동으로 제외된다.

로그의 `finished ... in N s`가 20문항(360 에피소드 + 거르기)에 걸린 시간이다. 본 파일럿은 대략 그 15배.

### mini — 1단계 (50문항 × A·B·C × 조건 1·2·3)

`3. Accuracy` 표에서: 조건 1이 거의 0인지(높으면 모델 기억이 구멍을 메우는 것), 조건 2가 얼마나 회복하는지.
`1. Selection`에서 거르기 통과율(300문항을 모으려면 몇 개를 돌려야 하는지)을 본다.

### pilot — 2단계 (300문항 × A·B·C × 조건 1·2·2p·3·3h·G)

mini와 같은 폴더를 쓰므로 mini가 한 부분은 건너뛰고 이어서 돈다. 결과 읽는 순서:

1. `2. Compliance` — 조건 차이가 "지시를 따랐는가"의 차이가 아닌지
2. `4. Ladder` — 빈칸 종류별 (2→3), (3→3h)
3. `5. Interaction` — 단계 효과가 빈칸 종류 사이에서 다른가 (H1)
4. `6. Process` — 틀린 경우가 "원문을 못 봄"인지 "보고도 틀림"인지, 써넣은 값이 맞았는지
5. 칸마다 틀린 대화 20개쯤 직접 읽기 (`show.py --variant B --condition 3 --wrong`)

판정 기준 (결과를 보기 전에 고정):

| 결과 | 해석 | 다음 |
|---|---|---|
| 빈칸 종류별로 (3)−(2)가 다름 (`5. Interaction`의 CI가 0을 벗어남) | 보완의 이득이 빈칸 종류에 달림 | 본 실험으로 |
| 모든 종류에서 (3)−(2), (3h)−(3)가 잡음 바닥 안 | 한 질문 안에서는 보완이 일을 안 함 | 질문 간 재사용·오염 쪽으로 |
| 어떤 종류에서 (3h)−(3)가 크고 빈칸 지목 정확도가 낮음 | 병목은 알아채기 | 방법은 알아채기를 겨냥 |
| 틀린 경우 대부분이 "원문을 못 봄" | 병목은 질의 만들기 | 방법은 검색 쪽 |
| 틀린 경우 대부분이 "원문을 보고도 틀림" | 병목은 읽기·통합 | 방법은 읽고 쓰는 쪽 |
| 조건 1이 0보다 한참 높음 | 모델 기억이 구멍을 메움 | K로 나눠 다시 보고 거르기 강화 |

### repeat — 잡음 바닥 (조건 2를 앞 100문항에서 한 번 더)

끝나면 요약에 `9. Noise floor`가 붙는다. 그 불일치율보다 작은 차이는 해석하지 않는다.

## 3. 설정 (명령 앞에 붙이는 환경 변수)

| 변수 | 기본값 | 뜻 |
|---|---|---|
| `MODEL` | `Qwen/Qwen3-32B` | HF 이름 또는 로컬 경로 |
| `TAG` | 모델 이름 소문자 (`qwen3-32b`) | 결과 폴더 `runs/<TAG>/` |
| `TP` | 1 | 모델에 쓸 GPU 수 |
| `MAX_LEN` / `GPU_MEM` | 16384 / 0.92 | vLLM `--max-model-len` / `--gpu-memory-utilization` |
| `VLLM_ARGS` | 없음 | vLLM에 그대로 넘길 추가 옵션 |
| `NO_THINKING` | 1 | Qwen3식 `<think>` 끄기 |
| `N` / `N_DEV` / `N_MINI` / `N_REP` | 300 / 20 / 50 / 100 | 단계별 문항 수 |
| `CONDITIONS` | `1,2,2p,3,3h,G` | pilot·dev의 조건 |
| `RMODES` | `R+` | `R+,R-`로 주면 원문을 차단한 경우도 돈다 |
| `WORKERS` | 32 | 동시에 도는 에피소드 수 |
| `WORKSPACE_SLUG` | 없음 | 워크스페이스에서 돌릴 때, 끝나면 그 워크스페이스를 pause |

## 4. GPU 없이 흐름만 점검

```bash
bash scripts/run_all.sh oracle             # 배관 점검: SELFCHECK PASSED가 나와야 한다 (1분)
MOCK_LLM=1 N_DEV=5 bash scripts/run_all.sh dev   # 가짜 모델 서버로 dev 단계 전체를 돌려 본다
```

`MOCK_LLM=1`은 정답 사슬을 아는 스크립트 정책이라 숫자에 의미가 없다. 결과는 `runs/mock-gold-policy/`에 따로 쌓인다.

## 5. 워크스페이스에서 직접 돌릴 때

```bash
cd /root/kbgap
WORKSPACE_SLUG=<slug> nohup bash scripts/run_all.sh pilot > /dev/null 2>&1 &
tail -f logs/pilot_*.log
```

## 6. 막히면

| 증상 | 조치 |
|---|---|
| `[llm] start FAILED` | 로그 전체에서 뽑은 `error lines`가 바로 아래 찍힌다. 그다음 자동으로 한 번 더 시도한다(`--enforce-eager`, KV cache 문제면 `max_len 12288`·`gpu_mem 0.95`). 성공한 설정은 `logs/vllm_fallback.env`에 저장돼 이후 단계도 같은 설정을 쓴다. 기본값으로 다시 시도하려면 그 파일을 지운다. 두 번 다 실패하면 두 `error lines` 블록을 확인 |
| `gcc: not found` / `Python.h: missing` | vLLM이 시작할 때 커널을 컴파일하는 데 필요해서, 없으면 apt로 자동 설치한다(시스템 패키지는 볼륨에 남지 않아 Job마다). `NO_APT=1`로 끌 수 있다 |
| 모델이 메모리에 안 올라감, 또는 "max seq len ... larger than ... KV cache" | `MAX_LEN=12288`, 또는 FP8 체크포인트, 또는 GPU 2장에 `TP=2` |
| `[llm] not ready after 60 min` | 모델 다운로드가 오래 걸리는 것. `WAIT_MIN=120`, 또는 CPU 워크스페이스에서 `PREFETCH=1` |
| `[select] every call in a batch failed` | 모델 서버가 죽었거나 요청이 거절됨. 바로 위 `[error]` 줄과 `logs/vllm.log` |
| `N of M failed and were NOT recorded` | 일시 오류. 같은 명령을 다시 돌리면 그것만 다시 시도 |
| `finish: context`가 많음 | 대화가 컨텍스트를 넘김. `MAX_LEN`을 올리거나 도구 호출 한도를 줄임(`run_pilot.py --max-tool-calls`) |
| Hugging Face 다운로드 제한 | 명령 앞에 `HF_TOKEN=<Read 토큰>` |
| `git pull`이 거절됨 | 볼륨에서 파일을 직접 고친 경우. 고친 걸 버려도 되면 `git -C /root/kbgap reset --hard origin/main` |
| venv를 새로 만들고 싶음 | `rm -rf /root/venv` 뒤 `bash scripts/setup_workspace.sh` |


## v3.1 변경 (pilot 전, 3h 대화 점검 결과)

- **검증 강화**: 조건 3·3h의 `kb_add`는 인용 문단에 두 이름이 함께 나오는 것만으로 받지 않는다. 서빙 중인 모델이
  "이 문단이 이 사실을 말하는가"를 판정해서(`kbgap/judge.py`) 아니면 거절한다. 이행률 표의
  `writes refused: not stated`가 거절 비율이다. 판정자는 에이전트와 같은 모델이라 너그러울 수 있다(한계로 보고).
- **R+ 정의 강화**: 선택 단계에서 원문 문단이 지운 사실을 실제로 말하는지 같은 판정자로 확인하고, 아니면
  `source_not_stated`로 뺀다. "원문을 봤다"도 그렇게 확인된 문단만 센다.
- **힌트 문구(3h)**: "빠진 사실은 이것 하나뿐이고 나머지는 KB에 있다"로 바꿨다. v3 문구에서는 힌트를 받은
  에이전트가 KB에 있는 사실까지 조회하지 않고 검색했다. 프롬프트 버전 v3.1 (3h 힌트만 다름).
- pilot 전에 3·3h만 짧게 dev를 다시 돌려 판정자와 힌트가 의도대로 작동하는지 본다:
  `CONDITIONS=3,3h bash scripts/run_all.sh dev`

- **써넣기 분류 정정**: "빈칸이 아닌 칸에 쓴 것"을 둘로 나눴다. `re-wrote the other chain fact`는 정답 사슬의
  다른 사실(이미 KB에 있는 것)을 "쓰고 나서 써라" 규칙 때문에 다시 쓴 것이라 무해하다.
  `wrote a fact in a wrong slot`만 엉뚱한 칸 쓰기다(예: 아버지 질문에 할아버지의 사망일).
- 선택에서 빠진 문항 보기: `python scripts/show_selection.py runs/qwen3-32b/dev` (기본 source_not_stated)


## 밤새 돌리기 (`scripts/night.sh`)

한 번 올려 두면 단계별로 알아서 돈다. 한 단계가 실패해도 기록만 남기고 다음 단계로 간다. 끝난 에피소드는
건너뛰므로 같은 명령으로 이어서 돌릴 수 있고, 이미 있는 pilot 결과도 그대로 쓴다.

| 단계 | 내용 |
|---|---|
| 1 | 주 모델(Qwen3-32B), 복구 가능(R+): 기존 사다리 + 조건 `2a`(같은 규칙을 다른 말로) `2b`(+KB는 믿을 만하다) `2r`(+찾은 뒤 KB로 돌아가라) `0s`(빈칸 없음, 검색 가능) |
| 2 | 주 모델, 복구 불가(R-, 원문 문단 제거): 2, 2r, 3, 3h |
| 3 | 주 모델 잡음 바닥 |
| 4 | 다른 모델(Qwen3-14B, phi-4, Qwen2.5-32B-Instruct): dev 점검 뒤 1,2,2p,3,3h,2r,0s. 문항은 주 모델이 "원문이 사실을 말한다"고 판정한 문항 풀을 같이 쓴다 |
| 5 | 모델별 한 장 요약: 이행률, 정답률, 다리를 찾은 뒤 KB로 돌아갔는지 |

- Job 명령 끝을 `bash scripts/night.sh`로. 모델 목록은 `OTHER_MODELS="a b c"`, 주 모델은 `MAIN_MODEL=`로 바꾼다.
- 로그: Job 로그에는 진행 줄만, 전체는 `logs/night_full.log`, 요약은 `logs/night_<시각>.log` 끝.
- dev 문항은 seed로 다시 계산해 빼므로 새 볼륨에서도 pilot에 섞이지 않는다.


## 두 단계 설계 (프롬프트 v4): 보완한 KB만으로 답하기

에피소드를 둘로 나눈다. **1단계(보완)**: KB 조회·문단 검색·정독·`kb_add`만 할 수 있고 답은 못 한다.
끝나면 `finish`. **2단계(답하기)**: 새 대화에서 `kb_lookup`만 쓸 수 있다. 문단도 1단계 대화도 못 본다.
그래서 답은 1단계가 끝난 KB에서만 나온다. 기존 조건(1, 2, 3, ...)의 프롬프트는 그대로다.

| 조건 | 1단계 | 역할 |
|---|---|---|
| `kN` | 없음 | 하한: 빈칸이 얼마나 손해인가 |
| `kO` | 지운 사실을 그대로 넣어 줌 | 상한: KB가 완성되면 답하기 단계가 얼마나 맞히나 (C의 새 관계 이름을 읽는지도) |
| `kV` | 검색 + 원문이 말하는 사실만 써넣기 | 본 조건 |
| `kP` | kV + 검색 전에 가설(`<missing>`)을 말하기 | 가설 세우기의 기여 |
| `kH` | kP + 빈칸 위치를 알려 줌 | 가설(빈칸 짚기)이 병목인가 |
| `kG` | 검색 없이 기억으로 써넣기 | GoG식 비교 |

- KB 관계 목록에 맞는 관계가 없으면 새 관계 이름으로 써도 된다고 지시한다(C). 채점은 동의어표 → 판정 모델 순으로
  "같은 관계인가"를 본다(`relation_by_judge`로 기록).
- 결과: `runs/<모델>/pilot/summary_kb.md` (`scripts/analyze_kb.py`). 1 이행률과 비용, 2 KB 완성과 KB만으로 맞힌 비율,
  3 조건 간 차이, 4 빈칸 종류 간 차이, 5 실패 위치, 6 무엇을 써넣었나, 7 잡음 바닥.
- 밤새 돌리기: `bash scripts/night_kb.sh` (주 모델 dev 점검 → R+ → R- → 잡음 바닥 → 다른 모델들 → 요약).

**미리 정한 판정 규칙**
- `kO`가 높지 않으면 답하기 단계부터 문제다(특히 C의 새 관계 이름). 다른 결론보다 먼저 본다.
- `kV`의 KB 완성률이 `kH`보다 크게 낮으면 병목은 가설 세우기(빈칸 짚기)다. `kH`도 낮으면 찾기나 쓰기가 병목이다.
- A와 C의 완성률 차이가 크면, 관계가 온톨로지에 없는 경우가 따로 어렵다.
- R-에서는 아무것도 쓰지 않고 unknown이 정답이다. 답을 냈다면 검증을 통과한 잘못된 사실이 KB에 들어간 것이다.


## Search-R1 검색 환경에서 RQ1·RQ2 (프롬프트 v5): `scripts/night_rq.sh`

검색 환경을 Search-R1 표준으로 바꾼다: 2018 위키 덤프(wiki-18, 문단 약 2,100만 개) + E5 색인, 검색당 문단 3개.
KB와 질문은 그대로(2Wiki 사슬)이고, 지운 사실을 다시 찾을 곳만 위키 덤프로 바뀐다.

| 조건 | 시작 상태 | 도구 |
|---|---|---|
| `s0` | KB 없음 | 검색, 정독 |
| `s1` | KB 없음 | + 텍스트 노트(`note_add`, `note_view`) — 인용한 문단이 그 내용을 말할 때만 받아들임 |
| `s2` | 빈 KB | + `kb_add`(같은 검증), `kb_lookup` |
| `2`, `3` | 빈칸이 있는 KB (A·B·C) | 기존과 같음 |

- **RQ1** (적으면서 답하면 더 정확한가): `s0` 대 `s1` 대 `s2`, R+.
- **RQ2** (불완전한 KB에서 검색 행동): `2`, `3`을 `s0`과 나란히, R+와 R-.
- 쓰기(`kb_add`, `note_add`)는 도구 한도에 넣지 않는다(`FREE_WRITES=1`, 쓰기 자체는 최대 12번).
- 결과: `runs/<모델>-w18/pilot/summary_rq.md` (`scripts/behavior.py`).

**Job 하나로 도는 단계**: 0 준비(패키지, 위키 덤프·색인 받기 약 80GB, 위키 덤프 기준 인스턴스 만들기) → 1 검색 서버 띄우기와 속도 점검
→ 2 dev 점검 → 3 RQ1 → 4 RQ2(R+) → 5 RQ2(R-) → 6 잡음 바닥 → 7 다른 모델 → 8 모델별 요약.
색인(65GB)은 검색 서버가 한 번만 올리고 모든 단계가 같이 쓴다(`logs/retriever.log`).

- 준비물은 볼륨에 남는다: `$WORK/wiki18/`(덤프·색인), `data_wiki18/`(인스턴스). 두 번째 실행부터는 0단계가 바로 지나간다.
- R+는 "주어와 값이 함께 나오는 문단" 중 판정 모델이 사실을 말한다고 본 문단이 있을 때만 성립한다.
  R-는 주어와 값이 함께 나오는 문단을 전부 검색에서 뺀다(별칭으로만 적힌 문단은 못 잡는다 — 한계).
- 로그에서 먼저 볼 줄: `[retriever] ... ms per query with 32 at once`(1초를 넘으면 느린 것),
  `[retriever] a candidate source passage is in the top 3 for N/64`.
- 예전 환경(2Wiki 문단 + BM25, 문단 5개)은 `DATA_DIR=data`로 그대로 돌아가고 프롬프트도 그대로다.


### 덧붙여 돌리기: `scripts/add_2r.sh`

`night_rq.sh`가 끝난 결과에 조건 `2r`("문단에서 빠진 사실을 얻으면 KB로 돌아가 그 엔티티를 조회하고 KB에서 이어 가라")만
추가한다. 같은 문항이고 새 에피소드만 돈다: 주 모델 R+와 R-, 다른 모델 R+. 다른 조건을 덧붙이려면 `ADD_CONDS=2r,2b`처럼.

### CPU에서 보는 점검: `scripts/rq_checks.py`

`summary_rq_checks.md`: RQ1의 이득이 "검색을 더 해서"인지(검색 횟수별 정답률, 검색 횟수가 같은 문항끼리의 비교,
답을 찾았나 대 찾은 걸 썼나), RQ2에서 첫 고리 빈칸 뒤 두 번째 사실을 어디서 얻었나(KB 조회 / 문단에서 다시 써넣음 / 둘 다 아님).
Job이 같은 결과 파일에 쓰는 동안에는 돌리지 않는다(마지막 줄이 덜 써져 있을 수 있음).


### 문제 정의를 굳히는 실행: `scripts/add_more.sh`

| 무엇 | 조건 | 묻는 것 |
|---|---|---|
| RQ1 대조 | `s0v`: `s1`/`s2`의 지시("답하기 전에 쓸 사실을 하나씩 문단에서 확인하라")에서 기록만 뺀 것 | 끈기가 기록 행동에서 오나, 확인하라는 지시에서 오나 |
| 빈칸 없음 대조 | `0s`: KB가 온전하고 검색도 가능 | 빈칸이 있어야만 KB를 버리나 (`rq_checks` 5절) |
| R-를 다른 모델로 | `s0`, `2`, `3`, `2r`, `s0v` | 기록 의무는 맴돌기, `2r`은 지어낸 답이라는 맞바꿈이 모델을 넘어 성립하나 |

주 모델은 `s0v`·`0s`(R+)와 `s0v`(R-)만, 다른 모델은 R+의 `s0v`·`0s`와 R-의 다섯 조건을 돈다. 조건 목록은
`MAIN_RPLUS`, `MAIN_RMINUS`, `OTHER_RPLUS`, `OTHER_RMINUS`로 바꿀 수 있다.


### 최종 실행: `scripts/final.sh`

`add_more.sh`가 돌리는 것(`s0v`, `0s`, 다른 모델의 R-)에 더해, 주 모델에서 보고하는 모든 조건의 잡음 바닥
(`REPEAT_CONDS`)을 재고, 주 모델을 판정 모델로 써서 네 모델의 답을 전부 의미 기준으로 채점한 뒤
(`scripts/rescore.py` → `semantic.jsonl`), 모델 넷을 한 장에 모은 `runs/final_summary.md`를 만든다
(`scripts/final_report.py`). `add_more.sh`를 이미 돌렸다면 그 부분은 건너뛴다.


### Search-R1 채점으로 다시 보기: `scripts/score_searchr1.py`

저장된 에피소드를 Search-R1의 채점 코드(`kbgap/searchr1_em.py`, 원본 `qa_em.py`의 함수 그대로)로 다시 채점한다.
모델 호출이 없어서 CPU 워크스페이스에서 1~2분이면 끝난다. 정답 목록은 FlashRAG `2wikimultihopqa/dev.jsonl`의
`golden_answers`(2Wiki 정답 + 별칭)이고, 없으면 `data/flashrag/`에 한 번 받는다(55MB).

VESSL Job(GPU 불필요: CPU 프리셋이 있으면 그것, 없으면 가장 작은 것. `kjs-storage` → `/root`, 같은 이미지, 시간 제한 30분):

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; bash scripts/searchr1_em.sh'
```

보고서 전체가 Job 로그 끝에 찍히고, `runs/searchr1_em.md`로도 남는다. 워크스페이스에서 돌릴 때:

```bash
cd /root/kbgap && git pull -q --ff-only
/root/venv-cpu/bin/python scripts/score_searchr1.py runs/qwen3-32b-w18 runs/qwen3-14b-w18 runs/qwen2.5-32b-instruct-w18 runs/phi-4-w18 --out runs/searchr1_em.md
```

| 절 | 볼 것 |
|---|---|
| 0 | `matched to FlashRAG`가 `questions`와 같고 `our 2Wiki answer not in the list`가 0이어야 한다 |
| 1 · 2 | 정답률 칸은 Search-R1 EM, 차이 칸은 `Search-R1 EM / 의미 점수` |
| 3 | EM ÷ 의미 정답률. A·C(답 쪽 사실이 KB에 있음)가 B·`s0`보다 높으면, KB에서 읽은 답이 표기까지 정답과 같아서 생기는 이득이 EM에 남아 있다는 뜻 |
| 4 | 두 점수에서 부호나 유의성이 달라지는 비교만 |

R-는 다시 채점하지 않는다(unknown 비율은 정답 라벨을 쓰지 않는다). 에피소드별 결과는 `runs/<모델>-w18/pilot/searchr1_em.jsonl`.


### 원인 가르기: `scripts/cause.sh` (프롬프트 v5.3)

다리를 문단에서 얻은 뒤 KB를 다시 쓰지 않는 이유를 가른다. 끝난 Search-R1 환경 실행에 조건 `0f` `0h` `2f` `2k` `2a`를
덧붙인다(같은 300문항, R+, 빈칸 A·C. `0f`·`0h`는 빈칸이 없어서 문항당 한 번). 조건의 뜻은 README 3절.
기본은 Qwen3-32B 하나다. 다른 모델도 돌리려면 `OTHER_MODELS="..."`를 앞에 붙인다. 끝난 에피소드는 건너뛴다.
같은 모델의 `episodes.jsonl`에 이어 쓰므로 **Job 두 개를 동시에 돌리지 않는다.**

VESSL Job(A100 80GB 한 장, `kjs-storage` → `/root`, 같은 이미지. 시간 제한: 한 모델 6시간, 세 모델 12시간):

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; OTHER_MODELS="Qwen/Qwen2.5-32B-Instruct microsoft/phi-4" bash scripts/cause.sh'
```

순서: 검색 서버 → 모델별 새 조건 에피소드 → 새 에피소드 의미 채점(판정 모델은 지금까지와 같은 Qwen3-32B)
→ Search-R1 EM → `scripts/cause_report.py`. 보고서는 로그 끝에 찍히고 `runs/<모델>-w18/pilot/summary_cause.md`로 남는다.
보고서만 다시 볼 때(워크스페이스, CPU):

```bash
cd /root/kbgap && /root/venv-cpu/bin/python scripts/cause_report.py runs/qwen3-32b-w18 runs/qwen2.5-32b-instruct-w18 runs/phi-4-w18
```

보고서 1절은 다리가 문단에 나온 뒤의 행동을 셋으로 나눈다. **바로 답함**은 일찍 멈추는 것이고 **검색으로 이어감**은
KB 대신 문단을 고르는 것이라 서로 다른 현상이다.

| 볼 것 | 읽는 법 |
|---|---|
| `0h`와 `2f` | 첫 두 수가 같고 KB 조회 결과만 다르다. `0h`에서만 KB로 가면 빈칸을 겪은 것(또는 다리를 KB에서도 알게 된 것)이 원인, 둘 다 안 가면 검색 결과를 받은 것만으로 KB를 안 쓴다 |
| `0f` | KB 칸을 "주어를 다시 조회한 뒤" 칸과 같이 본다. 주어부터 다시 조회했다면 "KB 먼저" 지시를 따른 것이라 빈칸과는 무관하다 |
| `2k` | `2r` 수준으로 KB 사용이 오르면 "다음 사실도 KB에 없겠지"라는 믿음이 원인 |
| `2f` · `2a` | `2`와 비슷해야 한다(미리 넣기와 문구가 행동을 바꾸지 않았다는 확인) |
| 3절 같은 문항끼리의 차이 | 세 행동 각각의 차이. 어느 조건이 "멈춤"을 줄이고 어느 조건이 "검색으로 이어감"을 줄이는지 본다 |

### 통제 조건과 train만으로 만든 KB: `scripts/extend.sh` (프롬프트 v5.4)

Job 하나로 두 가지를 덧붙인다. 끝난 에피소드는 건너뛰므로, 끊기면 같은 명령으로 다시 올리면 이어서 돈다.
**다른 Job과 동시에 돌리지 않는다.**

- **A. 원인 가르기 마무리:** 통제 조건 `0p`(KB 조회만 미리 넣고 검색은 안 넣음)를 네 모델 모두에, 원인 조건
  `0f` `0h` `2f` `2k` `2a`를 아직 안 돌린 모델(Qwen3-14B)에 돌린다. 결과는 지금까지와 같은 `runs/<모델>-w18/pilot`.
- **B. train만으로 만든 KB:** KB를 2Wiki train 문항의 근거 triple만으로 만든다(dev 사실 없음, 지운 것 없음).
  dev 사슬 문항을 그 KB에 있는 것으로 나눠(`NP` 둘 다 있음 · `NA` 첫 고리만 없음 · `NN` 둘 다 없음) 구분마다
  300문항씩, `NP`는 조건 `2`, `NA`·`NN`은 `2`와 `2r`로 돌린다. 뜻과 문항 기준은 README 3절.
  데이터는 `data_wiki18_trainkb`에 한 번 만들어 두고(위키 덤프를 한 번 훑는다, 몇 분), 결과는 `runs/<모델>-w18/trainkb`.

VESSL Job(A100 80GB 한 장, `kjs-storage` → `/root`, 같은 이미지, 시간 제한 12시간. 예상 6~7시간):

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; bash scripts/extend.sh'
```

순서: train-only KB 데이터 → 검색 서버 → 주 모델(A, B. B에서 "어느 문단이 사실을 말하는가"를 판정해 문항 풀을 만든다)
→ 다른 모델(A, B. 주 모델의 문항 풀과 판정을 그대로 쓴다) → 새 에피소드 의미 채점 → Search-R1 EM → 보고서 둘.
한쪽만 돌리려면 `SKIP_CAUSE=1` 또는 `SKIP_TRAINKB=1`을 `bash scripts/extend.sh` 앞에 붙인다.
보고서만 다시 볼 때(워크스페이스, CPU):

```bash
cd /root/kbgap && PY=/root/venv-cpu/bin/python; [ -x "$PY" ] || PY=python3
$PY scripts/cause_report.py runs/qwen3-32b-w18 runs/qwen3-14b-w18 runs/qwen2.5-32b-instruct-w18 runs/phi-4-w18
$PY scripts/trainkb_report.py runs/qwen3-32b-w18 runs/qwen3-14b-w18 runs/qwen2.5-32b-instruct-w18 runs/phi-4-w18 --out runs/trainkb_summary.md
```

| 볼 것 | 읽는 법 |
|---|---|
| `summary_cause.md` 4절: `0s` · `0p` · `0h` | `0p`가 `0s`와 비슷하고 `0h`만 낮으면, KB로 안 돌아가는 것은 미리 넣기 탓이 아니라 사이에 낀 문단 검색 탓이다. `0p`도 낮으면 미리 넣기 자체가 행동을 바꾼 것이라 `0h`·`2f` 해석을 약하게 해야 한다 |
| `summary_trainkb.md` 1절: `NP` | 아무것도 안 지운 KB에서도 둘째 단계를 KB로 가는가(`0s`에 해당) |
| 1절: `NA`의 `2` | 다리가 문단에 나온 뒤 KB로 돌아간 비율. 본 실험의 빈칸 A·C(4절에 나란히)와 비슷하면 "답안지에서 한 줄 지운 KB라서 생긴 현상"이 아니다 |
| 1절: `NA`를 X 상태별로 | X가 KB에 아예 없을 때와 다른 사실은 있을 때의 차이 |
| 1절·3절: `NN` | KB로 돌아가도 소용없는 문항. `2r`이 정답률을 깎지 않고 도구 호출만 조금 늘리면, "돌아가 보는 비용은 작다"는 근거가 된다 |
| 3절: `NA`의 `2r − 2` | 지시 한 문장으로 KB 사용과 정답률이 얼마나 오르나 |

D(다리)는 KB 이름이나 위키 문서 제목 어느 쪽으로 조회해도 센다(문단은 문서 제목을 쓰고, train만으로 만든 KB는 모든
제목을 별칭으로 알지는 못한다). `summary_cause.md`는 KB 이름만 맞춰 보므로, 4절의 본 실험 숫자가 조금 높게 나올 수 있다.

### "돌아가라"의 통제: `scripts/control.sh` (프롬프트 v5.5)

`extend.sh`를 조건만 바꿔 다시 부른다. 끝난 에피소드는 건너뛰므로 새 조건만 돈다. **다른 Job과 동시에 돌리지 않는다.**

- **본 실험 문항(빈칸 A·C):** `2s`(문단에 머물러라) · `2r2` · `2k2`(다른 문구) · `2n`(순서 없는 중립 지시) · `0n`(중립 지시, 빈칸 없음).
- **train만으로 만든 KB:** `NA`와 `NN`에 `2s`를 더한다(`2`, `2r`은 이미 있다).
- **두 번째 판정 모델:** 모든 에피소드의 의미 채점을 phi-4로 한 번 더 한다(`ALT_JUDGE=`로 끄거나 바꾼다).

VESSL Job(설정은 앞과 같다. 예상 6~6.5시간):

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; bash scripts/control.sh'
```

| 볼 것 | 읽는 법 |
|---|---|
| `summary_trainkb.md` 3절, `runs/trainkb_summary.md` 둘째 표: `2r − 2s` | `NA`에서 정답률이 높고 `NN`에서는 비슷하면 KB로 돌아가는 것 자체의 가치다. `NA`에서도 비슷하면 `2r`의 이득은 대부분 "한 걸음 더"이고, 그때는 도구 호출 수 차이를 본다 |
| 같은 표: 바로 답한 비율 `2` / `2s` / `2r` | `2s`만으로 크게 줄면, 일찍 멈추는 것은 다음에 할 일을 몰라서다 |
| `summary_cause.md` 5절 | 본 실험 문항에서 같은 비교(`2r − 2`, `2s − 2`, `2r − 2s`)와 문구 통제(`2r2 − 2r`, `2k2 − 2k`) |
| `summary_cause.md` 6절: `0n` · `2n` | 중립 지시에서도 `2n`의 복귀율이 `2`처럼 낮으면, 현상은 "KB 먼저, 없으면 문단"이라는 한쪽 방향 문구 탓이 아니다. `0n`에서 검색부터 한 에피소드의 "그다음" 열은 미리 넣은 것 없는 우회다 |
| `runs/judge_agreement.md` | 판정이 필요했던 답에서 두 판정 모델이 같은 판정을 낸 비율과 kappa |

### 우회의 무엇이 원인인가: `scripts/detour.sh` (프롬프트 v5.6)

`extend.sh`를 조건만 바꿔 다시 부른다. 본 실험 문항의 빈칸 A에서만 돌고(모델당 300문항 × 6조건), train만으로 만든 KB는
건드리지 않는다. 끝난 에피소드는 건너뛴다. **다른 Job과 동시에 돌리지 않는다.**

- **미리 넣은 두 수의 상태:** `0e`(KB에서 다리를 얻은 뒤, 다리가 안 나오는 검색) · `0o`(`0h`의 순서를 바꿈) · `2o`(`2f`의 순서를 바꿈).
- **그 순간에 붙는 문장(모델이 스스로 움직임):** `2xt`(알림만) · `2kt`(`2k`의 문장) · `2rt`(`2r`의 문장). 뜻은 README 3절.
- **두 번째 판정 모델:** 새 에피소드의 의미 채점을 phi-4로 한 번 더 한다.

VESSL Job(설정은 앞과 같다. 예상 4시간 안팎):

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; bash scripts/detour.sh'
```

보고서 앞에 새 조건마다 주 모델의 대화 하나가 찍힌다(미리 넣은 수와 붙은 문장이 의도대로인지 눈으로 확인하는 용도).
보고서 가운데 `What in the detour? — across models`(파일은 `runs/cause_summary.md`)가 네 모델을 한 표에 모은 것이고,
모델별 자세한 표는 `summary_cause.md` 7절과 8절이다.

| 볼 것 | 읽는 법 |
|---|---|
| 7a절: `0e`가 `0h`와 `0p` 사이 어디인가 | 1에 가까우면(`0p` 쪽) 검색을 했다는 것만으로는 KB를 버리지 않는다. 0에 가까우면(`0h` 쪽) 다리를 못 얻은 검색이라도 한 번 하면 문단 쪽에 머문다 |
| 7a절: `2o`가 `2f`와 `0p` 사이 어디인가 | 1에 가까우면 마지막에 KB를 썼다는 것만으로 KB에서 이어 간다. 0에 가까우면 KB를 마지막에 썼어도, 다리를 문단에서 얻었으면 문단에서 이어 간다 |
| 둘을 같이 | `0e` 낮고 `2o` 높음 = 마지막에 쓴 도구를 계속 쓴다. `0e` 높고 `2o` 낮음 = 다리를 알려 준 쪽에서 이어 간다 |
| 7a절: `0o` | 높으면 무엇이 마지막이었는지가 정한다. 낮으면 다리가 나온 문단이 한 번 있었던 것으로 충분하다 |
| 7a절 끝의 `0e check` | 미리 넣은 검색에 다리가 나온 에피소드 수. 0이어야 한다 |
| 7b절: `2xt − 2` | 문장이 그 순간에 온다는 것만의 효과. 작으면 `2kt`, `2rt`를 `2xt`에 견줘 읽는다 |
| 7b절: `2kt − 2xt`, `2kt − 2k` | 작으면 "나머지는 KB에 있다"는 정보는 필요한 순간에 줘도 소용없다. 크면 규칙에 써 둔 자리가 문제였던 것이다 |
| 7b절: `2rt − 2xt`, `2rt − 2r` | 다음 걸음 지시가 그 순간에도 듣는가, 규칙에 둘 때와 얼마나 다른가 |
| 7b절: "same calls as condition 2" | 문장이 붙기 전까지의 도구 호출이 조건 `2`와 같은 에피소드의 비율. 높을수록 문장 하나만 다른 비교다 |
| 8절 | 모델이 스스로 한 우회(검색부터 함, 또는 KB에서 얻고도 검색함)와 미리 넣은 우회를 같은 문항끼리 견준다. 비슷하면 미리 넣은 상태가 실제 행동을 대신할 수 있다. 스스로 한 우회가 몇 건 안 되면 판단하지 않는다 |

`0e`의 검색 결과에는 다리가 없지만, 같은 이름의 다른 대상에 대한 문단이 끼어 KB와 다른 값을 말하는 경우가 있을 수 있다.
`0e`가 예상 밖이면 대화 기록부터 본다: `$PY scripts/show.py runs/<모델>-w18/pilot --condition 0e --limit 5`.

### 그 순간을 모르고 붙여도 되는가: `scripts/remind.sh` (프롬프트 v5.7)

`extend.sh`를 조건만 바꿔 다시 부른다. 끝난 에피소드는 건너뛴다. **다른 Job과 동시에 돌리지 않는다.**

- **만든 빈칸 A (모델당 300문항 × 2조건):** `2ra`(모든 검색 결과에 "KB로 돌아가라"), `2ka`(모든 검색 결과에 "나머지는 KB에 있다").
- **train만으로 만든 KB (갈래당 300문항):** `NA`에 `2rt`·`2ra`, `NN`에 `2ra`, `NP`에 `2r`·`2ra`, `NB`에 `2`·`2r`·`2ra`.
  `NB`는 처음 도는 갈래라 주 모델이 문항을 새로 고른다(문단이 두 사실을 말하는지 판정).
- **두 번째 판정 모델:** 새 에피소드의 의미 채점을 phi-4로 한 번 더 한다.

VESSL Job(설정은 앞과 같다. 예상 7시간 안팎):

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; bash scripts/remind.sh'
```

보고서 앞에 주 모델의 대화가 찍힌다(만든 빈칸의 `2ra` 하나, train-only KB의 `2rt`·`2ra` 하나씩. 문장이 붙은 대화를 고른다).

| 볼 것 | 읽는 법 |
|---|---|
| `runs/cause_summary.md` 마지막 두 표의 `2ra` | 다리를 문단에서 본 뒤 KB로 돌아간 비율. `2rt`(그 순간) 수준이면 순간을 몰라도 된다. `2r`(규칙) 수준이면 `2rt`의 이득은 순간을 안 덕이다 |
| 같은 표의 `2ra − 2ka` | 모든 결과에 붙이는 자리에서도 정보 문장은 안 듣고 다음 걸음 문장만 듣는가 |
| `summary_cause.md` 7b절 끝의 `Note check, 2ka, 2ra` | 문장이 붙은 검색·정독 결과 수. 전부여야 한다 |
| `runs/trainkb_summary.md` 마지막 표 | 모델별로 `NA` 복귀율과 정답률(`2`/`2r`/`2rt`/`2ra`), `NN`·`NP`·`NB` 정답률(`2`/`2r`/`2ra`), KB 전체 정답률과 차이 |
| `summary_trainkb.md` 3절 | 같은 문항에서의 차이. `NN`·`NP`·`NB`의 `2ra − 2`가 손해 확인이다(돌아가도 소용없거나 돌아갈 일이 없는 문항). `NB`는 둘째 사실이 빈칸이라 "KB 복귀" 열이 없다 |
| `summary_trainkb.md` 5절 | 네 갈래를 실제 비율로 가중한 KB 전체. `2ra − 2`가 0보다 크면, 빈칸이 어디 있는지 모르는 채로 문장을 붙여도 전체로 이득이다 |
| `summary_trainkb.md` 3절 끝의 `Note check` | `2rt`: 문장이 다리가 처음 나온 결과에 붙었는지. `2ra`: 모든 검색·정독 결과에 붙었는지 |

train-only KB에서 `2rt`는 다리를 KB 이름이나 위키백과 문서 제목으로 알아본다(그 보고서가 다리를 찾는 방식과 같다).

### 모델 안의 값 읽기와 밀기: `scripts/inside.sh` (v5.8~v5.9, 지시문은 그대로)

끝난 대화(빈칸 A)를 다시 읽혀 숨은 상태를 꺼내고, 방향 하나를 더해 다음 걸음이 바뀌는지 본다. 새 프롬프트는 없다.
모델은 vLLM이 아니라 transformers로 직접 올린다(끝의 의미 채점만 vLLM). `cause.sh`·`detour.sh`의 조건이 끝나 있어야 한다.
**다른 Job과 동시에 돌리지 않는다.** 끝난 단계는 파일로 남아 건너뛰므로, 중간에 끊기면 같은 명령으로 이어서 돈다.

- **A (모델마다, 단계 1~4):** 상태 꺼내기 → 방향 만들기 → 층과 크기 고르기(절반 S) → 고른 밀기 확인(절반 T).
- **B (단계 5):** 고르기에서 KB 조회가 20%p 이상 늘어난 모델만, 대화 전체를 밀기와 함께 돌린다(`2h`, `2vt`, `2va`). 검색 서버가 이때 뜬다.
- **D (단계 6, v5.9):** B와 같은 모델로, 같은 밀기를 train만으로 만든 KB(`remind.sh`의 네 갈래 `NP NA NB NN`)에서 돌린다.
  `2h`(안 밀기)와 `2va`(모든 검색·정독 결과 직후 밀기) 두 가지. 문항은 저장된 조건 `2`가 푼 것 중 절반 T(갈래마다 150개쯤).
  저장된 `2`·`2r`·`2ra`와 같은 문항에서 견주어, 되돌아가도 소용없는 `NB`에서 밀기가 치르는 값과 KB 전체에서의 득실을 본다.
  결과는 `runs/<모델>-w18/inside_tk/`, 표는 `summary_inside.md` 7절. `INSIDE_NO_TK=1`이면 뺀다.
- **C:** 새 대화의 의미 채점(주 모델, vLLM), 보고서.
- **순서:** `INSIDE_MODELS`(기본 Qwen3-14B, phi-4, Qwen3-32B)의 A → 그 모델들의 B → 그 모델들의 D → 시간이 남으면
  `INSIDE_LATER`(기본 Qwen2.5-32B)의 A, B, D.
- **시간:** 시작한 지 `INSIDE_BUDGET_H`(기본 10.5)시간 안에 끝나지 않을 단계는 시작하지 않는다(Job 한도 12시간, 나머지는 C의 몫).
  그런 단계는 끝의 목록에 `PARTIAL`로 찍힌다. 같은 명령으로 다시 올리면 남은 것만 돈다. D만 예외로, 10분 넘게 남았으면
  시작해서 시간이 되는 만큼 돈다. 네 갈래를 번갈아 가며 돌리므로 중간에 끊겨도 갈래마다 비슷한 수의 표본이 남고,
  7절 첫 줄에 "몇 개 중 몇 개"가 찍힌다.
- **끝의 단계 목록:** `OK`, `PARTIAL`(시간이 모자라 멈춤: 다시 올리면 이어서 돈다), `SKIPPED`(돌릴 수 없었음: 저장된 대화와 지시문이
  다르거나 train만으로 만든 KB 실행이 없는 경우로, 다시 올려도 그대로이니 그 단계의 `[inside]` 줄에서 이유를 본다), `FAILED`(오류).
- **v5.9.1:** 대화 전체 단계(B, D)가 1분이 지나면 답을 하나씩만 만들던 버그를 고쳤다(v5.8 Job에서 답 2,017번에 묶음 1,930개).
  결과는 그대로이고 걸리는 시간만 줄어든다.
- **v5.8로 이미 돌린 뒤라면:** 같은 명령으로 다시 올린다. A와 B는 파일을 찾아 건너뛰고(모델을 올리는 몇 분씩은 든다) D와 C만 돈다.

VESSL Job(설정은 앞과 같다. 세 모델 기준 A·B 8시간 안팎, D는 14B급 모델당 1시간 안쪽·32B 2시간쯤으로 예상하지만 처음 도는
종류라 어긋날 수 있다. 한 번에 다 못 끝내면 같은 명령으로 한 번 더 올린다):

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; bash scripts/inside.sh'
```

로그는 `[inside]`로 시작하는 줄만 따라가면 된다(전체는 `logs/inside_full.log`). 맨 끝에 모델을 나란히 놓은 표
(`runs/inside_summary.md`)가 찍히고, 그 앞에 같은 순간에서 밀기 전·후 답변이 모델마다 몇 개 찍힌다.

| 볼 것 | 읽는 법 |
|---|---|
| Checks의 "run here without a push = the saved run's next move" | 여기서 다시 돌린 다음 걸음이 저장된 것(vLLM)과 같은 비율. 낮으면(대략 85% 아래) 프롬프트 복원이나 실행 방식이 어긋난 것이니 아래 표를 믿기 전에 원인부터 본다 |
| 1절 AUC | 다리가 나온 순간, 다음 걸음이 KB 조회인지가 글로 나오기 전 상태에서 갈리는 정도. 0.5는 전혀, 1은 완전히. 프롬프트 길이만으로 낸 AUC보다 뚜렷이 높아야 한다 |
| 2절 `0p`, `0e`의 position | 0은 "끝까지 다리를 KB에서 찾지 않는 순간"의 평균, 1은 "KB 조회 직전"의 평균(둘 다 절반 S, 조건 `2`). `0e`가 `0p`보다 크게 낮으면 빈 검색 하나가 안쪽 상태를 옮긴 것이다. 칸 끝의 AUC(그 상태 안에서 첫 걸음을 가르는 정도)가 낮으면 그 상태에서는 이 방향이 뜻이 없다 |
| 2b절 | 문장별 position. 행동을 바꾼 `2rt`는 크게, 못 바꾼 `2kt`는 작게 옮겨야 앞뒤가 맞는다 |
| 3절 | 층·크기별 KB 조회 비율(절반 S). 크기는 그 층 상태 크기에 대한 비율이고, 작은 것부터 해 보다가 답의 절반 이상이 깨지면 그 층은 거기서 멈춘다. `all four at once`는 네 층에 한꺼번에 민 것. `*`는 답 형식이 90% 아래로 깨진 설정이다 |
| 4절 push / opposite / random / shuffled | 밀기만 오르고, 반대로 밀면 내려가고, 무작위·섞은 방향은 안 밀기와 비슷해야 "그 방향"의 효과다 |
| 5절 빈칸 직후 | 밀어도 검색 비율이 유지되면 필요한 때만 듣는 밀기이고, KB 조회로 바뀌면 아무 때나 KB로 보내는 무딘 밀기다 |
| 6절 `2h` | 저장된 조건 `2`와 비슷해야 한다(같은 대화를 다른 실행기로 돌린 것). `2vt`, `2va`는 `2h`와 견주고, `2rt`, `2ra`(문장)와 나란히 본다 |
| 7절 (D) | train만으로 만든 KB. `2h − 2`는 실행기 차이(0에 가까워야 한다). `2va − 2h`가 밀기의 효과: `NA`에서 오르고, `NP`는 그대로이고, `NB`에서 내려가는 만큼이 밀기의 값이다. `whole KB` 칸은 네 갈래를 나오는 비율로 가중한 것. 마지막 두 줄 `(2va − 2h) − (2r − 2)`, `(2va − 2h) − (2ra − 2)`는 같은 문항에서 밀기의 득실에서 문장의 득실을 뺀 것으로, 구간이 0 위면 밀기가 문장보다 낫다. 정답률은 의미 채점이 끝나기 전에는 모든 줄이 lenient로 찍힌다(첫 줄에 어느 쪽인지 적힌다) |

설정을 바꿀 때: `INSIDE_MODELS="Qwen/Qwen3-14B"`(모델 고르기), `INSIDE_LATER=""`(나중 묶음 없애기),
`INSIDE_ARGS="--n-sweep 40"`(`scripts/inside.py`에 그대로 넘어간다), `NO_RESCORE=1`(의미 채점 생략).
파일은 `runs/<모델>-w18/inside/`에 쌓인다: `points.jsonl`(순간 목록), `directions.npz`·`proj.npz`(방향, 방향 위의 위치),
`states.npy`(밀기를 시도한 층의 상태), `gen.jsonl`(설정별 다음 걸음), `selected.json`(고른 설정과 고르기 표),
`episodes.jsonl`(밀기와 함께 돌린 대화), `summary_inside.md`. 단계 6의 대화는 `runs/<모델>-w18/inside_tk/episodes.jsonl`
(의미 채점은 같은 폴더의 `semantic.jsonl`).
저장된 대화가 바뀌어 순간 목록이 달라지면 앞의 파일은 `*.old-<시각>`으로 옮기고 처음부터 다시 만든다.

CPU에서 흐름만 점검할 때는 `MOCK_LLM=1 MOCK_POLICY=lazy`로 가짜 실행 결과를 만든 뒤 `MOCK_LLM=1 bash scripts/inside.sh`를
돌린다(`scripts/inside_fake.py`의 가짜 모델. 숫자에 뜻은 없다).

### 부족한 사실을 절차로 채우기: `scripts/fill.sh` (프롬프트 v5.10)

조건 `4`·`4u`·`4p`를 더한다(앞선 조건의 지시문은 그대로). `remind.sh`가 끝나 있어야 한다(train만으로 만든 KB의 문항 선택과
`2`·`2r`·`2ra` 에피소드를 쓴다). 끝난 에피소드는 건너뛴다. **다른 Job과 동시에 돌리지 않는다.**

- **돌리는 것:** 주 모델(Qwen3-32B), train만으로 만든 KB의 네 갈래 `NP NA NB NN`, 갈래마다 앞 100문항 × 조건 `1`·`3`·`G`·`4p`·`4u`·`4`
  (2,400 에피소드). 앞 100문항은 `remind.sh`가 쓴 300문항의 앞부분이라, 저장된 `2`·`2r`·`2ra`와 같은 문항에서 견준다.
- **남겨 두는 것:** 갈래마다 나머지 200문항. 절차와 지시문을 굳힌 뒤 한 번에 돌린다(`FILL_N=300`).
- **기준(돌리기 전에 정함):** 주 모델, KB 전체(네 갈래를 나오는 비율로 가중), 같은 문항에서 `4 − 2r`.
  정답률 +5.0%p 이상이고 도구 호출 +1.00 이내면 `GO`, 정답률 +3.0%p 미만이면 `STOP`, 그 밖은 `DISCUSS`.
- **단계:** 1 검색 서버 → 2 주 모델 에피소드 → 3 다른 모델(`OTHER_MODELS`, 기본은 없음) → 4 새 에피소드의 의미 채점 → 대화 4개와 보고서.

VESSL Job(설정은 앞과 같다. 예상 2~3시간: 12월 8일 Job에서 주 모델의 train-only KB 1,200 에피소드가 69분이었고, 여기서는 2,400 에피소드에 `kb_fill` 안의 읽기·판정 호출이 더해진다. `OTHER_MODELS`를 주면 모델마다 그만큼 더 걸린다):

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; bash scripts/fill.sh'
```

로그 끝에서부터 읽는다. 보고서(`runs/fill_summary.md`) 앞에 주 모델의 대화 4개가 찍힌다(`4`의 `NA` 하나, `4`가 틀린 `NN`·`NB` 하나씩, `4p`의 `NA` 하나).
대화 머리의 `kb_fill:` 줄에 그 호출의 검색어와 검색마다의 결과가 나온다.

| 볼 것 | 읽는 법 |
|---|---|
| 3절 `VERDICT` | 미리 정한 기준의 판정. 점 추정으로 판정하고 구간은 참고용이다. `Provisional`이 붙으면 의미 채점이 덜 됐거나 갈래 비율 파일이 없는 것이니 채점을 마치고 다시 본다 |
| 1절 | 같은 문항에서 조건별 정답률(갈래별, KB 전체), unknown·틀린 답 비율, 문항당 도구 호출·검색·모델 호출·프롬프트 글자 수. `1`→`2`→`3`→`4`가 "그대로 / 검색만 / 규칙으로 보완 / 절차로 보완"이다 |
| 2절 `4 − 4p`, `4p − 2r` | 이득이 어디서 오는지. `4p − 2r`은 빈칸 이름으로 만든 검색어의 몫, `4 − 4p`는 문단 대신 KB 한 줄을 돌려준 몫(읽기·확인·쓰기 포함) |
| 2절 `4 − 4u` | 확인(순서 5)을 뺐을 때와의 차이. 답을 찾을 수 있는 문항만 있는 여기서는 확인이 정답률을 깎을 수도 있다. 확인의 쓸모는 찾을 수 없는 문항(R-)에서 따로 본다 |
| 4절 | `kb_fill` 호출이 어떻게 끝났나(넣음 / 이미 있음 / 못 찾음 / 같은 호출 반복), 몇 번째 검색에서 찾았나. `NP`에서 호출이 0에 가까워야 "없는 것만 채운다"가 맞다 |
| 5절 | 빠진 사실마다: 에이전트가 그 사실을 짚었나 → 그 사실을 말하는 문단이 검색에 걸렸나 → 넣었나 → 값이 맞나. 어디서 새는지가 여기서 보인다 |
| 6절 | 검색 한 번마다의 결과. "the model said none"이 많으면 검색이, "refused"가 많으면 확인이 병목이다 |
| 7절 | 첫 사실을 넣은 직후 다리를 KB에서 조회했나. 조건 `2`에서 안 되던 것이 여기서 되는지 본다 |
| 8절 | 실패 예시(문단은 걸렸는데 못 넣음 / 맞는 값을 확인이 거절 / 틀린 값을 넣음). 지시문을 고칠 때 먼저 본다 |

설정을 바꿀 때: `FILL_N=300`(전 문항), `FILL_CONDS="4"`(돌릴 조건), `OTHER_MODELS="Qwen/Qwen3-14B microsoft/phi-4"`(다른 모델도),
`FILL_METHOD`·`FILL_BASELINE`·`FILL_REPORT_CONDS`(견줄 조건), `REPORT_ONLY=1`(돌리지 않고 보고서만 다시), `NO_SHOW=1`(대화 생략).
지시문을 고치게 되면 조건 이름을 새로 붙인다(예: `4b`). 끝난 `4`의 에피소드는 지우지 않고 남겨, 고치기 전 결과도 기록에 남는다.

CPU에서 흐름만 점검: `MOCK_LLM=1 FILL_N=20 bash scripts/fill.sh`(가짜 모델은 정답 사슬을 읽으므로 숫자와 판정에 뜻은 없다).
`bash scripts/run_all.sh oracle`의 점검 목록에도 `4`·`4u`·`4p`가 들어 있다.

### 4u 확인: `scripts/verify4u.sh` (프롬프트 v5.11)

파일럿(`fill.sh`)에서 고른 `4u`를 **파일럿에 쓰지 않은 문항**에서 확인한다. 조건 `4un`을 더한다(앞선 조건의 지시문은 그대로).
`remind.sh`와 `fill.sh`가 끝나 있어야 한다. 끝난 에피소드는 건너뛴다. **다른 Job과 동시에 돌리지 않는다.** 판정 규칙은 돌리기 전에
`DESIGN.md` 12절에 적는다.

- **문항:** 모델마다 train-only KB 선택의 갈래별 앞 300문항(`2`·`2r`·`2ra`가 돈 문항)에서, **어느 모델에서든** 파일럿에서
  `4`·`4u`·`4p`가 돈 문항을 빼고, `2r` 에피소드가 없는 문항도 뺀 나머지. 파일럿 문항 목록은 첫 실행 때 한 번만 만들어
  `runs/verify4u/pilot_qids.json`에 두고, 다시 돌릴 때는 그 파일을 읽는다(이 Job이 만든 에피소드가 파일럿으로 잘못 세지지 않게).
  이 파일은 지우지 않는다. 모델마다 실제로 돌린 문항은 `runs/<모델>-w18/trainkb/heldout_verify.json`에 남고, 보고서는 이 파일만 읽는다.
- **조건:** 네 모델(Qwen3-32B, Qwen3-14B, Qwen2.5-32B-Instruct, phi-4) × `4u`·`4un`·`4p`. 시간이 남으면 Qwen3-32B·14B의 `4`.
- **시간 한도:** `VERIFY_BUDGET_MIN`(330분). 시작 후 315분이 지나면 새 에피소드를 시작하지 않고, 채점과 보고서는 반드시 돈다.
  못 돈 것은 같은 명령으로 이어 돌린다. `4`는 남은 시간이 예상치(32B 35분, 14B 25분)보다 적으면 시작하지 않는다.
- **단계:** 0 파일럿 문항(한 번만)·모델별 문항 목록과 `2r` 확인(모델 호출 없음, 갈래마다 `MIN_HELDOUT`(100)문항이 안 되면 그 모델은 건너뜀)
  → 1 검색 서버 → 2 모델별 에피소드(주 모델부터) → 3 시간이 남으면 `4` → 4 의미 채점 → 대화 3개와 보고서.
- **예상:** 4시간 반 안팎(로그 기준 4시간 20분 + 컨테이너 시작). 크레딧은 시간당 1.85로 잡아 8 안팎. 끝에 이 스크립트가 쓴 시간과
  크레딧 어림이 찍힌다(컨테이너 시작 시간은 빠짐).

VESSL Job(설정은 앞과 같다):

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; bash scripts/verify4u.sh'
```

로그 끝의 `runs/verify4u_summary.md`부터 읽는다.

| 볼 것 | 읽는 법 |
|---|---|
| 맨 위 표와 `VERDICT` | 모델마다 갈래별 `4u − 2r`, `4un − 4p`(KB 전체), `4u − 4un`(그 문장의 몫), `4u − 4p`. 규칙 A·B·C의 통과 여부와 판정이 찍힌다. `Provisional`이 붙으면 의미 채점이 덜 된 것이니 채점을 마치고 다시 본다 |
| 해석 | A와 C 통과: 절차가 지시문(`2r`)과 문단(`4p`)을 둘 다 이김. A만 통과: `4u`가 `2r`은 이기지만, 그 문장 없이는 절차가 문단을 못 이김(이득이 그 문장에 기댐). A 실패: 확인 안 됨 |
| 모델별 쪽 6절 | Qwen2.5·phi-4는 읽기 형식(`<found>`)을 처음 쓴다. "reply without a <found> tag"가 높으면 그 모델의 숫자는 형식 문제부터 본다 |
| 모델별 쪽 9절 | KB가 "Similar names"로 보여 준 다른 이름으로 `kb_fill`을 부른 횟수와, 그중 질문의 사슬과 상관없는 호출 수(논문의 한계에 쓴다) |
| `STAGES` | 건너뛴 모델·단계(`SKIPPED`)와 그 이유 |

설정: `VERIFY_BUDGET_MIN`, `OTHER_MODELS`, `EXTRA_MODELS`·`EXTRA_CONDS`(빈 값이면 `4`를 안 돌림), `MIN_HELDOUT`, `REPORT_ONLY=1`(보고서만 다시),
`NO_SHOW=1`(대화 생략). CPU에서 흐름만 점검: `fill.sh`를 가짜 모델로 돌린 뒤 `MOCK_LLM=1 VERIFY_N=40 MIN_HELDOUT=5 bash scripts/verify4u.sh`.

### 공개 방법과 비교, 4u의 상한 사다리, 설계 점검: `scripts/baselines.sh` (프롬프트 v5.14)

공개된 방법 넷을 **그 방법의 원본 코드로**, 우리와 같은 문항·KB·말뭉치·검색기·모델에서 돌린다. 같은 문항에서 `4u`의 상한
사다리(`4ug`·`4uv`·`4ugv`)를 돌리고, 설계 자체가 맞는지 보는 점검 셋을 같이 돌린다. `verify4u.sh`가 끝나 있어야 한다
(모델마다 `runs/<모델>-w18/trainkb/heldout_verify.json`을 읽는다). 끝난 문항은 건너뛴다. **다른 Job과 동시에 돌리지 않는다.**

- **원본 코드:** `scripts/baselines_fetch.sh`가 고정 커밋으로 `$WORK/baselines_src/`에 받는다. 저장소에는 넣지 않는다
  (MIGRES·GoG·DoM은 라이선스가 없다). `kbgap/baselines/`의 어댑터가 바깥에서 연결만 한다: OpenAI 클라이언트를 우리 vLLM으로,
  Freebase 함수를 train-only KB로(`kb_api.py`), 검색을 E5·wiki-18로. 무엇을 바꿨는지는 각 파일 맨 위에 적혀 있다.
- **문항:** 모델마다 held-out 목록의 갈래별(NP·NA·NB·NN) 앞 `BL_N`(100)문항. 기록은 `runs/<모델>-w18/baselines/`
  (우리 에피소드와 같은 형식이라 같은 채점기로 채점된다).
- **방법:**

| 기록 이름 | 방법 | 원본에서 바꾼 것 |
|---|---|---|
| `B:sr1ckpt` | Search-R1 공개 체크포인트(Qwen2.5-7B, RL, 기본 `SR1_CKPT`) | 없음(검색 서버만 우리 것, 같은 E5·wiki-18·top-3) |
| `B:sr1` | Search-R1의 추론 루프와 프롬프트를 우리 모델로(학습 없음) | 모델만 |
| `B:migres`, `B:migres+kb` | MIGRES 그대로 / KB의 2홉 사실을 처음 아는 정보로 준 것 | BM25 → E5(같은 wiki-18). T5-XXL 함의 필터는 모든 모델에서 끔(32B 옆에는 GPU에 안 들어가서, 네 모델을 같은 설정으로. `MIGRES_NLI=auto`면 14B급에서만 켬) |
| `B:migres+nli` | MIGRES, T5-XXL 함의 필터 켬 | 14B급 모델에서만(필터가 GPU에 들어가는 곳). `B:migres`와의 차이가 필터를 뺀 값이다(`MIGRES_NLI_14B=0`이면 안 돌림, T5-XXL 45GB를 받음) |
| `B:gog` | GoG(KG 탐색 + 모델 지식으로 트리플 생성) | Freebase → train-only KB. 텍스트 검색은 원래 없음(우리 조건 G와 같은 쪽) |
| `B:dom` | DoM(KG 에이전트 + 위키 에이전트 + 판정, Hybrid) | Freebase → train-only KB, 실시간 위키 API → wiki-18 문서(E5로 찾고 같은 제목 문단을 이어 붙임) |

- **상한 사다리(`4u`와 도구·규칙·예산이 같다):** `4ug` 빠진 사실의 이름을 알려 줌(두 번째 홉의 주어는 다리라서 "(X의 r1)"로만),
  `4uv` 이름을 맞게 대면 정답 값을 넣어 줌(검색 없음), `4ugv` 둘 다. **관문(돌리기 전에 정함):** `4ug − 2r`(빈칸 갈래)이 +5pp가
  안 되면 "이름 대기"를 고치는 방법은 만들 가치가 없다.
- **설계 점검:** ① 환경: 공개 체크포인트를 FlashRAG 2Wiki dev 무작위 `SR1_REPRO_N`(1000)문항에 돌려 논문 EM(0.382)과 비교.
  멀면 아래 숫자를 믿기 전에 검색기·프롬프트부터 본다. ② KB 연결: NP(빠진 것 없음)에서 KG 방법이 `2r`보다 20pp 넘게 낮으면
  어댑터 문제로 본다(기록의 trace를 연다). ③ 선택 편향: 선택 필터를 하나도 안 거친 문항 `UNF_N`(50)개씩에서 `2r`·`4u`와 방법들을
  다시 돌려, `방법 − 2r`이 선택 문항과 같은 방향인지 본다(`runs/<모델>-w18/trainkb_unfiltered`, `baselines_unfiltered`).
  무필터 문항에는 상한 사다리와 `4un`, `4ung`(`4un` + 정답 이름, v5.13)도 돌린다(`UNF_CONDS`, 기본 `2r,4u,4un,4ung`).
  첫 실행에서 선택이 채우기 쪽에 유리하다고 나와서(`4u − 2r`의 부호가 뒤집힘), 관문이 선택 없이도 서는지 본다. 읽는 규칙은
  DESIGN 13.9: 바탕은 `4u`·`4un` 중 오라클 없이 높은 쪽, "바탕 + 정답 이름 − 2r"(빈칸 갈래)의 모델 평균이 +5pp 이상이어야
  이름 대기 방법을 만든다(선택 문항의 관문과 둘 다). 보고서의 "Means over the models" 표 아래 줄이 판정이다.
- **순서:** 0 코드 받기·패키지·검색 서버·무필터 문항 → 1 체크포인트(점검 ①, 그다음 모든 모델의 문항) → 2 모델마다 서버 한 번
  띄우고 상한 사다리 → `sr1` → `migres` → `gog` → `dom` → 점검 ③ (주 모델은 마지막, 그대로 채점기로 씀) → 3 의미 채점 → 4 보고서.
- **GPU:** 32B 모델은 `gpu_memory_utilization` 0.90(재순위 모델 자리), 14B급은 0.62. 첫 실행 때 bge 모델들, 체크포인트
  (약 30GB), spaCy `en_core_web_lg`를 내려받는다(`MIGRES_NLI=auto`나 `on`이면 T5-XXL 45GB도). 볼륨 여유를 먼저 본다.
- **시간 한도:** `BL_BUDGET_MIN`(600분). 570분이 지나면 새 단계를 시작하지 않고 채점과 보고서는 반드시 돈다. 남은 것은 같은
  명령으로 이어 돌린다.

**먼저 `DRY=1`로 한 번 돌린다**(갈래별 3문항, 체크포인트 재현 30문항, 1시간 안팎). 끝에 방법마다 대화 하나가 찍힌다. 각 방법이
KB 사실을 실제로 보는지(GoG·DoM의 `records`/`kg_results`에 트리플이 있는지), 답을 뽑는지(`prediction`이 비지 않는지),
실패(`failed`)가 없는지 확인한 뒤 본 실행을 돌린다. 본 실행 시간은 DRY 로그의 문항당 시간으로 어림한다.

VESSL Job(설정은 앞과 같다). 처음 돌릴 때(시운전):

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; DRY=1 bash scripts/baselines.sh'
```

첫 실행 뒤 이어 돌릴 때: 주 모델을 먼저 다 돌리고(관문을 정하는 모델이라 시간 한도에 잘리지 않게), 그다음 나머지 모델의 무필터 사다리만 돌린다. phi-4의 남은 방법(MIGRES 나머지·`migres+nli`·GoG·DoM, 무필터 방법)은 결정에 쓰이지 않아 뒤로 미룬다:

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; export SKIP_CKPT=1; OTHER_MODELS= bash scripts/baselines.sh || true; BL_METHODS= UNF_METHODS= bash scripts/baselines.sh'
```

남은 방법은 나중에 `SKIP_CKPT=1 bash scripts/baselines.sh` 하나로 돈다(끝난 것은 건너뛴다).

방법 `5s`·`5sn`(질문을 변수가 든 KB 칸의 사슬로, DESIGN 13.11)을 선택 문항과 무필터 문항에 돌릴 때(공개 방법은 안 돌림). 무필터는 갈래당 150(`UNF_N=150`, 같은 seed의 앞 50 포함)으로 늘려 `2r`·`4un`·`4ung`도 같이 돌린다. 50이면 네 모델 평균 차이의 구간이 ±6%p쯤이라 판정의 +3.0을 가리지 못해서, 결과를 보기 전에 늘렸다. `4u`와 오라클 사다리는 앞 50에만 있고, 보고서는 두 조건이 다 있는 문항끼리만 견준다. 6~8시간:

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; SKIP_CKPT=1 BL_METHODS= UNF_METHODS= ORACLE_CONDS=5s,5sn UNF_CONDS=2r,4un,4ung UNF_N=150 bash scripts/baselines.sh'
```

보고서의 "The method" 절 마지막 줄이 13.11의 판정이다. 어디서 깨지는지는 `python scripts/funnel.py runs --sub trainkb_unfiltered --conds 4un,5s,5sn`, 칸 사슬을 어떻게 썼는지는 `scripts/chain_stats.py`, 검색량은 `scripts/search_stats.py`(셋 다 기록만 읽는다).

본 실행은 마지막의 `DRY=1 `을 뺀다. 로그 끝의 `runs/baselines_summary.md`부터 읽는다.

| 볼 것 | 읽는 법 |
|---|---|
| Design check 1 | `PASS`면 우리 검색 환경이 Search-R1 논문의 환경을 재현한다. `CHECK`면 이 표 아래 숫자는 보류 |
| 모델별 표 | 같은 문항에서 `2r`·`4p`·`4un`·`4u`·상한 사다리·방법들의 갈래별 점수. `not judged`가 0이 아니면 채점을 마저 한다 |
| `method − 2r` | 각 방법이 지시문 조건 `2r`보다 나은지(KB 전체, 빈칸 갈래만). 구간이 0 위인 방법이 있으면 그것이 새 방법이 넘어야 할 상대다. `4u`는 앞 절에서 확인되지 않은 조건이라 참고 줄로만 본다 |
| oracle ladder | 관문 통과 여부. `4u+gold values − 4u`가 크면 막힌 곳은 검색·읽기, `4u+gold names − 4u`가 크면 이름 대기 |
| Design check 2 | `CHECK the KB adapter`가 뜬 방법은 trace부터 본다 |
| Design check 3 | 선택 문항과 무필터 문항에서 `방법 − 2r`의 방향이 같으면 선택이 KB를 쓰는 조건 쪽으로 기울지 않았다는 뜻 |
| Means over the models | 무필터 문항의 사다리를 모델 평균으로(같은 문항이라 함께 다시 뽑은 구간). 마지막 줄이 DESIGN 13.9의 판정 |

설정: `BL_N`, `BL_METHODS`(예: `"sr1 gog"`), `ORACLE_CONDS`(빈 값이면 안 돌림), `SR1_CKPT`, `SR1_REPRO_N`, `UNF_N`(0이면 점검 ③ 생략),
`UNF_METHODS`(기본 `sr1 gog dom`: MIGRES는 비싸서 점검 ③에서 뺌), `UNF_CONDS`(기본 `2r,4u,4un,4ung`), `MIGRES_NLI`(기본 `off`, `auto`/`on`), `BL_BUDGET_MIN`, `OTHER_MODELS`, `REPORT_ONLY=1`(보고서만 다시), `SHOW=1`(대화 출력).

### 새 무필터 문항에서 5c 판정: `scripts/heldout5c.sh` (프롬프트 v5.15)

`5c`·`5cn`은 `5s`·`5sn`에서 `kb_lookup`을 뺀 것이다(DESIGN 13.13). 13.12의 진단에서 phi-4는 질문의 엔티티를 `kb_lookup`으로
찾다가 "KB에 없다"를 받으면 `kb_chain`을 부르지 않고 끝냈다(무필터 빈칸에서 호출 19%). `5c`는 도구를 `kb_chain` 하나로 줄이고
지시문에 "kb_chain은 칸마다 KB를 먼저 보고 없을 때만 문단을 찾으니, KB에 없을 것 같아도 부르라"를 넣었다. 그 결과 둘이 같이
바뀐다: "Similar names" 목록의 이름은 칸의 주어가 될 수 없고(목록을 주던 `kb_lookup`이 없다), 질문 괄호 안의 이름("One Love
(Carlene Carter Song)"의 Carlene Carter)은 주어가 될 수 있다. 다른 조건의 프롬프트는 그대로다.

- **문항:** 무필터 seed 7 순서에서 갈래별 151번째부터, 이전 실행이 한 번이라도 건드린 문항을 빼고 앞 `HO_N`(150)개.
  "건드린 문항"은 어느 모델이든 `episodes.jsonl`과 `selection.jsonl`의 모든 줄(선택에서 걸러진 문항 포함)이다. 선택은 섞은 순서의
  앞에서부터 시도하므로 시도한 문항을 통째로 빼야 남은 문항이 무작위로 남는다(통과한 문항만 빼면 필터를 통과하는 문항이 덜 남는다).
  목록은 첫 실행이 `runs/heldout_used_qids.json`에 쓰고, 다시 돌려도 그 목록을 쓴다(같은 문항). 네 모델이 같은 문항.
  기록: `runs/<모델>-w18/trainkb_heldout/`. 갈래에 남은 문항이 150보다 적으면 남은 것을 다 쓰고, `HO_MIN`(100)보다 적으면 멈춘다
  (이 확인은 검색 서버를 띄우기 전, 맨 처음에 한다: 로그의 `[pool]` 줄).
- **관문(돌리기 전에 정함):** phi-4로 13.12에서 본 무필터 빈칸 문항의 갈래별 앞 34개(102문항)에 `5c`만 돌린다. `kb_chain`을
  한 번이라도 부른 문항이 50% 미만이면 Job을 거기서 멈춘다(20분 안팎). 같은 문항의 13.12 `5s` 호출률과 정답률을 옆에 찍는다.
- **조건:** 모델마다 `2r`·`5c`를 먼저 모든 문항에, 그다음 `4un`·`4ung`·`5cn`. phi-4부터, 주 모델은 마지막(그대로 채점기로 씀).
- **판정(DESIGN 13.13, 13.11과 같은 규칙):** 네 모델 평균 `5c − 2r`이 빈칸에서 +3.0%p 이상이고 95% 구간이 0 위, KB 전체에서 0 이상.
- **시간:** 8~9시간(관문, 채점 포함), 크레딧 15~17(시간당 1.85). 한도 `HO_BUDGET_MIN`(720분): 690분이 지나면 새 에피소드를
  시작하지 않고 채점과 보고서는 돈다. 남은 것은 같은 명령으로 이어 돈다. 아끼려면 `HO_REST=4un`(`4ung`·`5cn` 생략, 5~6시간).

VESSL Job(설정은 앞과 같다):

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; bash scripts/heldout5c.sh'
```

로그 끝의 `runs/heldout_summary.md`부터 읽는다.

| 볼 것 | 읽는 법 |
|---|---|
| 1. Gate | phi-4가 `5c`에서 `kb_chain`을 부른 비율과 같은 문항의 `5s`(13.12). `STOP`이면 그 뒤는 돌지 않았다 |
| 2. Means | 네 모델 평균. 첫 두 줄이 판정에 쓰인다. `5c − 4un`(사슬의 몫), `4ung − 5c`(남은 이름 천장), `5c − 5cn`(퇴로의 값)은 보고만 |
| 3. Per model | 모델별 값과 `kb_chain` 호출률. 관찰이고, 판정은 평균으로만 한다 |
| 5. Cost | 문항당 도구 호출·검색·모델 호출, NP(KB에 다 있는 갈래)의 검색 |
| 6. 표본 점검 | 새 문항과 13.12 문항에서 `2r` 정답률과 문항 유형이 비슷한지 |
| Verdict | DESIGN 13.13의 판정. `Provisional`이 붙으면 채점이나 문항이 덜 된 것이니 같은 명령으로 마저 돌린다 |

같은 로그에 칸 사슬(`runs/heldout_chain.md`), 검색량(`heldout_search.md`), 깔때기(`heldout_funnel.md`) 표가 이어 찍힌다.

판정 뒤 점검(기록만 읽음, GPU 없음): `python scripts/heldout_checks.py runs --out runs/heldout_checks.md`. 문항 유형별(compositional · inference) `5c − 2r`과 13.12 문항의 유형 비율로 다시 잰 값, 채점 모델 없이 정확 일치·같은 KB 엔티티만 센 `5c − 2r`, 조건별로 채점 모델만 맞다고 본 답의 비율. 판정은 바꾸지 않는다.

설정: `HO_N`, `HO_MIN`, `HO_OFFSET`, `HO_FIRST`·`HO_REST`, `GATE_MODEL`(빈 값이면 관문 없음), `GATE_N`, `GATE_MIN`, `HO_BUDGET_MIN`,
`OTHER_MODELS`, `DRY=1`(갈래별 3문항, 관문 6문항, 관문으로 멈추지 않음), `REPORT_ONLY=1`(보고서만 다시). CPU에서 흐름만 점검:
`MOCK_LLM=1`에 작은 데이터(`TK_DATA`, `W18_DATA`, `DATA_DIR`)와 작은 `HO_N`·`HO_OFFSET`·`GATE_N`.

### 두 번째 데이터셋, MetaQA 2홉에서 5c 대 2r: `scripts/metaqa.sh` (프롬프트 v5.15 그대로)

KB, 코퍼스, 빈칸 만드는 방식이 모두 다른 데이터에서도 `5c − 2r`이 서는지 본다(DESIGN 13.14). 5c의 프롬프트와 코드는 2Wiki와 같다.

- **데이터(Job이 받아서 만든다):** MetaQA KB와 2홉 질문은 HF 사본(리비전 고정), WikiMovies 영화 문서는 ParlAI 미러에서 받는다.
  파일마다 SHA-256을 대조하고, `$WORK/metaqa`(= `/root/metaqa`)에 두어 다시 받지 않는다. `scripts/prepare_metaqa.py`가 KB
  트리플마다 50% 확률로 지우고(seed 0, PullNet 방식), 거름을 거친 문항을 2Wiki와 같은 네 묶음으로 나눈다. 결과는
  `data_metaqa/`(test)와 `data_metaqa_dev/`(dev, 관문용)이다. 문서는 100단어 안팎 문단 26,185개로 자르고 BM25로 찾는다(각 실행이
  메모리에 만들고 데이터 폴더에 캐시한다. 검색 서버도 GPU 인덱스도 없다). E5가 드문 사람 이름을 못 찾아서다(1홉 근거 문단이 상위 3개에
  드는 비율 E5 45%, BM25 95%; DESIGN 13.14 수정). `MQ_RETRIEVER=e5`면 E5 인덱스를 GPU로 만들고 포트 8101에 서버를 띄운다(보고만).
- **문항:** 묶음마다 seed-7 순서의 앞 `MQ_N`(150)개. 네 모델이 같은 문항을 받는다(`runs/<모델>-w18/metaqa_test/metaqa_list.json`).
- **관문:** phi-4의 `5c`를 dev 빈칸 문항(묶음마다 34개)에 돌린다. `kb_chain`을 부른 문항이 50% 미만이면 test는 돌리지 않는다.
- **조건:** `MQ_FIRST`(2r, 5c). `MQ_REST=4ung`을 붙이면 정답 이름 조건도 같이 돈다(보고만 하고, 1~2시간 더 걸린다).
- **판정(DESIGN 13.14, 13.13과 같은 규칙):** 네 모델 평균 `5c − 2r`이 빈칸에서 +3.0%p 이상이고 95% 구간이 0 위, KB 전체에서 0
  이상. 가중치는 MetaQA 자신의 묶음 비율이다(NP 28.4, NA 24.6, NB 25.3, NN 21.7).
- **시간:** 3~4시간, 크레딧 6~8. 한도 `MQ_BUDGET_MIN`(360분)이고, 남은 것은 같은 명령으로 이어 돈다.

VESSL Job(설정은 앞과 같다):

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; bash scripts/metaqa.sh'
```

로그 끝의 `runs/metaqa_summary.md`부터 읽는다.

| 볼 것 | 읽는 법 |
|---|---|
| 1. Gate | phi-4가 dev에서 `5c`로 `kb_chain`을 부른 비율. `STOP`이면 그 뒤는 돌지 않았다 |
| 2. Means | 네 모델 평균. 첫 두 줄이 판정에 쓰인다(`4ung`을 돌렸으면 그 줄도 나오지만 보고만 한다) |
| 3. Per model | 모델별 값과 `kb_chain` 호출률. 관찰이다 |
| 4. Accuracy | 모델 × 묶음 정답률(MetaQA 가중) |
| 6. By what is asked | 경로의 둘째 관계(연도, 장르, 언어, 감독, 각본, 출연)별 빈칸 정답률. 관찰이다 |
| Verdict | DESIGN 13.14의 판정. `Provisional`이 붙으면 같은 명령으로 마저 돌린다 |

같은 로그에 깔때기(`runs/metaqa_funnel.md`), 검색량(`metaqa_search.md`), 칸 사슬(`metaqa_chain.md`) 표가 MetaQA 가중치로 이어 찍힌다.

설정: `MQ_N`, `MQ_FIRST`·`MQ_REST`, `MQ_RETRIEVER`(bm25 | e5), `GATE_MODEL`(빈 값이면 관문 없음), `GATE_N`, `GATE_MIN`, `MQ_BUDGET_MIN`, `MQ_ROOT`, `MQ_DATA`,
`OTHER_MODELS`, `DRY=1`(묶음마다 3문항, 관문 6문항, 관문으로 멈추지 않음), `REPORT_ONLY=1`(보고서만 다시). CPU에서 흐름만 점검:
`MOCK_LLM=1`(가짜 모델을 쓰고, `MQ_RETRIEVER=e5`면 E5 대신 해시 인덱스를 쓴다. 숫자는 결과가 아니다).

### 방어 실험, 5c의 무엇이 차이를 만드나: `scripts/defence.sh` (프롬프트 v5.16)

논문을 '문제 제시 → 해결'로 쓸 때 나올 반론을 미리 막는다(DESIGN 13.15). 5c는 바꾸지 않는다. v5.16에서 기존 조건의 시스템
프롬프트와 도구 목록은 v5.15와 바이트 단위로 같고, 다섯 조건만 새로 생겼다. 각 조건은 하나만 바꾼다.

| 조건 | 바꾼 것 | 막는 반론 |
|---|---|---|
| `5cg` | 5c에서 주어 확인을 끔(지시문 그대로, 짐작한 이름도 칸의 주어가 됨) | "짐작을 막아서가 아니라 변수로 미리 계획해서 올랐다"(ReWOO, LLMCompiler) |
| `5ck` | 5c에서 KB 단계를 끔(모든 칸을 문단에서 찾음, 해당 문장 둘만 바뀜) | "KB 조회가 아니라 칸마다 검색해서 올랐다" |
| `5cv` | 5c에 채운 값의 확인(인용 문단에 두 이름 + 판정 모델)을 켬 | "5c는 TGComplete에서 확인만 뺀 것이다" |
| `2d` | 2r + 첫 메시지에서 도구 호출 전에 하위 질문을 `<plan>`에 적기(안 적고 행동하면 한 번만 알림) | "질문을 먼저 나누기만 해도 된다"(Self-Ask, DoM) |
| `sa` | Self-Ask식(KB 없이 후속 질문마다 검색) | 위와 같음, 공개 방식 쪽 |

- **A, 2Wiki:** 13.13의 새 문항 571개(목록 고정)에 `DF_A_CONDS`(2d, sa, 5cg, 5ck, 5cv). `scripts/heldout5c.sh`를 그대로 부르고,
  2r·5c·4un·4ung·5cn은 기록이 있어 건너뛴다(다시 돌지 않는다).
- **B, MetaQA:** 13.14의 test 600문항에 2r·5c(13.14의 판정) 뒤로 `DF_B_REST`(4ung, 2d, sa). `scripts/metaqa.sh`를 그대로 부른다.
  처음이면 데이터를 받아 만들고 관문을 돈다(관문이 멈추면 B는 거기서 끝난다).
- **0단계:** 아무것도 띄우기 전에 `scripts/check_defence.py`가 장난감 KB에서 다섯 조건이 바꾼 하나만 바꾸는지 점검한다(몇 초).
  `FAIL`이 하나라도 있으면 잡은 거기서 멈춘다.
- **0b단계:** MetaQA 입력을 받고(체크섬 대조) 데이터와 문항 목록까지 만든다(`MQ_PREP_ONLY=1`, GPU 없이 1~2분). B가 7시간 뒤에
  다운로드나 데이터 문제로 멈추는 일을 막으려는 것이다. 실패하면 경고를 찍고 A는 그대로 돈다. **Job을 건 뒤 5분쯤에 로그의
  `[defence] preflight` 아래 두 줄이 모두 `OK`인지 한 번 확인한다.**
- **시간:** A 약 7시간, B 약 7~8시간, 합쳐 14~16시간, 크레딧 26~30. 파트마다 한도(`DF_A_BUDGET_MIN`, `DF_B_BUDGET_MIN`, 600분)가
  있어 채점과 보고서는 항상 돈다(둘 다 한도를 다 써도 20시간 남짓). 끊기면 같은 명령으로 이어 간다. 기록을 쓰는 도중에 끊겨 잘린
  마지막 줄은 다음 실행이 버리고 그 문항만 다시 돌린다(로그에 `[warn]`).

VESSL Job(설정은 앞과 같다):

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; bash scripts/defence.sh'
```

로그 끝의 `runs/defence_summary.md`부터 읽는다. 13.13·13.14의 보고서(`heldout_summary.md`, `metaqa_summary.md`)도 각 파트가 다시 쓴다.

| 볼 것 | 읽는 법 |
|---|---|
| 1. 2Wiki 표 | 비교마다 네 모델 평균(빈칸, KB 전체)과 오른쪽 칸의 읽는 법(DESIGN 13.15). `(context)` 줄은 맥락이다 |
| Mechanism | `5cg free`: 5c라면 막혔을 주어로 칸을 돌린 문항 비율. 5% 미만이면 주어 확인이 작동할 일이 드물었다는 뜻이다. `5cv dropped`: 읽은 값 중 확인에서 떨어진 비율. `2d plan`: 행동 전에 계획을 적은 문항 비율 |
| 2. MetaQA 표 | 첫 줄 `4ung − 2r`이 "문제가 MetaQA에서도 재현되나"다 |
| Readings | 13.15의 읽는 법을 그대로 적용한 문장. 13.13·13.14의 판정은 바꾸지 않는다 |

설정: `DF_PARTS`(AB | A | B), `DF_A_CONDS`, `DF_B_REST`, `DF_A_BUDGET_MIN`, `DF_B_BUDGET_MIN`, 그리고 두 스크립트의 설정(`OTHER_MODELS`,
`GATE_MODEL`, `MQ_DATA` 등)이 그대로 넘어간다. `REPORT_ONLY=1`(보고서만 다시), `MOCK_LLM=1`(CPU 흐름 점검, 숫자는 결과가 아니다).
`DRY=1`(두 파트 모두 묶음당 3문항)은 서버에서 쓸 때 주의한다: 13.13 기록이 있는 폴더에서 돌리면 `heldout_list.json`과
`heldout_summary.md`가 12문항짜리로 잠시 바뀐다. 기록(에피소드)은 그대로이고, 그 뒤 `DRY` 없이 돌리면 571문항 목록과 보고서가
같은 내용으로 다시 써진다. 그래서 `DRY=1`을 돌렸으면 반드시 본 실행까지 이어서 돌린다.

### 전용 부품을 뺀 5c: `scripts/generic.sh` (프롬프트 v5.17, 조건 `5cx`)

5c의 채움에는 2Wiki 관계에 맞춰 쓴 것이 셋 있다: 관계 바꿔쓰기 표, 관계별 검색 질문 문장, "the <관계> of <주어>" 꼴의 읽기 질문. `5cx`는 지시문과 도구는 5c 그대로 두고 이 셋만 뺀다(관계는 이름으로만 맞추고, 검색은 "주어 관계"와 주어만, 읽기 질문은 "fact wanted의 ? 자리 값"). 기존 조건의 지시문은 v5.16과 같다.

- A: 2Wiki 새 문항 571개에 `5cx`만 새로 돈다(2r·5c 기록은 건너뜀).
- B: MetaQA **dev** 문항(묶음당 150)에 2r·5c·5cx. 기록은 `runs/<모델>-w18/metaqa_dev/`. test 기록과 `metaqa_summary.md`(13.14)는 건드리지 않는다.
- 보고서 `runs/generic_summary.md`(마지막 절이 13.17의 읽기), `generic_chain.md`, `metaqa_dev_funnel.md`.
- 약 3시간, 크레딧 5~6. 끊기면 같은 명령으로 이어 간다. 서버에서 `DRY=1`은 쓰지 않는다.

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; bash scripts/generic.sh'
```

### 결과가 닿는 범위: `scripts/scope.sh` (프롬프트 v5.17 그대로, 새 조건 없음)

두 가지를 잰다. (1) 2r에서 "KB로 돌아가라" 한 문장을 뺀 에이전트(조건 `2`)가 빈칸 문항에서 얼마나 내려가나: 2Wiki 새 문항 571개, MetaQA test 600·dev 600. (2) 지금까지의 2Wiki 결과는 모두 `prepare_trainkb.py`가 남긴 문항(KB가 헷갈리게 하지 않고, 두 사실 모두 주어와 값이 함께 나오는 문단이 있음)에서 나왔다. 거기서 **빠진** 사슬 문항에서도 `5cx − 2r`이 남는가.

- A: 2Wiki 571문항에 `2`(2r·5c·5cx 기록은 건너뜀).
- B: MetaQA test와 dev에 `2`. 13.14의 보고서 `metaqa_summary.md`의 판정은 바뀌지 않는다.
- C0: `scripts/prepare_rejected.py`가 기존 `data_wiki18_trainkb`의 KB·질문·코퍼스로 같은 점검을 다시 해서, 빠진 문항을 `data_wiki18_trainkb_rej`에 만든다(wiki-18을 한 번 훑는다, CPU). 준비된 문항이 기존 데이터와 다르게 나오면(1% 초과) 아무것도 쓰지 않고 멈추고, C는 돌지 않는다.
- C: 빠진 문항을 갈래마다 150개(이전 실행이 건드리지 않은 것)까지, `2r`·`5cx` 먼저, 그다음 `2`. 기록은 `runs/<모델>-w18/trainkb_rejected/`.
- 보고서 `runs/scope_summary.md`: 0절이 "사슬 문항 중 몇 개가 준비 단계에서 빠졌나", 3절이 준비된 문항과 빠진 문항을 문항 수로 가중해 합친 값, 마지막 절이 13.20의 읽기.
- 약 7시간, 크레딧 12~14. 끊기면 같은 명령으로 이어 간다. `SC_PARTS=AB`처럼 일부만 돌릴 수 있다. 서버에서 `DRY=1`은 쓰지 않는다.

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; bash scripts/scope.sh'
```

### 한 번에 올리고 자리를 비울 때: `scripts/away.sh` (프롬프트 v5.17 그대로, 새 조건 없음)

세 Job을 차례로 돈다. 부분마다 스크립트·한도·로그·보고서가 따로 있고, 하나가 실패하거나 멈춰도 다음 것이 돈다. 끝난 에피소드는 건너뛰므로 끊기면 같은 명령으로 이어 간다.

| 부분 | 스크립트 | 무엇 | 어림 |
|---|---|---|---|
| S | `scripts/scope.sh` | 위 절 그대로(13.20) | 약 7시간 |
| T | `scripts/think.sh` | Qwen3 두 모델의 thinking을 **켜고** 571문항에 `2r`·`5cx`, 그다음 `2`(13.23 T) | 4~6시간(한도 9시간) |
| P | `scripts/public571.sh` | 공개 방법(Search-R1 루프·체크포인트, GoG, DoM, MIGRES)을 같은 571문항에(13.23 P) | 15~20시간(한도 23시간) |

- 순서는 `AW_PARTS`(기본 `STP`). `AW_PARTS=SP`면 thinking을 빼고, `AW_PARTS=P`면 그 부분만 돈다.
- **thinking 설정은 `scripts/env.sh`의 `THINK_*`**: `THINK_TEMPERATURE=0.6`, `THINK_TOP_P=0.95`, `THINK_TOP_K=20`(Qwen3 모델 카드의 thinking 모드 값. 그 모드에서는 greedy를 쓰지 말라고 적혀 있다), `THINK_MAX_TOKENS=4096`(호출 하나의 생각 + 답), `THINK_SEED=0`. T 부분에만 적용되고 다른 실행은 전부 지금까지처럼 thinking을 끈다(`NO_THINKING=1`). 모델은 `TH_MODELS`(기본 `"Qwen/Qwen3-14B Qwen/Qwen3-32B"`), 조건은 `TH_FIRST`(`2r,5cx`)·`TH_REST`(`2`).
- T의 기록은 `runs/<모델>-w18/trainkb_heldout_think/`(끈 기록 `trainkb_heldout`은 읽기만 한다). 생각은 출력에서 떼어 내고 대화에 남기지 않는다. 호출마다 한 줄이 `think_calls.jsonl`에 남는다(생각 길이, 잘렸는지, 토큰, 시간). 처음에 갈래당 2문항을 돌려 보고, 생각 블록이 있는 호출이 절반이 안 되거나 절반 넘게 생각 도중에 잘리면 그 부분만 멈춘다(그 기록은 `stopped_*`로 치워 둔다).
- P의 기록은 `runs/<모델>-w18/baselines_heldout/`, 체크포인트는 `runs/searchr1-ckpt/baselines_heldout/`. 방법의 코드는 `scripts/baselines.sh` 때와 같은 고정 커밋·같은 어댑터다. 모델마다 남은 시간의 제 몫만 쓰므로 뒤 모델이 굶지 않고, 못 돈 것은 같은 명령이 이어서 돈다. `P_RETRY_FAILED=1`이면 실행 오류로 남은 문항을 다시 돈다.
- 보고서: `runs/scope_summary.md`, `runs/think_summary.md`, `runs/public_summary.md`. Job 로그 맨 끝에 세 보고서의 판정 부분만 다시 모아 찍는다(`THE READINGS`). 그 부분을 보내면 된다.
- 전체 26~33시간, 크레딧 50~60 안팎. 서버에서 `DRY=1`은 쓰지 않는다(이 스크립트가 거절한다). Job이 도는 동안 `/root/kbgap`에서 `git pull` 하지 않는다.

```bash
bash -c 'set -eo pipefail; export HOME=/root; cd /root; command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git); [ -d kbgap/.git ] || git clone https://github.com/kjs1214/pilot_v2.git kbgap; cd kbgap; git pull -q --ff-only; bash scripts/away.sh'
```

보고서만 다시 찍기(GPU 불필요):

```bash
REPORT_ONLY=1 bash scripts/away.sh
```
