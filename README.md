# kbgap — 불완전한 KB를 보완하는 검색 에이전트 파일럿

KB에서 사실 하나가 빠졌을 때 **어떤 보완이 실제로 듣는가**를 재는 코드.
2WikiMultiHopQA로 KB(사실 표)와 문서 창고(위키 문단)를 만들고, KB에서 사실을 일부러 지운 뒤
같은 모델·같은 도구로 조건만 바꿔 비교한다. 학습 없음(프롬프트). 실행 방법은 [`RUNBOOK.md`](RUNBOOK.md).

## 무엇을 비교하나

질문은 2-hop 사슬 `X --r1--> D --r2--> Y`(답 Y). 예: "영화 X의 감독의 어머니는?"

| 빈칸 | 지우는 것 | 스키마(프롬프트의 관계 목록) |
|---|---|---|
| A 첫 고리 사실 | `(X, r1, D)` 한 줄 | `r1`이 남아 있음 |
| B 끝 고리 사실 | `(D, r2, Y)` 한 줄 | `r2`가 남아 있음 |
| C 관계 통째 | 관계 `r1`(과 역관계)을 KB 전체에서 | `r1`이 목록에서도 빠짐 |

| 조건 | 도구 | 지시 |
|---|---|---|
| `0` | KB 조회 (온전한 KB) | 거르기·상한 |
| `1` 그대로 | KB 조회 | KB로 답하기 |
| `2` 추가 검색만 | + 문단 검색 (BM25, 상위 5개) | KB로 안 되면 검색 |
| `2p` 빈칸 말하고 검색 | 위와 같음 | 검색 전에 `<missing>주어 \| 관계 \| ?</missing>` |
| `3` 보완하며 검색 | + `kb_add` (인용한 문단에 주어·값이 다 있어야 반영) | 찾은 사실을 KB에 써넣고 계속 |
| `3h` 힌트 | 위와 같음 | + 빠진 칸을 알려줌 |
| `G` 지어서 채우기 | KB 조회 + `kb_add` (검증·검색 없음) | 모델 지식으로 채워 넣고 계속 |

`1→2→2p→3→3h`는 한 칸에 한 가지만 바뀐다. 조건 3·3h의 `kb_add`는 인용 문단이 그 사실을 **말해야**
받아들여지고(두 이름이 함께 나오는 것만으로는 안 됨, `kbgap/judge.py`), R+ 문항도 원문이 지운 사실을 실제로
말하는 경우만 남긴다. 도구 호출은 에피소드당 최대 15번이고,
같은 검색이나 같은 문단 읽기를 반복하면 결과 대신 "이미 했다"는 안내가 돌아간다(횟수는 기록). 추가 축: 원문이 남아 있는가(`R+` / `R-`, `--rmodes`),
모델이 그 사실을 이미 아는가(`K+` / `K-`, 문맥 없이 세 가지 표현으로 물어 기록).

## 빠른 시작

```bash
bash scripts/setup_workspace.sh        # venv, 패키지, 데이터 준비, 배관 점검 (한 번만)
bash scripts/run_all.sh oracle         # GPU 없이 배관 점검 (SELFCHECK PASSED)
bash scripts/run_all.sh dev            # 0단계: 20문항 시운전 → 이행률과 대화 기록 확인, 프롬프트 고정
bash scripts/run_all.sh mini           # 1단계: 50문항 × A·B·C × 조건 1·2·3
bash scripts/run_all.sh pilot          # 2단계: 300문항 × A·B·C × 조건 6개
bash scripts/run_all.sh repeat         # 잡음 바닥
```

결과는 `runs/<모델>/pilot/summary.md`. 대화 기록은 `python scripts/show.py runs/<모델>/pilot --variant B --condition 3 --wrong`.

## 데이터 (`scripts/prepare.py`)

- 질문: 2Wiki dev 12,576개 중 2-hop 사슬 6,433개. A·B·C가 모두 만들어지는 질문은 R+ 4,412개.
- KB: dev + train 질문의 근거 triple 239,644개, 관계 34종 (`--kb-extra none`이면 dev만, 26,403개).
  train은 KB를 두껍게만 한다. 질문·문단·삭제 대상은 모두 dev.
- 문서 창고: dev 문단 54,957개 (제목 기준 중복 제거).
- 별칭표: KB 이름(위키데이터 라벨) ↔ 문단 제목(질문에 쓰인 표기). `kb_lookup`과 채점이 둘 다 받는다.
- 제외 사유와 건수: `data/variant_stats.json`.

## 요약 표 (`summary.md`)

| 절 | 내용 |
|---|---|
| 1 Selection | 거르기 통과 수, 문맥 없이 맞힌 비율, 모델이 이미 아는 사실의 비율 |
| 2 Compliance | 모델이 조건의 지시를 따랐는가 (형식, `<missing>`, `kb_add`) |
| 3 Accuracy | 빈칸 × R × K × 조건 |
| 4 Ladder | 이웃한 조건 사이의 짝 비교 (Δ, 95% CI, McNemar) |
| 5 Interaction | 단계 효과가 빈칸 종류 사이에서 다른가 (차이의 차이) |
| 5b | 같은 표를, 세 빈칸 모두 원문이 평범한 질의로 5위 안에 드는 질문에서만 (검색 난이도 차이 제거) |
| 6 Process | 원문을 봤는가, 보고도 틀렸는가, 빈칸을 맞게 짚었는가, 써넣은 값이 맞았는가, 빈칸이 아닌 칸에 (검증은 통과한) 사실을 써넣었는가 |
| 7 K vs popularity | "모델이 아는가"가 엔티티 인기도와 섞였는가 |
| 8 Retrievability | 빈칸 종류가 어려운 건지, 그 원문이 BM25로 찾기 어려운 건지 (원문의 평범한 질의 순위별 정답률) |
| 9 Noise floor | 같은 설정 두 번 사이의 불일치 (`repeat` 뒤) |

정답 판정: 정확 일치, 또는 정답이 답 안에 포함, 또는 같은 KB 엔티티의 다른 이름.
빈칸·써넣기 채점은 문자열 유사도를 쓰지 않고, 표기 차이와 미리 정한 바꿔 말하기 표로만 맞춘다.

## 알려진 한계

- KB가 얇다: 엔티티당 평균 1.24 triple, 첫 고리 주어의 74%는 그 한 줄뿐이라 지우면 조회 결과가 빈다.
  빈칸이 실제 KB보다 눈에 잘 띈다.
- 2Wiki는 템플릿 질문이고, KB는 이름이 키라 같은 이름의 다른 엔티티가 합쳐진다(제외 규칙으로 대부분 걸러짐).
- r1 = r2인 사슬은 C가 불가능해 빠진다. BM25는 어간 추출 없이 돈다. 정답 포함 판정은 관대하다.
- KB에 써넣은 것은 질문마다 초기화한다. 같은 사실을 쓰는 후속 질문에서의 재사용·오염은 아직 재지 않는다.

## 파일

```
kbgap/
  text.py       정규화, 날짜, EM/F1/포함 판정
  data.py       2Wiki 로드, 문단, KB triple(dev + train), 별칭
  kb.py         KB와 에피소드별 view (삭제, 관계 제거, 써넣기)
  retriever.py  BM25 검색(차단 목록), 문구 색인(원문 찾기)
  variants.py   A/B/C × R+/R- 인스턴스, 제외 사유, K 질문, 인기도
  prompts.py    조건 정의와 시스템 프롬프트
  agent.py      에이전트 루프(텍스트 프로토콜), 도구, 채점
  llm.py        OpenAI 호환 클라이언트 (vLLM)
  oracle.py     배관 점검용 스크립트 정책
scripts/
  setup_workspace.sh   한 번만: venv, 패키지, 데이터, 배관 점검
  run_all.sh           단계 실행 (oracle / dev / mini / pilot / repeat / report)
  env.sh, lib.sh       공통 설정, 모델 서버 띄우기·끄기
  prepare.py           데이터 산출물
  run_pilot.py         거르기 → 에피소드 (이어 돌리기)
  analyze.py           요약 표와 검정
  show.py              대화 기록 보기
  selfcheck.py         스크립트 정책 실행에 대한 단언
  mock_openai_server.py  GPU 없이 전체 흐름을 돌려 보는 가짜 모델 서버
```


## 두 단계 설계 (v4)

`kN kO kV kP kH kG`: 1단계에서 KB를 보완하고(답하기 금지), 2단계에서 KB만 보고 답한다. 자세한 건 RUNBOOK의
"두 단계 설계" 절. 요약은 `scripts/analyze_kb.py`, 밤새 돌리기는 `scripts/night_kb.sh`.


## Search-R1 환경 (v5)

`bash scripts/night_rq.sh` 하나로 위키 덤프(wiki-18)와 E5 색인을 받고, RQ1(`s0 s1 s2`)과 RQ2(`2 3` 대 `s0`, R+/R-)를
돌린 뒤 `summary_rq.md`를 만든다. 자세한 건 RUNBOOK의 마지막 절.
