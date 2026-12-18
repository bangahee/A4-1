# 원하는 내용이 들어있는 문서를 똑똑하게 찾아주는 검색기 (TF-IDF, NumPy 직접 구현)

뉴스그룹 게시물 3,607개를 대상으로 **전처리 → TF-IDF 벡터화 → 코사인 유사도 검색 → 문서 분류**의 전체 과정을 직접 구현한 프로젝트입니다. TF-IDF와 코사인 유사도는 **NumPy만으로** 구현했고, scikit-learn은 TF-IDF 결과 검증과 분류 모델 학습에만 사용했습니다. 이 과정에서 "단어의 출현 빈도만으로 문서의 의미를 파악할 수 있는가?"라는 질문에 실험으로 답하고, BoW(Bag of Words) 방식의 가능성과 한계를 확인합니다.

프로젝트는 **구현 → 검증 → 실험**의 3단계로 진행됩니다.

1. **구현**: 전처리 파이프라인, NumPy TF-IDF, 코사인 유사도 검색기, 분류 실험
2. **검증**: 직접 구현한 TF-IDF를 scikit-learn `TfidfVectorizer`와 원소별로 비교 (double TF 포함 8개 설정 모두 최대 오차 < 1e-15)
3. **실험**: 분류 성능과 오분류 원인 분석, BoW 한계 재현, 보너스(TF 변형·BM25·역색인)

## 결과 요약

| 검증 항목 | 기준 | 결과 |
|---|---|---|
| 데이터셋 (`data/newsgroups.py`) | 500개 이상 문서, 2개 이상 카테고리 | ✅ 문서 **3,607개**, 카테고리 **4개** (결측치 122개 제거) |
| TF-IDF 검증 (`verify_tfidf.py`) | sklearn과 오차 1e-6 이내 | ✅ 8/8 설정 PASS (double TF 포함), 기본 설정 최대 오차 **7.77e-16** |
| 문서 검색 (`main.py`) | 코사인 유사도 상위 5개 (점수, 문서 ID, 스니펫) | ✅ 실제 게시물 제목 쿼리 1,587개 **P@5 0.752**, 손으로 만든 쿼리 20개 P@5 0.940 |
| 문서 분류 (`classify.py`) | Logistic Regression, 8:2 분할, 정확도·F1·혼동 행렬 | ✅ 정확도 **0.9197**, F1(macro) **0.9198** |
| 오분류 분석 | 5개 이상, BoW 한계와 연결 | ✅ **8개** 분석 (`reports/EXPERIMENT_REPORT.md`) |
| 보너스 1: TF 변형 | raw / log / double 등 비교 | ✅ 4가지 비교, 분류는 거의 같음. 쿼리 20개에서는 log TF가 가장 좋았지만(0.970) 제목 쿼리 1,587개에서는 raw와 차이 없음 |
| 보너스 2: BM25 | NumPy 구현 + TF-IDF와 비교 | ✅ 제목 쿼리 1,587개 P@5 **0.775** (TF-IDF 0.752, 차이 +0.022, 95% 신뢰구간 [+0.015, +0.030]) |
| 보너스 3: 역색인 | 전체 스캔과 시간 복잡도 비교 | ✅ 결과 동일, 쿼리당 약 **390~650배** 빠름 |

## 설치 방법

Python 3.10 이상이 필요합니다. 단위 테스트 24개와 모든 실험 스크립트를 **Python 3.10.22**, 3.12, 3.14에서 실행해 확인했습니다. 3.10에서도 결과 수치가 같았습니다 (실행 시간과 반올림 크기 오차 하나만 다름, [`reports/python310_run_log.txt`](reports/python310_run_log.txt)).

```bash
git clone https://github.com/bangahee/A4-1.git
cd A4-1
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # numpy, scikit-learn, matplotlib, seaborn
```

데이터(20 Newsgroups, 약 14 MB)는 첫 실행 시 `datasets/` 폴더에 자동으로 내려받습니다.

## 실행 방법 (권장 순서)

```bash
# 0. 단위 테스트 (데이터 다운로드 없이 손으로 계산한 예제로 확인)
python -m unittest discover tests -v

# 1. 검증: 직접 구현 TF-IDF vs scikit-learn
python verify_tfidf.py

# 2. 검색 (안 A: CLI)
python main.py --query "space shuttle launch" --topk 5
python main.py --query "space shuttle launch" --explain     # 코사인 유사도 계산 과정 출력
python main.py --demo                                       # 예시 쿼리 6개 → reports/search_log.txt

# 3. 분류 실험 (혼동 행렬, 오분류 분석, 전처리 비교)
python classify.py

# 4. BoW 한계 재현, 개념 확인 실험 (로그 IDF, 코사인 vs 유클리드, 다의어)
python bow_limits.py
python concepts.py

# 4-1. 다른 데이터셋 적용, 100만 건 규모 추정·실측, 제목 쿼리 1,587개로 검색 평가
python portability.py
python scale_estimate.py
python eval_subject_queries.py

# 5. 보너스
python bonus_tf_variants.py
python bonus_bm25.py
python main.py --query "space shuttle launch" --method bm25
python bonus_inverted_index.py
```

노트북 CPU 기준 대략적인 실행 시간은 검색 1회 약 2초, 검증 약 3초, 분류 약 15초, TF 변형 약 10초, BM25 약 6초, 개념 확인 약 7초, 이식성 약 9초, 규모 추정·100만 실측 약 16초(메모리 약 3 GB 사용), 제목 쿼리 평가 약 70초, 역색인 약 2분(타이밍을 여러 번 반복 측정)입니다.

### 실행 예시 (안 A: CLI)

```
$ python main.py --query "space shuttle launch" --topk 5
[색인] 문서 3607개, 방식=tfidf, 어휘 11547개

=== 검색 결과 ===
Query: "space shuttle launch"
Top 5 결과:
1. [0.425] (doc_id=479, 우주) "COMMERCIAL SPACE NEWS/SPACE TECHNOLOGY INVESTOR NUMBER 22 This is number twenty-two in an..."
2. [0.402] (doc_id=212, 우주) "For an essay, I am writing about the space shuttle and a need for a better propulsion syst..."
3. [0.399] (doc_id=429, 우주) "Sorry for asking a question that's not entirely based on the technical aspects of space, b..."
4. [0.391] (doc_id=2661, 우주) "("like most good ideas,..." please, people!) _Five Weeks in a Balloon_. Not a good idea un..."
5. [0.390] (doc_id=2664, 우주) "I don't think a reboost exercise is analogous to a shuttle landing/launch in terms of stre..."
```

### 함수로 사용하기 (안 B)

```python
from main import search, build_engine

search("space shuttle launch")            # -> List[(score, doc_id, text_snippet)]
# [(0.4245..., 479, 'COMMERCIAL SPACE NEWS/SPACE TECHNOLOGY INVESTOR NUMBER 22 ...'), ...]

engine = build_engine()                   # 색인을 한 번만 만들고 여러 번 검색할 때
engine.search("nasa moon mission", topk=5)
engine.explain("nasa moon mission", doc_id=1350)   # 코사인 계산 과정
```

시그니처: `search(query: str, topk: int = 5, method: str = "tfidf") -> List[Tuple[float, int, str]]`

### 실행 결과물 (생성되는 파일)

| 스크립트 | 생성 파일 |
|---|---|
| `verify_tfidf.py` | `reports/tfidf_verification_log.txt` |
| `main.py --demo` | `reports/search_log.txt` (`--method bm25`이면 `reports/search_log_bm25.txt`) |
| `classify.py` | `reports/classification_log.txt`, `reports/misclassified_log.txt`, `figures/confusion_matrix.png` |
| `bow_limits.py` | `reports/bow_limits_log.txt` |
| `concepts.py` | `reports/concepts_log.txt` |
| `portability.py` | `reports/portability_log.txt` |
| `scale_estimate.py` | `reports/scale_estimate_log.txt` |
| `bonus_tf_variants.py` | `reports/bonus_tf_variants_log.txt`, `figures/bonus_tf_variants.png` |
| `bonus_bm25.py` | `reports/bonus_bm25_log.txt` |
| `bonus_inverted_index.py` | `reports/bonus_inverted_index_log.txt`, `figures/bonus_inverted_index.png` |

## 재현성 (Seed)

무작위성이 있는 곳은 Train/Test 분할, 로지스틱 회귀, 역색인 실험의 무작위 쿼리뿐이며, 모두 시드로 고정됩니다. 옵션을 생략하면 기본 시드 **42**를 사용하고, 이 README와 리포트의 모든 수치는 기본 시드로 얻은 결과입니다 (실행 시간 제외).

| 스크립트 | 기본 시드 | 시드 변경 예시 |
|---|---|---|
| `classify.py` | 42 | `python classify.py --seed 7` (정확도 0.9238, F1 0.9229) |
| `bonus_tf_variants.py` | 42 | `python bonus_tf_variants.py --seed 7` |
| `bonus_inverted_index.py` | 42 | `python bonus_inverted_index.py --seed 7` |
| `verify_tfidf.py` | 42 (80/20 분할 검증용) | — |

TF-IDF, 검색, BM25는 무작위성이 없어 항상 같은 결과를 냅니다. 동점 문서는 doc_id가 작은 쪽이 먼저 나오도록 정렬합니다 (`nlp/similarity.py`의 `top_k`).

## 프로젝트 구조

```
A4-1/
├── nlp/
│   ├── preprocess.py      # 정제, 토큰화, 불용어, 표기 통합(동의어), 스니펫 마스킹
│   ├── tfidf.py           # NumPy TF-IDF (TF 4종, smooth IDF, L1/L2 정규화, min_df)
│   ├── similarity.py      # 코사인 유사도, top-k
│   ├── search.py          # SearchEngine: search(query) -> [(score, doc_id, snippet)]
│   ├── bm25.py            # (보너스) BM25
│   └── inverted_index.py  # (보너스) 역색인
├── data/
│   ├── newsgroups.py      # 20 Newsgroups 로드, build_corpus(결측치 제거 + 전처리)
│   ├── custom.py          # 다른 데이터셋: load_csv(), check_dataset()
│   └── queries.py         # 검색 평가용 정답 쿼리 20개
├── tests/test_nlp.py      # 단위 테스트 24개
├── main.py                # 검색 CLI (안 A) + search() 함수 (안 B)
├── verify_tfidf.py        # TF-IDF 검증
├── classify.py            # 분류 실험
├── bow_limits.py          # BoW 한계 재현
├── concepts.py            # 개념 확인: 로그 IDF, 코사인 vs 유클리드, 다의어 쿼리
├── portability.py         # 다른 데이터셋(카테고리 조합, CSV, 한국어) 적용 실험
├── scale_estimate.py      # 100만 문서 규모의 메모리·검색 시간 추정 + 100만 문서 실측 (CSR·역색인)
├── eval_subject_queries.py # 게시물 제목 1,587개를 쿼리로 쓴 검색 평가 (TF-IDF vs BM25)
├── bonus_tf_variants.py   # 보너스 1
├── bonus_bm25.py          # 보너스 2
├── bonus_inverted_index.py # 보너스 3
├── plot_style.py          # 그래프 한글 폰트 설정
├── report_log.py          # 터미널 출력 + 로그 파일 저장
├── figures/               # 생성된 그래프
└── reports/               # 검증 리포트, 실험 리포트, 실행 로그
```

---

# 1. 구현 요약

## 1.1 데이터

| 항목 | 내용 |
|---|---|
| 데이터셋 | 20 Newsgroups (scikit-learn 내장 다운로더, 공개 데이터셋) |
| 카테고리 | `comp.graphics`(컴퓨터 그래픽스) 951, `rec.sport.baseball`(야구) 949, `sci.space`(우주) 954, `talk.politics.misc`(정치) 753 |
| 문서 수 | 원본 3,729개 → 빈 원문 105개, 전처리 후 빈 문서 17개 제거 → **3,607개** |
| 문서 길이 | 전처리 후 토큰 수 중앙값 35, 평균 93.8 (최대 5,394) |
| 개인정보 | `remove=('headers','footers','quotes')`로 작성자 이름·이메일이 있는 헤더·서명·인용 제거, 본문의 이메일·URL은 전처리에서 제거, 검색 결과 스니펫의 이메일·전화번호는 `[EMAIL]`/`[PHONE]`으로 가림 |

헤더를 제거한 데에는 이유가 하나 더 있습니다. 헤더에는 `Newsgroups: sci.space` 줄이 있어서, 남겨 두면 분류기가 본문이 아니라 정답이 적힌 줄을 보고 맞히게 됩니다(데이터 누수).

## 1.2 전처리 파이프라인과 설계 근거 (`nlp/preprocess.py`)

```
원문 ─▶ ① 정제 ─▶ ② 토큰화 ─▶ ③ 표기 통합 ─▶ ④ 불용어·길이 필터 ─▶ 토큰 리스트
"NASA's Space Shuttle launched in 1993!!"  →  ['nasa', 'space', 'shuttle', 'launched']
```

| 단계 | 처리 | 근거 |
|---|---|---|
| ① 소문자 변환 | `Space` → `space` | 대소문자가 다르다고 차원을 나누면 같은 단어의 빈도가 흩어짐. 정제만 빼면 정확도가 0.920 → 0.896 (아래 표) |
| ① URL·이메일 제거 | `http://...`, `a@b.edu` → 공백 | 글마다 다른 문자열이라 거의 모두 df=1인 잡음. 이메일은 개인정보 |
| ① 소유격·아포스트로피 | `nasa's` → `nasa`, `don't` → `dont` | 소유격을 남기면 `nasa`와 `nasas`가 다른 단어가 됨. `dont`는 불용어 목록에 있음 |
| ① 특수문자·숫자 제거 범위 | 영문자 `[a-z]`와 공백 외 모두 제거 | 숫자(연도, 전화번호, 타율)는 값이 매번 달라 단어로 재사용되지 않고 모든 카테고리에 나옴. 대가: `3d` 같은 단어도 사라짐 (리포트 1.3) |
| ② 토큰화 | 공백 기준 분할 | 영어는 띄어쓰기로 단어가 구분되므로 정제 후 공백 분할로 충분 (아래 한국어 비교 참고) |
| ③ 표기 통합 | `govt`/`gov` → `government`, `prez` → `president`, `pics` → `pictures` 등 14개 | **같은 단어의 축약·표기 변형만** 통합. `car`/`automobile` 같은 의미적 동의어는 사전으로 다 덮을 수 없다는 점 자체가 BoW의 한계이므로 일부러 통합하지 않음 |
| ④ 불용어 | 기능어 203개 + 데이터셋 공통어 55개 (중복 제외 257개) | 아래 설명 |
| ④ 길이 필터 | 2자 미만, 20자 초과 제거 | 한 글자 잔여물(`s`, `e`)과 uuencode 등 깨진 긴 문자열 제거 |

**불용어 설계.** 두 종류로 나눴습니다.

1. **영어 기능어** (a, the, is, of, not, would …): 문법적 역할만 하고 주제 정보가 없으며, 모든 문서에 자주 나와 노름(norm)만 키웁니다.
2. **이 데이터셋의 공통어** (think, know, get, one, article, writes …): 뉴스그룹 게시판 말투라서 네 카테고리 모두에 흔합니다. 주제어(space, game, image, government)는 넣지 않았습니다.

불용어를 제거하지 않으면 정확도가 0.920 → 0.896으로 떨어졌습니다. 대가도 있습니다. `not`이 사라져 "success"와 "not a success"가 같은 벡터가 됩니다(한계 절 참고). 이 프로젝트는 주제 분류가 목적이라 부정의 의미보다 잡음 제거가 중요하다고 판단했습니다.

**전처리 설정별 분류 성능** (같은 분할, 같은 모델, `classify.py`):

| 설정 | 어휘 수 | 정확도 | F1(macro) |
|---|---|---|---|
| **기본 파이프라인** | 10,167 | **0.9197** | **0.9198** |
| 불용어 제거 안 함 | 10,411 | 0.8961 | 0.8962 |
| 표기 통합 안 함 | 10,177 | 0.9197 | 0.9198 |
| 정제만 안 함 (공백 분할 + 불용어·길이 필터) | 15,750 | 0.8961 | 0.8967 |
| 정제·불용어 모두 안 함 (공백 분할만) | 16,214 | 0.8518 | 0.8524 |

정제와 불용어 제거는 **하나씩만 빼면 각각 2.4%p**, **둘 다 빼면 6.8%p** 떨어졌습니다. 정제하지 않으면 "The"처럼 대문자로 시작하는 불용어가 불용어 목록(소문자)과 일치하지 않아 걸러지지 않으므로, 두 단계는 서로를 돕습니다. 그래서 둘 다 뺐을 때의 손실이 하나씩 뺐을 때 손실의 합(4.8%p)보다 큽니다.

**언어별 토큰화 차이 (영어 vs 한국어).** 영어는 띄어쓰기 단위가 거의 단어이고 굴절(-s, -ed)이 적어서 공백 분할로도 충분합니다. 한국어는 교착어라서 "우주선이 / 우주선을 / 우주선은"처럼 명사에 조사가 붙은 어절이 띄어쓰기 단위입니다. 공백으로 자르면 같은 단어가 조사마다 다른 토큰이 되어 어휘가 폭증하고, 단어마다 빈도가 흩어져 TF-IDF가 약해집니다. 그래서 형태소 분석기(KoNLPy의 Okt, Mecab 등)로 "우주선 + 이"처럼 나눈 뒤 명사·동사 어간만 남기는 것이 권장됩니다. 위 표의 "정제만 안 함"은 영어에서 같은 현상을 재현한 것입니다. `Space`, `space`, `space.`, `space,`가 다른 토큰이 되어 어휘가 55% 늘고(10,167 → 15,750) 정확도가 2.4%p 떨어졌습니다.

## 1.3 TF-IDF 수식과 구현 (`nlp/tfidf.py`)

기호: N = 문서 수, tf(t,d) = 문서 d에서 단어 t의 출현 횟수, df(t) = 단어 t가 나온 문서 수

| 단계 | 수식 | 역할 |
|---|---|---|
| **TF** | tf(t,d) | 문서 **안에서** 많이 나온 단어일수록 그 문서의 주제와 관련이 큼 |
| **IDF** | idf(t) = ln((1 + N) / (1 + df(t))) + 1 | **여러 문서에** 흔한 단어일수록 문서를 구별하는 힘이 약함. 드문 단어에 큰 가중치 |
| **TF-IDF** | w(t,d) = tf(t,d) × idf(t) | "이 문서에는 자주 나오고, 다른 문서에는 드문 단어"가 큰 값 |
| **L2 정규화** | w_d ← w_d / ‖w_d‖₂ | 문서 길이의 영향을 제거. 정규화 후에는 내적 = 코사인 유사도 |

IDF의 `1 +`는 "모든 단어를 한 번씩 포함한 가상의 문서가 하나 더 있다"고 보는 평활화로, df=0일 때 0으로 나누는 일을 막습니다. 끝의 `+ 1`은 모든 문서에 나오는 단어도 가중치가 0이 되지 않게 합니다.

### 왜 IDF에 로그를 쓰는가

(1 + N) / (1 + df)는 "이 단어가 전체 문서 중 얼마나 드문가"를 나타내는 **비율**입니다. 이 비율을 그대로 가중치로 쓰면, 드문 단어 하나가 다른 단어를 모두 덮어 버립니다. 로그는 이 비율을 **압축**해서, 드문 단어일수록 가중치가 커지되 그 증가 속도는 완만하게 만듭니다. 비율이 2배가 될 때마다 가중치는 ln 2 ≈ 0.69씩만 늘어납니다. 정보 이론 관점에서 ln(N / df)는 "임의의 문서에서 그 단어를 봤을 때 얻는 놀라움(정보량, −log P)"으로 해석할 수도 있습니다.

`python concepts.py`로 이 데이터에서 직접 비교한 결과입니다 ([`reports/concepts_log.txt`](reports/concepts_log.txt)).

| 단어 | df | 로그 없음: (1+N)/(1+df) | 로그: ln(…) + 1 |
|---|---|---|---|
| people | 585 | 6.2 | 2.818 |
| space | 384 | 9.4 | 3.238 |
| shuttle | 142 | 25.2 | 4.228 |
| stephanopoulos | 6 | 515.4 | 7.245 |
| **가장 흔한 단어 대비 가장 드문 단어의 배율** | | **154배** | **2.8배** |

| 비교 항목 | 로그 IDF | 로그 없는 IDF |
|---|---|---|
| 문서 벡터에서 가장 큰 단어 하나가 차지하는 노름 비율 (평균) | 0.204 | 0.414 |
| 쿼리 "space shuttle launch stephanopoulos"의 단어별 가중치 | space 0.323, shuttle 0.422, launch 0.440, stephanopoulos 0.723 | space 0.018, shuttle 0.049, launch 0.059, **stephanopoulos 0.997** |
| 정답 쿼리 20개 P@5 | **0.940** | 0.920 |
| 문서→문서 검색 P@5 (테스트 722개) | **0.8072** | 0.6886 |

로그가 없으면 df=6인 사람 이름 하나가 쿼리 벡터의 거의 전부(0.997)를 차지해, 나머지 세 단어는 사실상 무시됩니다. 문서 벡터에서도 단어 하나가 노름의 41%를 차지하고(로그 IDF는 20%), 문서 전체를 쿼리로 쓰는 검색 정확도가 0.807 → 0.689로 크게 떨어집니다. 드문 단어(오타, 사람 이름, 한 번 나온 고유명사)는 주제를 대표하지 않는 경우가 많으므로, "드물다"는 정보는 쓰되 과하게 믿지 않는 것이 로그의 역할입니다.

**구현 과정.**

1. `fit`: 전체 토큰에서 어휘를 만들고 **알파벳순으로 정렬**(열 순서 고정) → 문서마다 서로 다른 단어 ID를 모아 `np.bincount`로 df 계산 → `min_df=3` 필터 → IDF 벡터 계산
2. `transform`: `np.add.at`으로 (문서 × 어휘) 빈도 행렬을 한 번에 채움 → TF 변형 적용 → `tf *= idf[None, :]` (브로드캐스팅) → 행별 L2 노름(`np.einsum`)으로 나눔
3. 단어 → 열 번호 매핑에만 파이썬 dict를 쓰고, 행렬 계산은 모두 NumPy 배열 연산입니다.
4. 행렬은 dense float64입니다. 어휘가 클수록 메모리가 커지므로(`min_df=1`이면 29,207단어, 0.84 GB), `min_df=3`(11,547단어, 0.33 GB)과 제자리(in-place) 연산으로 메모리를 줄였습니다.

## 1.4 검색 시스템 (`nlp/search.py`, `nlp/similarity.py`, `main.py`)

1. **색인**: 모든 문서를 TF-IDF 행렬 D (3,607 × 11,547)로 변환
2. **쿼리 벡터화**: 쿼리를 **문서와 같은 전처리 함수**로 토큰화하고, 문서에서 학습한 어휘·IDF로 벡터 q를 만듦. 어휘에 없는 단어는 버려짐(OOV)
3. **코사인 유사도** (NumPy 직접 구현):

   cos(q, d) = (q · d) / (‖q‖ × ‖d‖) = Σ q_t d_t / (√Σ q_t² × √Σ d_t²)

   ```python
   dots = doc_matrix @ query_vec                                   # 모든 문서와의 내적 (N,)
   q_norm = np.sqrt(query_vec @ query_vec)
   d_norms = np.sqrt(np.einsum("ij,ij->i", doc_matrix, doc_matrix))
   sims = dots / (q_norm * d_norms)                                # 노름 0이면 0으로 처리
   ```

   내적은 "같은 단어를 얼마나 무겁게 공유하는가"이고, 노름의 곱으로 나누면 벡터의 길이(문서 길이)가 아니라 방향(단어 구성 비율)만 비교하게 됩니다. TF-IDF 값은 0 이상이므로 결과는 0(공유 단어 없음) ~ 1(방향 동일)입니다.
4. **상위 5개**: `np.partition`으로 5번째 점수를 O(N)에 찾고 후보만 정렬. 유사도 0인 문서는 제외. `(점수, 문서 ID, 스니펫)` 반환

### 코사인 유사도 vs 유클리드 거리

유클리드 거리 ‖q − d‖는 두 벡터의 **끝점 사이 거리**라서 벡터의 **길이(크기)** 에 민감합니다. 정규화하지 않은 TF-IDF 벡터의 길이는 문서 길이에 따라 크게 달라지므로, 쿼리처럼 짧은 벡터와 가장 가까운 것은 "내용이 비슷한 문서"가 아니라 **"벡터가 작은 짧은 문서"** 가 됩니다. 코사인 유사도는 두 벡터의 **각도(방향)** 만 보므로 길이와 관계없이 단어 구성 비율을 비교합니다.

두 지표는 L2 정규화한 벡터(‖q‖ = ‖d‖ = 1)에서 정확히 연결됩니다.

  ‖q − d‖² = ‖q‖² + ‖d‖² − 2 q·d = 1 + 1 − 2 cos(q, d) = **2 − 2 cos(q, d)**

따라서 정규화한 벡터에서는 **유클리드 거리가 작은 순서 = 코사인 유사도가 큰 순서**로, 검색 순위가 완전히 같습니다. 이 프로젝트가 TF-IDF를 L2 정규화하는 이유 중 하나입니다.

`python concepts.py`로 확인한 결과 (정답 쿼리 20개, 상위 5개):

| 지표 (벡터) | P@5 | 상위 5개 평균 길이(토큰) | 쿼리 단어를 공유하는 결과 비율 |
|---|---|---|---|
| 코사인 (정규화 없는 벡터) | **0.940** | 289.6 | 1.000 |
| 유클리드 (정규화 없는 벡터) | 0.270 | **1.1** | 0.040 |
| 유클리드 (L2 정규화 벡터) | **0.940** | 289.6 | 1.000 |

* 정규화 없는 유클리드 거리로 "space shuttle launch"를 검색하면 상위 5개가 모두 **토큰 1개짜리 문서**입니다("Where can I find it ?", "I agree with you." 등). 쿼리 단어를 하나도 공유하지 않지만 벡터가 작아서 쿼리와 가깝습니다.
* L2 정규화 벡터에서는 20개 쿼리 모두 상위 10개 순위가 코사인과 같았고, ‖q − d‖²와 2 − 2cos의 차이는 최대 1.33e-15였습니다.
* 주의: min_df 필터 후 어휘 내 단어가 하나도 없는 문서 6개는 0 벡터라 정규화할 수 없습니다(단위 벡터가 아님). 이런 문서와 쿼리의 거리는 ‖q‖ = 1로, 2 − 2cos가 1보다 큰 문서(cos < 0.5)보다 가깝게 나옵니다. 그래서 유클리드 비교에서는 이 문서들을 제외했고, 코사인 검색기는 노름이 0인 문서의 유사도를 0으로 정의해 결과에서 뺍니다.

`python main.py --query "..." --explain`으로 실제 계산 과정을 볼 수 있습니다.

```
쿼리 토큰: ['space', 'shuttle', 'launch']
           launch |      shuttle |        space
  q:       0.6380 |       0.6114 |       0.4682
  d:       0.4737 |       0.0092 |       0.2493
  q·d 항: 0.3022 + 0.0056 + 0.1167 = 0.4246
||q|| = 1.0000,  ||d|| = 1.0000  (L2 정규화했으므로 둘 다 1)
cos(q, d) = (q·d) / (||q|| × ||d||) = 0.4246 / (1.0000 × 1.0000) = 0.4246
```

## 1.5 분류 시스템 (`classify.py`)

| 항목 | 설정 |
|---|---|
| 모델 | `LogisticRegression(max_iter=2000, C=1.0, random_state=42)` |
| 분할 | Train 2,885 / Test 722 (8:2), `stratify`(카테고리 비율 유지), `random_state=42` |
| 특성 | 직접 구현 TF-IDF (raw TF, smooth IDF, L2, `min_df=3`), 어휘 10,167개 |
| 데이터 누수 방지 | TF-IDF의 어휘와 IDF를 **학습 문서로만 fit**하고 테스트 문서는 transform만 함 |

테스트 문서까지 넣고 IDF를 계산하면 테스트 문서의 단어 분포가 학습에 새어 들어가 성능이 실제보다 좋게 나옵니다.

## 1.6 다른 데이터셋에 적용하기 (`data/custom.py`, `portability.py`)

검색기와 분류 실험은 **"문서 문자열 리스트 + 정수 레이블"** 만 받으므로, 데이터를 이 형태로 바꾸면 코드를 고치지 않고 다른 데이터에 쓸 수 있습니다. 20 Newsgroups 전용 코드는 `data/newsgroups.py`의 `load_corpus()` 하나뿐이고, 결측치 제거와 전처리는 데이터셋과 무관한 `build_corpus()`가 맡습니다.

```python
from data.custom import load_csv, check_dataset
from nlp.search import SearchEngine

corpus = load_csv("my_reviews.csv", text_col="review", label_col="label")   # 빈 텍스트·빈 레이블 자동 제거
for w in check_dataset(corpus):          # 데이터 조건 점검 (아래 표)
    print(w)
engine = SearchEngine(corpus.texts, tokens=corpus.tokens)
engine.search("battery life", topk=5)
```

**데이터 조건과 바꿔야 하는 부분**

| 조건 | 이 프로젝트의 기준 | 다른 데이터에서 확인할 것 / 바꿀 곳 |
|---|---|---|
| 형식 | 문서 1개 = 문자열 1개 + 레이블 1개 | CSV는 `load_csv(path, text_col, label_col)`, 그 밖에는 `build_corpus(texts, labels, label_names)` |
| 결측치 | 빈 텍스트, 빈 레이블, 전처리 후 토큰 0개인 문서 제거 | `build_corpus()`가 자동 처리하고 개수를 `corpus.stats`에 기록 |
| 규모 | 500개 이상 (미션 조건) | `check_dataset()`이 경고. dense 행렬 메모리는 문서 수 × 어휘 수에 비례 (3.4절) |
| 카테고리 | 2개 이상, 클래스당 10개 이상 | 8:2 stratify 분할에서 테스트에 클래스마다 문서가 남아야 함. 불균형이 3배를 넘으면 정확도 대신 macro F1을 봄 |
| 언어 | 영어 (공백 분할, `[a-z]`만 남김) | **`tokenizer`만 교체.** 한국어는 한글 범위를 남기고 형태소 분석기(KoNLPy Okt/Mecab)로 명사·어간 추출. `build_corpus(..., tokenizer=...)`, `SearchEngine(..., tokenizer=...)` |
| 불용어 | 영어 기능어 + 뉴스그룹 말투 | 도메인마다 다시 정함 (예: 리뷰 데이터의 "제품", "구매") |
| 어휘 필터 | `min_df=3` | 데이터가 작으면 1~2, 크면 더 크게 (메모리·잡음 조절) |
| 분할 | 8:2, `stratify`, 시드 42 | 시간 순서가 있는 데이터(뉴스, 리뷰)는 무작위 대신 과거→미래로 나누는 것이 현실적 |

**실제로 바꿔서 돌려 본 결과** (`python portability.py`, [`reports/portability_log.txt`](reports/portability_log.txt)). 모델·설정·시드는 모두 같고 데이터만 바꿨습니다.

| 데이터 | 문서 | 어휘 | 정확도 | F1(macro) | 문서→문서 P@5 |
|---|---|---|---|---|---|
| 기본 (그래픽스·야구·우주·정치) | 3,607 | 10,167 | 0.9197 | 0.9198 | 0.8072 |
| 다른 4개 주제 (자동차·의학·맥 하드웨어·종교) | 3,421 | 8,468 | 0.9051 | 0.9018 | 0.8018 |
| 가까운 2개 주제 (PC 하드웨어 vs 맥 하드웨어) | 1,890 | 3,607 | 0.8624 | 0.8624 | 0.7344 |
| 기본 데이터를 CSV로 저장 후 `load_csv()`로 다시 읽음 | 3,607 | — | 0.9197 | 0.9198 | — |

* 주제가 뚜렷한 다른 조합에서도 비슷한 성능(정확도 0.905)이 나왔습니다.
* 두 주제가 가까우면(둘 다 컴퓨터 하드웨어) 정확도가 0.862로 떨어집니다. "drive", "card", "memory" 같은 단어를 양쪽이 함께 쓰기 때문으로, BoW의 한계가 데이터에 따라 더 크게 드러나는 예입니다.
* CSV 경로는 토큰과 레이블이 원래 Corpus와 완전히 같았고, 일부러 넣은 빈 텍스트 1행과 빈 레이블 1행이 제거되었습니다.
* **언어가 다르면 tokenizer를 바꿔야 합니다.** 한국어 문장 6개를 영어 전처리에 넣으면 6개 모두 토큰이 0개가 되고, `check_dataset()`이 "전처리 후 빈 문서 100%" 경고를 냅니다. 한글을 남기고 공백으로만 자르면 "우주선이 / 우주선을 / 우주선은"이 서로 다른 토큰이 되어, 같은 주제인 두 문장의 코사인 유사도가 0입니다. 그래서 한국어에는 형태소 분석이 필요합니다.

---

# 2. 검증 / 실험 결과

## 2.1 TF-IDF 검증 로그

자세한 내용: [`reports/VERIFICATION_REPORT.md`](reports/VERIFICATION_REPORT.md), 원본 로그: [`reports/tfidf_verification_log.txt`](reports/tfidf_verification_log.txt)

```
=== TF-IDF 구현 검증 결과 ===
[기본: raw TF + smooth IDF + L2]
  - sklearn 설정: sublinear_tf=False, binary=False, smooth_idf=True, norm='l2', min_df=3, analyzer=identity
  - TF-IDF 행렬 shape: 직접 구현 (3607, 11547) / sklearn (3607, 11547)
  - 어휘 일치: True   IDF 최대 오차: 0.00e+00
  - 최대 오차: 7.77e-16
  - 평균 오차: 5.25e-20
  - 결과: PASS (허용 오차 1e-06 이내)
...
=== 요약 ===
8/8개 설정 PASS (허용 오차 1e-06)
```

**검증에 사용한 sklearn 설정 (기본):** `TfidfVectorizer(analyzer=identity, lowercase=False, smooth_idf=True, sublinear_tf=False, norm='l2', min_df=3, dtype=np.float64)`

* `analyzer=identity`: 두 구현에 **똑같이 전처리된 토큰 리스트**를 넣기 위해 sklearn 내부 토큰화를 끔
* 그 밖에 `sublinear_tf=True`, `smooth_idf=False`, `norm='l1'`, `norm=None`, `binary=True`, 그리고 학습 80%로 fit → 나머지 20% transform 조합도 모두 PASS
* **double TF**는 sklearn `TfidfVectorizer`에 옵션이 없어서, sklearn `CountVectorizer`가 센 빈도 행렬에 double 식(0.5 + 0.5·tf/최대 tf)을 적용한 뒤 sklearn `TfidfTransformer`로 IDF·L2 정규화를 계산해 비교했습니다 (최대 오차 2.22e-16, PASS)

## 2.2 분류 성능

| 지표 | 값 |
|---|---|
| 정확도 | **0.9197** |
| F1-Score (macro) | **0.9198** |

| 카테고리 | Precision | Recall | F1 |
|---|---|---|---|
| 컴퓨터 그래픽스 | 0.9119 | 0.9263 | 0.9191 |
| 야구 | 0.9462 | 0.9263 | 0.9362 |
| 우주 | 0.9053 | 0.9005 | 0.9029 |
| 정치 | 0.9150 | 0.9272 | 0.9211 |

## 2.3 혼동 행렬

![혼동 행렬](figures/confusion_matrix.png)

*왼쪽은 문서 수, 오른쪽은 실제 카테고리별 비율입니다. 재현: `python classify.py`*

가장 큰 오류는 **우주 → 컴퓨터 그래픽스(13개)** 입니다. 두 게시판 모두 "프로그램·파일·FTP를 찾는다"는 질문 글이 많아서, 질문 말투 단어(hi, looking, version)가 그래픽스 쪽 가중치를 갖게 되었습니다.

## 2.4 검색 결과

예시 쿼리 6개의 결과는 [`reports/search_log.txt`](reports/search_log.txt)에 있습니다. 정답 카테고리를 정해 둔 쿼리 20개(`data/queries.py`, 카테고리당 5개)의 평균 P@5는 0.940입니다 (상위 5개 중 정답 카테고리 문서의 비율).

쿼리 20개는 제가 직접 고른 것이라 규모가 작고 낙관적일 수 있어서, **게시물 제목(Subject 줄) 1,587개**를 쿼리로 써서 다시 평가했습니다 (`python eval_subject_queries.py`, [`reports/subject_query_eval_log.txt`](reports/subject_query_eval_log.txt)). 제목은 사람이 쓴 짧은 문장이고("Life on Mars.", "BGI Drivers for SVGA"), 정답 주제는 그 글이 올라온 게시판입니다. 같은 제목(Re: 제거)의 스레드 글은 결과에서 모두 제외했습니다.

| 방식 | P@5 [95% 신뢰구간] | P@10 |
|---|---|---|
| TF-IDF raw (제출 기본값) | **0.752** [0.738, 0.767] | 0.722 |
| TF-IDF log | 0.747 [0.731, 0.761] | 0.712 |
| BM25 (k1=1.5, b=0.75) | **0.775** [0.760, 0.789] | 0.738 |

* 실제 검색어에 가까운 쿼리에서는 P@5가 0.940이 아니라 **0.752**입니다. 제목은 평균 3.6토큰으로 짧고 모호하며, 31개(2.0%)는 어휘에 아는 단어가 하나도 없어 결과가 없습니다.
* 같은 쿼리로 짝지어 비교하면 BM25가 TF-IDF보다 **+0.022** [+0.015, +0.030] 높아, 차이가 우연이 아니라고 말할 수 있습니다. log TF는 raw와 차이가 없었습니다 (−0.006 [−0.011, +0.001]).
* 주제별 P@5는 정치가 가장 낮습니다 (TF-IDF 0.616 / BM25 0.664). 정치 제목은 일반 단어가 많기 때문입니다.

## 2.5 보너스 결과 요약

자세한 분석: [`reports/EXPERIMENT_REPORT.md`](reports/EXPERIMENT_REPORT.md) 4절

| 실험 | 결과 |
|---|---|
| **TF 변형** | 분류 F1은 0.9198 ~ 0.9214로 거의 같음. 쿼리 20개와 문서→문서 검색에서는 **log TF**가 가장 좋았지만 (P@5 0.970, 0.8125), 제목 쿼리 1,587개에서는 raw와 차이가 없었음 (0.747 vs 0.752). binary는 문서→문서 검색에서 가장 나쁨 (0.7845) |
| **BM25** | 쿼리 20개 P@5 1.000 / P@10 0.980 (TF-IDF 0.940 / 0.945), 제목 쿼리 1,587개 P@5 **0.775** (TF-IDF 0.752). TF 포화와 평균 대비 길이 정규화 덕분에 2토큰짜리 서명 문서나 3,258토큰짜리 뉴스레터가 상위에 오르는 문제가 줄어듦 |
| **역색인** | 520개 쿼리에서 전체 스캔과 결과 동일. 쿼리당 처리 원소 41,650,029개 → 평균 247개, 시간 약 19 ms → 약 0.03 ~ 0.05 ms |

![TF 변형 비교](figures/bonus_tf_variants.png)

![역색인 vs 전체 스캔](figures/bonus_inverted_index.png)

---

# 3. 한계와 개선 방향

## 3.1 BoW 한계 분석

`python bow_limits.py`로 실제 학습된 벡터화기·분류기에서 재현한 결과입니다 ([`reports/bow_limits_log.txt`](reports/bow_limits_log.txt)).

```
[문제 1: 어순 무시]
"the pitcher hit the batter" vs "the batter hit the pitcher"
  → 코사인 유사도 = 1.0000, 벡터 완전히 동일 (누가 누구를 맞혔는지 사라짐)

[문제 2: 부정어 소실]
"the shuttle launch was a success" vs "the shuttle launch was not a success"
  → 'not'이 불용어로 제거되어 코사인 유사도 = 1.0000

[문제 3: 동음이의어]
"disk space for files"              → 예측: 우주 (0.79)   ← 디스크 공간인데 우주로
"a vector space has a basis"        → 예측: 우주 (0.79)   ← 수학의 벡터 공간인데 우주로
"his sales pitch was rejected"      → 예측: 야구 (0.45)   ← 영업 제안인데 야구로
"the strike was called by the union"→ 예측: 야구 (0.30)   ← 노조 파업인데 야구로
  → 'space'의 우주 계수가 +5.08로 커서, 단어 하나가 의미와 관계없이 결과를 결정

[문제 4: 동의어]
"car" vs "automobile": 코사인 유사도 = 0.0000,  "picture" vs "image": 0.0000

[문제 5: 어휘 밖 단어(OOV)]
"covid vaccine smartphone" → 모든 단어가 어휘에 없음 → 쿼리 벡터 노름 0.0, 결과 없음
```

## 3.2 오분류 원인 분석

테스트 722개 중 58개 오분류. 모델이 가장 확신하며 틀린 8개를 분석했습니다 (전체 표: [`reports/EXPERIMENT_REPORT.md`](reports/EXPERIMENT_REPORT.md) 2.2절, 원본: [`reports/misclassified_log.txt`](reports/misclassified_log.txt)).

| # | 예측 / 실제 | 문서 | 원인 (BoW 한계) |
|---|---|---|---|
| 1 | 그래픽스 / 우주 | 천문 사진(GIF)이 있는 FTP 사이트 안내 | **주제 vs 형식 혼동.** ftp, images, files 같은 '파일 공유' 단어가 astronomy보다 많음. 무엇이 핵심 주제인지 구분하지 못함 |
| 3 | 그래픽스 / 우주 | 궤도 요소를 변환하는 코드 요청 | **요청 말투가 주제를 덮음.** orbit, earth가 있지만 convert, code, thanks의 합이 더 큼 |
| 4 | 그래픽스 / 야구 | "veru interested also … send me some info?" (토큰 5개) | **문맥이 문서 밖(스레드)에 있음.** 주제어 0개, 오타 'veru'는 OOV로 버려짐 |
| 5 | 야구 / 정치 | "SF 팬 중 야구 팬도 많지만 Red Sox 일정을 올리진 않는다" | **부정·가정 무시.** 야구 단어가 '반례'로 쓰였지만 존재만 셈 |
| 6 | 그래픽스 / 우주 | TDRS 수신국(White Sands Missile Range) 주소 문의 | **고유명사·구 분해.** tdrs는 OOV, 지명이 white / sands / missile / range로 쪼개짐 |
| 8 | 우주 / 그래픽스 | "3-space에서 4개의 점이 구를 정한다" | **동음이의어.** 수학의 공간(space)이 우주의 space와 같은 축. space 하나가 1.30을 더해 결정을 뒤집음 |

**공통 패턴**

* **짧은 문서에 오류가 몰립니다.** 토큰 10개 이하 문서의 오분류율은 **25.3%** (23/91), 나머지는 **5.5%** (35/631)입니다. 단어가 적으면 주제어가 없을 가능성이 크고, please·info 같은 일반 단어가 결정을 내리게 됩니다.
* **단어의 역할을 구분하지 못합니다.** 주제어와 말투 단어가 똑같이 "특성 하나"로 취급되어, 질문이 많은 그래픽스 게시판 쪽으로 질문 말투가 쏠립니다.
* **검색에서도 같은 한계가 보입니다.** "pitcher home run season"의 3위가 'home' 한 단어만 겹치는 2토큰짜리 서명("GO HEAVY OR GO HOME")입니다. L2 정규화 후 짧은 문서에서는 단어 하나의 가중치가 커지기 때문입니다 (BM25로 완화됨).

## 3.3 다의어 쿼리 "사과" — 과일, Apple, 사과(謝過)

한국어 쿼리 "사과"는 최소 세 가지 의미를 가집니다.

| 의미 | 예시 문장 | 함께 나올 법한 단어 |
|---|---|---|
| 과일 | "사과 한 박스 주문" | 과일, 재배, 농장, 수확, 맛 |
| 회사 Apple ("애플"과 혼용) | "사과 주가가 올랐다" (드문 번역 표기) | 아이폰, 맥, 주가, 신제품 |
| 사과(謝過, 잘못을 빎) | "대통령이 국민에게 사과했다" | 공식, 해명, 유감, 피해자 |

**현재 시스템에서 일어나는 일.**

1. **한국어가 아예 처리되지 않습니다.** 전처리가 영문자 `[a-z]` 외의 문자를 모두 지우므로 `preprocess("사과")`는 `[]`이고, 쿼리 벡터가 0이 되어 검색 결과가 0개입니다 (`python concepts.py`에서 확인). 한국어 문서를 다루려면 한글 범위(`가-힣`)를 남기고 형태소 분석기(KoNLPy의 Okt, Mecab 등)로 "사과를 → 사과 + 를", "사과했다 → 사과 + 하 + 었 + 다"처럼 나눠야 합니다.
2. **형태소 분석을 하더라도 BoW로는 세 의미가 같은 축 하나가 됩니다.** "사과"라는 토큰 하나에 차원이 하나뿐이므로, 과일 문서·회사 문서·사과문 문서가 모두 같은 단어를 공유하는 것으로 계산됩니다. 결과는 의미가 아니라 **그 단어가 많이 나오는 쪽**(데이터에 문서가 많은 의미)으로 쏠립니다.

**같은 문제를 이 데이터셋의 영어 "apple"로 재현했습니다.** "apple"이 들어간 문서 25개 중 19개는 컴퓨터 그래픽스(회사 Apple)이고, 나머지에는 관용구 "one bite at the apple"(한 번의 기회), "the Big Apple"(뉴욕), "apple pie"(음식), "Apple Award"(교사상)가 있습니다.

| 쿼리 | 상위 5개 결과 |
|---|---|
| `apple` | 5개 모두 컴퓨터 그래픽스(회사 Apple) |
| `apple pie` | 1위 회사 Apple 문서, **2위 "apple pie" 문서(doc 3432, 정치)**, 3~5위 회사 Apple |
| `apple macintosh` | 5개 모두 회사 Apple |

문맥 단어("pie")를 붙이면 원하는 의미의 문서가 올라오지만 1위가 되지는 못합니다. BoW는 "apple pie"를 하나의 의미 단위로 보지 않고, 'apple' 가중치가 큰 회사 문서와 'pie'만 겹치는 문서를 따로 더할 뿐이기 때문입니다.

**해결 방안.**

| 방법 | 내용 | 한계 |
|---|---|---|
| 쿼리 확장·되묻기 | 쿼리가 짧고 모호하면 "과일 사과 / 애플 / 사과문 중 무엇인가요?"를 묻거나, 의미별 대표 단어를 붙여 여러 번 검색 | 사용자 개입이 필요 |
| 결과 다양화 | 상위 결과를 의미(카테고리)별로 섞어 보여 주기 (분류기로 결과 문서의 카테고리를 예측해 그룹화) | 의미를 고르는 것은 여전히 사용자 몫 |
| 카테고리 필터 | 분류 모델로 쿼리의 카테고리를 예측하거나 사용자가 선택 (예: "경제" 탭에서는 애플) | 쿼리 한 단어로는 예측도 모호 |
| n-gram·고유명사 사전 | "사과 주가", "사과 농장", "공식 사과"를 하나의 특성으로 | 모든 조합을 미리 알 수 없음 |
| **문맥 임베딩** (KoBERT, KLUE-RoBERTa 등) | 같은 "사과"라도 주변 단어에 따라 다른 벡터. 문서도 문맥 벡터로 표현하므로 "사과 맛있다"는 과일 문서와, "사과 주가"는 기업 문서와 가까워짐 | 계산 비용이 크고, 한 단어짜리 쿼리는 여전히 모호 → 되묻기와 함께 사용 |
| 개인화·세션 문맥 | 직전에 아이폰을 검색했다면 애플 의미로 해석 | 개인정보 고려 필요 |

## 3.4 100만 건으로 확장하면 — 병목과 대응

현재 구현은 TF-IDF를 **dense 행렬**(문서 수 × 어휘 수, 모든 칸을 저장)로 만들고, 검색할 때 **모든 문서와 유사도를 계산**합니다. 3,607개에서는 문제가 없지만 100만 개에서는 그대로 쓸 수 없습니다. `python scale_estimate.py`로 두 가지를 했습니다 ([`reports/scale_estimate_log.txt`](reports/scale_estimate_log.txt)). ① 이 데이터에서 **단위 비용을 측정**하고 100만 개로 외삽했고, ② 실제 문서 3,607개를 복원 추출해 **100만 문서를 실제로 만들어** CSR 행렬과 역색인을 구축하고 검색 시간을 쟀습니다.

**측정한 단위 값 (3,607문서)**

| 항목 | 측정값 |
|---|---|
| 문서당 0이 아닌 TF-IDF 원소 | 평균 55.0개 (행렬의 0.477%만 0이 아님) |
| 어휘 증가 (Heaps 법칙 V = K·N^β) | min_df=1에서 β = 0.491 → 100만 문서 어휘 약 466,784개 (상한으로 사용) |
| 전처리 속도 | 약 21,700 문서/초 (단일 프로세스) |

**100만 문서: 추정과 실측**

| 항목 | 현재 (3,607개, 측정) | 100만 개 (외삽 추정) | 100만 개 (**실측**) | 판단 |
|---|---|---|---|---|
| dense TF-IDF 행렬 메모리 | 317.8 MB | **약 3.4 TB** | 만들 수 없음 (어휘 11,547개로도 86 GB 필요, 이 컴퓨터는 16 GB) | ❌ 한 대의 메모리에 불가능 |
| 희소 행렬(CSR) 메모리 | 2.3 MB | 약 637 MB | **637.9 MB** | ✅ 0이 아닌 값과 열 번호만 저장 |
| 쿼리당 검색: dense 전체 스캔 O(N·V) | 18.3 ms | **약 3.4분** | — | ❌ 실시간 불가 |
| 쿼리당 검색: 희소 행렬 스캔 O(nnz) | 0.24 ms | 약 67 ms | **75.9 ms** | △ 가능하지만 모든 문서를 훑음 |
| 쿼리당 검색: 역색인 | 0.06 ms (dict) | 약 16 ms (dict) | **2.1 ms** (NumPy posting 배열) | ✅ 쿼리 단어가 나온 문서만 훑음 |
| 색인 구축 | 전처리 0.17 s | 전처리 약 46 s | CSR 0.4 s + 역색인 6.7 s (전처리 제외) | ✅ 한 번만 하는 작업, 병렬화 가능 |

* 현재 데이터에서 세 검색 방식은 정답 쿼리 20개 모두 상위 5개가 같았고, 100만 문서 실측에서도 CSR 스캔과 역색인의 상위 5개 점수가 20개 쿼리 모두 같았습니다 (오차 1e-12).
* 실측의 한계: 같은 문서를 다시 뽑아 만든 100만 개라 어휘가 11,547개로 고정되고 중복 문서가 많습니다. CSR과 역색인의 비용은 어휘 크기가 아니라 0이 아닌 원소 수(nnz, 실측 5,508만 개 = 문서당 55.1개)와 쿼리 단어의 df 합(Σdf, 실측 84,976)에 비례하므로 이 실측은 유효하지만, 실제 100만 문서의 **어휘 증가**와 dense 행렬 크기(3.4 TB)는 Heaps 법칙 추정으로 남습니다.

**병목별 대응**

| 병목 | 원인 | 대응 |
|---|---|---|
| 메모리 | dense 행렬은 0인 칸(99.5%)까지 저장 | 희소 행렬(CSR) 또는 역색인으로 0이 아닌 값만 저장. 어휘를 `min_df`/`max_features`로 제한 |
| 검색 시간 | 모든 문서와 유사도 계산 | 역색인(보너스 3)으로 쿼리 단어가 있는 문서만 계산. 상위 k개는 힙(heap)으로 선택 |
| 아주 흔한 쿼리 단어 | df가 큰 단어는 posting list가 김 (예: "time"은 615개 → 100만 개에서는 약 17만 개로 추정) | posting list를 가중치 순으로 정렬해 앞부분만 보는 조기 종료(WAND 등), 불용어 처리 |
| 색인 구축 | 전처리·빈도 계산 | 문서마다 독립이므로 여러 프로세스·머신에 나누어 처리(MapReduce) |
| 실시간 갱신 | 문서가 추가되면 N과 df가 바뀌어 IDF가 낡음 | 새 문서는 posting list에 바로 추가하고, IDF와 정규화는 주기적으로 재계산. 검색엔진(Elasticsearch/Lucene)도 세그먼트 단위로 이렇게 처리 |
| 한 대의 한계 | 문서가 더 늘면 한 대의 메모리·CPU 부족 | 문서를 여러 서버로 나누는 샤딩 → 각 서버의 상위 k개를 모아 다시 정렬 |
| 의미 검색 | 임베딩(밀집 벡터)은 역색인을 쓸 수 없음 | 근사 최근접 이웃(ANN) 색인(HNSW, IVF) |

## 3.5 후속 학습 방향

| 한계 | 개선 방향 |
|---|---|
| 어순·구 (pitcher hit batter, White Sands) | **n-gram** 특성: bigram "home_run", "white_sands"를 하나의 특성으로 |
| 동의어 (car ↔ automobile) | **단어 임베딩** (Word2Vec, GloVe): 의미가 비슷한 단어가 가까운 벡터 |
| OOV·오타 (veru, tdrs) | **FastText**·서브워드 토큰화 (BPE, WordPiece): 단어 조각으로 처음 보는 단어도 표현 |
| 동음이의어·부정 (space, not, 사과) | **문맥 임베딩** (BERT 계열): 같은 단어도 문장에 따라 다른 벡터 (3.3절) |
| 짧은 문서·길이 편향 | **BM25** (제목 쿼리 1,587개에서 P@5 0.752 → 0.775 확인), 스레드 문맥 활용 |
| 대규모 검색 속도 | **역색인** + 희소 행렬 (보너스 3, 3.4절), 의미 검색은 근사 최근접 이웃(ANN) 색인 |

---

## 과제 목표 점검

| 목표 | 이 프로젝트에서 설명한 곳 |
|---|---|
| 토큰화의 목적과 언어별 처리 방식 차이 | 1.2절 "언어별 토큰화 차이", 전처리 설정별 성능 표 |
| TF, IDF, TF-IDF의 수식과 역할 | 1.3절 수식 표, `nlp/tfidf.py` 상단 설명 |
| IDF에 로그를 쓰는 이유 | 1.3절 "왜 IDF에 로그를 쓰는가" (로그 유무 비교 실험) |
| 코사인 유사도 = 내적 / 노름의 곱 | 1.4절, `main.py --explain` 계산 과정 |
| 정규화의 의미, 유클리드 거리와의 비교 | 1.4절 "코사인 유사도 vs 유클리드 거리" (‖q − d‖² = 2 − 2cos 확인) |
| TF-IDF 행렬의 차원 | 1.4절 (문서 수 × 어휘 수 = 3,607 × 11,547), 검증 로그의 shape |
| 다의어 쿼리("사과") 문제와 해결 방안 | 3.3절 (영어 "apple"로 재현) |
| 다른 데이터셋 적용 조건 | 1.6절 (데이터 조건 표, 다른 카테고리·CSV·한국어 실험) |
| 100만 건 규모의 병목과 대응 | 3.4절 (측정 기반 추정 + 100만 문서 실측) |
| BoW가 문맥·어순을 반영하지 못하는 구체적 사례 | 3.1절 (`bow_limits.py` 실행 결과), 3.2절 오분류 사례 |
| 전처리 기준(불용어, 특수문자 범위) 설계 근거 | 1.2절 표와 불용어 설계 설명 |

## 데이터 준비 체크리스트

- [x] 500개 이상 문서 확보 (3,607개)
- [x] 2개 이상 카테고리 포함 (4개)
- [x] Train/Test 분리 가능 (8:2, stratify)
- [x] 결측치 제거 완료 (빈 원문 105개, 전처리 후 빈 문서 17개)
- [x] 개인정보 미포함 확인 (헤더·서명·인용 제거, 이메일·URL 제거, 스니펫 마스킹)
- [x] 라이선스/저작권 확인: 20 Newsgroups는 1990년대 Usenet 공개 게시물을 모은 연구용 말뭉치로, 별도의 라이선스 파일은 없지만 scikit-learn 등에서 연구·교육용 벤치마크로 널리 배포·사용됩니다. 원문은 저장소에 재배포하지 않고 다운로드 코드만 포함합니다.

## 준수한 제약 사항

* TF-IDF와 코사인 유사도의 핵심 로직은 **NumPy만** 사용했습니다 (`nlp/tfidf.py`, `nlp/similarity.py`). BM25와 역색인도 NumPy로 구현했습니다.
* scikit-learn은 데이터 다운로드(`fetch_20newsgroups`), TF-IDF **검증**(`verify_tfidf.py`, 단위 테스트), **분류**(LogisticRegression, train_test_split, 평가 지표)에만 사용했습니다.
* 사용 라이브러리: NumPy, scikit-learn, Matplotlib, Seaborn (모두 허용 목록). 영어 데이터라 KoNLPy는 쓰지 않았고, 토큰화는 공백 기반이라 NLTK도 필요하지 않습니다.
* 그래프의 한글은 `plot_style.py`가 운영체제에 맞는 한글 폰트(macOS: AppleGothic, Windows: 맑은 고딕, Linux: 나눔고딕/Noto Sans CJK KR)를 자동으로 선택하여 표시합니다.
