# 원하는 내용이 들어있는 문서를 똑똑하게 찾아주는 검색기 (TF-IDF, NumPy 직접 구현)

뉴스그룹 게시물 3,607개를 대상으로 **전처리 → TF-IDF 벡터화 → 코사인 유사도 검색 → 문서 분류**의 전체 과정을 직접 구현한 프로젝트입니다. TF-IDF와 코사인 유사도는 **NumPy만으로** 구현했고, scikit-learn은 TF-IDF 결과 검증과 분류 모델 학습에만 사용했습니다. 이 과정에서 "단어의 출현 빈도만으로 문서의 의미를 파악할 수 있는가?"라는 질문에 실험으로 답하고, BoW(Bag of Words) 방식의 가능성과 한계를 확인합니다.

프로젝트는 **구현 → 검증 → 실험**의 3단계로 진행됩니다.

1. **구현**: 전처리 파이프라인, NumPy TF-IDF, 코사인 유사도 검색기, 분류 실험
2. **검증**: 직접 구현한 TF-IDF를 scikit-learn `TfidfVectorizer`와 원소별로 비교 (7개 설정 모두 최대 오차 < 1e-15)
3. **실험**: 분류 성능과 오분류 원인 분석, BoW 한계 재현, 보너스(TF 변형·BM25·역색인)

## 결과 요약

| 검증 항목 | 기준 | 결과 |
|---|---|---|
| 데이터셋 (`data/newsgroups.py`) | 500개 이상 문서, 2개 이상 카테고리 | ✅ 문서 **3,607개**, 카테고리 **4개** (결측치 122개 제거) |
| TF-IDF 검증 (`verify_tfidf.py`) | sklearn과 오차 1e-6 이내 | ✅ 7/7 설정 PASS, 기본 설정 최대 오차 **7.77e-16** |
| 문서 검색 (`main.py`) | 코사인 유사도 상위 5개 (점수, 문서 ID, 스니펫) | ✅ 정답 쿼리 20개 평균 **P@5 0.940** |
| 문서 분류 (`classify.py`) | Logistic Regression, 8:2 분할, 정확도·F1·혼동 행렬 | ✅ 정확도 **0.9197**, F1(macro) **0.9198** |
| 오분류 분석 | 5개 이상, BoW 한계와 연결 | ✅ **8개** 분석 (`reports/EXPERIMENT_REPORT.md`) |
| 보너스 1: TF 변형 | raw / log / double 등 비교 | ✅ 4가지 비교, 검색은 log TF가 가장 좋음 (P@5 0.970) |
| 보너스 2: BM25 | NumPy 구현 + TF-IDF와 비교 | ✅ P@5 **1.000** (TF-IDF 0.940) |
| 보너스 3: 역색인 | 전체 스캔과 시간 복잡도 비교 | ✅ 결과 동일, 쿼리당 약 **400~700배** 빠름 |

## 설치 방법

Python 3.10 이상이 필요합니다 (Python 3.14에서 실행 확인).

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

# 4. BoW 한계 재현
python bow_limits.py

# 5. 보너스
python bonus_tf_variants.py
python bonus_bm25.py
python main.py --query "space shuttle launch" --method bm25
python bonus_inverted_index.py
```

노트북 CPU 기준 대략적인 실행 시간은 검색 1회 약 2초, 검증 약 3초, 분류 약 15초, TF 변형 약 10초, BM25 약 6초, 역색인 약 2분(타이밍을 여러 번 반복 측정)입니다.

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
│   ├── newsgroups.py      # 데이터 로드, 결측치 제거, 전처리
│   └── queries.py         # 검색 평가용 정답 쿼리 20개
├── tests/test_nlp.py      # 단위 테스트 21개
├── main.py                # 검색 CLI (안 A) + search() 함수 (안 B)
├── verify_tfidf.py        # TF-IDF 검증
├── classify.py            # 분류 실험
├── bow_limits.py          # BoW 한계 재현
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
| ① 소문자 변환 | `Space` → `space` | 대소문자가 다르다고 차원을 나누면 같은 단어의 빈도가 흩어짐. 정제를 빼면 정확도가 0.920 → 0.852로 떨어짐 (아래 표) |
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
| 정제 없이 공백 분할만 | 16,214 | 0.8518 | 0.8524 |

**언어별 토큰화 차이 (영어 vs 한국어).** 영어는 띄어쓰기 단위가 거의 단어이고 굴절(-s, -ed)이 적어서 공백 분할로도 충분합니다. 한국어는 교착어라서 "우주선이 / 우주선을 / 우주선은"처럼 명사에 조사가 붙은 어절이 띄어쓰기 단위입니다. 공백으로 자르면 같은 단어가 조사마다 다른 토큰이 되어 어휘가 폭증하고, 단어마다 빈도가 흩어져 TF-IDF가 약해집니다. 그래서 형태소 분석기(KoNLPy의 Okt, Mecab 등)로 "우주선 + 이"처럼 나눈 뒤 명사·동사 어간만 남기는 것이 권장됩니다. 위 표의 "정제 없이 공백 분할만"은 영어에서 같은 현상을 재현한 것입니다. `Space`, `space`, `space.`, `space,`가 다른 토큰이 되어 어휘가 60% 늘고 정확도가 6.8%p 떨어졌습니다.

## 1.3 TF-IDF 수식과 구현 (`nlp/tfidf.py`)

기호: N = 문서 수, tf(t,d) = 문서 d에서 단어 t의 출현 횟수, df(t) = 단어 t가 나온 문서 수

| 단계 | 수식 | 역할 |
|---|---|---|
| **TF** | tf(t,d) | 문서 **안에서** 많이 나온 단어일수록 그 문서의 주제와 관련이 큼 |
| **IDF** | idf(t) = ln((1 + N) / (1 + df(t))) + 1 | **여러 문서에** 흔한 단어일수록 문서를 구별하는 힘이 약함. 드문 단어에 큰 가중치 |
| **TF-IDF** | w(t,d) = tf(t,d) × idf(t) | "이 문서에는 자주 나오고, 다른 문서에는 드문 단어"가 큰 값 |
| **L2 정규화** | w_d ← w_d / ‖w_d‖₂ | 문서 길이의 영향을 제거. 정규화 후에는 내적 = 코사인 유사도 |

IDF의 `1 +`는 "모든 단어를 한 번씩 포함한 가상의 문서가 하나 더 있다"고 보는 평활화로, df=0일 때 0으로 나누는 일을 막습니다. 끝의 `+ 1`은 모든 문서에 나오는 단어도 가중치가 0이 되지 않게 합니다.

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
7/7개 설정 PASS (허용 오차 1e-06)
```

**검증에 사용한 sklearn 설정 (기본):** `TfidfVectorizer(analyzer=identity, lowercase=False, smooth_idf=True, sublinear_tf=False, norm='l2', min_df=3, dtype=np.float64)`

* `analyzer=identity`: 두 구현에 **똑같이 전처리된 토큰 리스트**를 넣기 위해 sklearn 내부 토큰화를 끔
* 그 밖에 `sublinear_tf=True`, `smooth_idf=False`, `norm='l1'`, `norm=None`, `binary=True`, 그리고 학습 80%로 fit → 나머지 20% transform 조합도 모두 PASS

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

예시 쿼리 6개의 결과는 [`reports/search_log.txt`](reports/search_log.txt)에 있습니다. 정답 카테고리를 정해 둔 쿼리 20개(`data/queries.py`, 카테고리당 5개)의 평균 **P@5는 0.940**입니다 (상위 5개 중 정답 카테고리 문서의 비율).

## 2.5 보너스 결과 요약

자세한 분석: [`reports/EXPERIMENT_REPORT.md`](reports/EXPERIMENT_REPORT.md) 4절

| 실험 | 결과 |
|---|---|
| **TF 변형** | 분류 F1은 0.9198 ~ 0.9214로 거의 같음. 검색은 **log TF**가 가장 좋음 (쿼리 P@5 0.970, 문서→문서 P@5 0.8125). binary는 문서→문서 검색에서 가장 나쁨 (0.7845) |
| **BM25** | P@5 **1.000** / P@10 0.980 (TF-IDF 0.940 / 0.945). TF 포화와 평균 대비 길이 정규화 덕분에 2토큰짜리 서명 문서나 3,258토큰짜리 뉴스레터가 상위에 오르는 문제가 줄어듦 |
| **역색인** | 520개 쿼리에서 전체 스캔과 결과 동일. 쿼리당 처리 원소 41,650,029개 → 평균 247개, 시간 약 20 ms → 약 0.03 ms |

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

## 3.3 후속 학습 방향

| 한계 | 개선 방향 |
|---|---|
| 어순·구 (pitcher hit batter, White Sands) | **n-gram** 특성: bigram "home_run", "white_sands"를 하나의 특성으로 |
| 동의어 (car ↔ automobile) | **단어 임베딩** (Word2Vec, GloVe): 의미가 비슷한 단어가 가까운 벡터 |
| OOV·오타 (veru, tdrs) | **FastText**·서브워드 토큰화 (BPE, WordPiece): 단어 조각으로 처음 보는 단어도 표현 |
| 동음이의어·부정 (space, not) | **문맥 임베딩** (BERT 계열): 같은 단어도 문장에 따라 다른 벡터 |
| 짧은 문서·길이 편향 | **BM25** (보너스 2에서 P@5 0.940 → 1.000 확인), 스레드 문맥 활용 |
| 대규모 검색 속도 | **역색인** + 희소 행렬 (보너스 3), 의미 검색은 근사 최근접 이웃(ANN) 색인 |

---

## 과제 목표 점검

| 목표 | 이 프로젝트에서 설명한 곳 |
|---|---|
| 토큰화의 목적과 언어별 처리 방식 차이 | 1.2절 "언어별 토큰화 차이", 전처리 설정별 성능 표 |
| TF, IDF, TF-IDF의 수식과 역할 | 1.3절 수식 표, `nlp/tfidf.py` 상단 설명 |
| 코사인 유사도 = 내적 / 노름의 곱 | 1.4절, `main.py --explain` 계산 과정 |
| BoW가 문맥·어순을 반영하지 못하는 구체적 사례 | 3.1절 (`bow_limits.py` 실행 결과), 3.2절 오분류 사례 |
| 전처리 기준(불용어, 특수문자 범위) 설계 근거 | 1.2절 표와 불용어 설계 설명 |

## 데이터 준비 체크리스트

- [x] 500개 이상 문서 확보 (3,607개)
- [x] 2개 이상 카테고리 포함 (4개)
- [x] Train/Test 분리 가능 (8:2, stratify)
- [x] 결측치 제거 완료 (빈 원문 105개, 전처리 후 빈 문서 17개)
- [x] 개인정보 미포함 확인 (헤더·서명·인용 제거, 이메일·URL 제거, 스니펫 마스킹)
- [x] 라이선스/저작권 확인 완료 (20 Newsgroups 공개 연구용 데이터셋, 데이터 파일은 저장소에 포함하지 않음)

## 준수한 제약 사항

* TF-IDF와 코사인 유사도의 핵심 로직은 **NumPy만** 사용했습니다 (`nlp/tfidf.py`, `nlp/similarity.py`). BM25와 역색인도 NumPy로 구현했습니다.
* scikit-learn은 데이터 다운로드(`fetch_20newsgroups`), TF-IDF **검증**(`verify_tfidf.py`, 단위 테스트), **분류**(LogisticRegression, train_test_split, 평가 지표)에만 사용했습니다.
* 사용 라이브러리: NumPy, scikit-learn, Matplotlib, Seaborn (모두 허용 목록). 영어 데이터라 KoNLPy는 쓰지 않았고, 토큰화는 공백 기반이라 NLTK도 필요하지 않습니다.
* 그래프의 한글은 `plot_style.py`가 운영체제에 맞는 한글 폰트(macOS: AppleGothic, Windows: 맑은 고딕, Linux: 나눔고딕/Noto Sans CJK KR)를 자동으로 선택하여 표시합니다.
