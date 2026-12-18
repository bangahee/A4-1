# 검증 리포트 — TF-IDF 직접 구현 vs scikit-learn

## 목적

TF-IDF는 수식이 단순하지만 구현 세부(로그의 밑, IDF 평활화의 +1 위치, 정규화 순서, 어휘 정렬 순서)가 하나만 달라도 값이 조금씩 어긋납니다. 이렇게 어긋나도 검색과 분류는 "그럭저럭" 동작하므로 결과만 봐서는 버그를 알 수 없습니다. 그래서 NumPy로 직접 구현한 `nlp/tfidf.py`의 행렬을 사실상 표준인 scikit-learn `TfidfVectorizer`의 결과와 원소 하나하나 비교합니다.

## 재현 명령어

```bash
python verify_tfidf.py      # 결과는 reports/tfidf_verification_log.txt 에 저장
```

## 구현한 수식

| 단계 | 수식 | 대응하는 sklearn 설정 |
|---|---|---|
| TF (raw) | `tf(t,d)` = 문서 d에서 단어 t의 출현 횟수 | `sublinear_tf=False` (기본값) |
| TF (log) | `1 + ln tf(t,d)` (tf > 0일 때) | `sublinear_tf=True` |
| TF (binary) | `1` (tf > 0일 때) | `binary=True` |
| TF (double) | `0.5 + 0.5 · tf / (문서 내 최대 tf)` (tf > 0일 때) | 옵션 없음 → `CountVectorizer` + 같은 식 + `TfidfTransformer`로 비교 |
| IDF (smooth) | `ln((1 + N) / (1 + df(t))) + 1` | `smooth_idf=True` (기본값) |
| IDF (no smooth) | `ln(N / df(t)) + 1` | `smooth_idf=False` |
| TF-IDF | `w(t,d) = tf(t,d) × idf(t)` | — |
| 정규화 | 행마다 `w_d / ‖w_d‖₂` (또는 L1, 없음) | `norm='l2'` (기본값) / `'l1'` / `None` |

## 공정한 비교를 위한 장치

| 항목 | 방법 | 이유 |
|---|---|---|
| 같은 입력 | 두 구현 모두에 **이미 전처리된 토큰 리스트**를 넣고, sklearn은 `analyzer=identity`, `lowercase=False` | sklearn 자체 토큰화(정규식 `\b\w\w+\b`)를 쓰면 어휘부터 달라져 비교가 무의미해짐 |
| 같은 어휘 | sklearn에 어휘를 **주지 않고** 같은 `min_df=3`으로 스스로 만들게 한 뒤, 두 어휘 리스트가 같은지 먼저 확인 | 어휘(열 순서)가 같아야 원소별 비교가 가능. 둘 다 알파벳순 정렬 |
| 같은 설정 | `sublinear_tf`, `binary`, `smooth_idf`, `norm`을 직접 구현의 설정에 맞춤 | 미션 요구 사항 (검증 재현성) |
| 정밀도 | 둘 다 float64 (`dtype=np.float64`) | float32는 유효 숫자 약 7자리라 1e-6 허용 오차에 근접 |
| 지표 | 원소별 절대 오차의 최댓값·평균, IDF 벡터 최대 오차 | 허용 오차: 최대 오차 ≤ 1e-6 |

## 결과

데이터: 20 Newsgroups 4개 카테고리, 결측치 제거 후 3,607개 문서, `min_df=3` 어휘 11,547개.

| # | 설정 | 행렬 shape | 어휘 일치 | IDF 최대 오차 | 최대 오차 | 결과 |
|---|---|---|---|---|---|---|
| 1 | **기본 (제출 설정)**: `smooth_idf=True, sublinear_tf=False, norm='l2'` | (3607, 11547) | ✅ | 0.00e+00 | 7.77e-16 | ✅ PASS |
| 2 | `sublinear_tf=True` | (3607, 11547) | ✅ | 0.00e+00 | 2.64e-16 | ✅ PASS |
| 3 | `smooth_idf=False` | (3607, 11547) | ✅ | 0.00e+00 | 9.99e-16 | ✅ PASS |
| 4 | `norm='l1'` | (3607, 11547) | ✅ | 0.00e+00 | 1.25e-16 | ✅ PASS |
| 5 | `norm=None` | (3607, 11547) | ✅ | 0.00e+00 | 0.00e+00 | ✅ PASS |
| 6 | `binary=True` | (3607, 11547) | ✅ | 0.00e+00 | 2.22e-16 | ✅ PASS |
| 7 | double TF (아래 설명) | (3607, 11547) | ✅ | — | 2.22e-16 | ✅ PASS |
| 8 | 학습 80%로 fit → 처음 보는 20% transform | (722, 10192) | ✅ | 0.00e+00 | 2.50e-16 | ✅ PASS |

8개 설정 모두 최대 오차가 1e-15 이하로, 허용 오차 1e-6보다 10⁹배 이상 작습니다. 남은 오차는 float64의 반올림 오차(기계 엡실론 ≈ 2.2e-16) 수준이며, 덧셈 순서(예: L2 노름을 `einsum`으로 더하는지, sparse 행렬로 더하는지)가 달라서 생기는 차이입니다. `norm=None`이 정확히 0인 것은 나눗셈이 없어 두 구현의 연산 순서가 완전히 같기 때문입니다.

7번 double TF는 sklearn `TfidfVectorizer`에 해당 옵션이 없습니다. 그래서 sklearn `CountVectorizer(analyzer=identity, min_df=3)`가 센 빈도 행렬(희소 행렬)의 0이 아닌 칸에 double 식을 따로 적용하고, sklearn `TfidfTransformer(smooth_idf=True, norm='l2')`로 IDF와 정규화를 계산해 직접 구현(`tf_mode='double'`, dense 행렬)과 비교했습니다. 빈도 세기·IDF·정규화는 sklearn이, TF 식은 희소 행렬 위에서 따로 계산하므로 직접 구현과 계산 경로가 다릅니다.

8번 검증은 분류 실험(`classify.py`)과 같은 방식입니다. 테스트 문서에는 학습 어휘에 없는 단어가 있는데, 두 구현 모두 그 단어를 똑같이 무시하는지 확인합니다.

## 기본 설정을 고른 이유

| 설정 | 선택 | 이유 |
|---|---|---|
| `smooth_idf=True` | 사용 | 쿼리나 테스트 문서를 변환할 때 0으로 나누는 일을 원천적으로 막음. sklearn 기본값이라 다른 사람이 재현하기도 쉬움 |
| `sublinear_tf=False` | raw TF | 미션 예시와 같은 기본 설정. log TF는 쿼리 20개에서 조금 더 좋았지만, 제목 쿼리 1,587개에서는 raw와 차이가 없었음 (실험 리포트 1.4절) |
| `norm='l2'` | 사용 | L2 정규화를 하면 코사인 유사도가 곧 내적이 되고, 문서 길이의 영향이 사라짐 |
| `min_df=3` | 사용 | 문서 2개 이하에만 나오는 단어(오타, 사람 이름, 깨진 문자열)를 제거. 어휘가 29,207 → 11,547개(60% 감소)로 줄어 dense 행렬이 0.84 GB → 0.33 GB |

## 단위 테스트

`tests/test_nlp.py`에서 데이터셋 없이 손으로 계산할 수 있는 3문서 예제로 TF·IDF·정규화 값을 직접 확인하고, 같은 예제에서 sklearn과도 비교합니다 (`python -m unittest discover tests -v`, 24개 테스트 통과).
