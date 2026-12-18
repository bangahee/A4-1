"""
verify_tfidf.py
===============
NumPy로 직접 구현한 TF-IDF(nlp/tfidf.py)가 scikit-learn TfidfVectorizer와 같은
값을 내는지 검증합니다. 허용 오차: 원소별 절대 오차 1e-6 이내.

공정한 비교를 위한 장치 (검증 재현성)
  * 같은 입력: sklearn에도 "이미 전처리된 토큰 리스트"를 그대로 넣습니다.
    analyzer=identity 로 지정하면 sklearn 내부의 소문자화·정규식 토큰화가 꺼집니다.
    (그렇지 않으면 토큰화 차이 때문에 어휘가 달라져 비교 자체가 무의미해집니다.)
  * 같은 어휘: sklearn이 min_df로 "스스로" 만든 어휘와 직접 구현 어휘가 같은지
    먼저 확인합니다 (둘 다 알파벳순 정렬).
  * 같은 수식 설정: sublinear_tf, smooth_idf, norm 을 직접 구현의 설정과 맞춥니다.

검증 항목
  [1] 기본 설정 (미션 제출용): smooth_idf=True, sublinear_tf=False, norm='l2', min_df=3
  [2] 다른 설정 조합 5가지: sublinear_tf / smooth_idf=False / norm='l1' / norm=None / binary
  [2b] double TF: sklearn에는 이 옵션이 없어서, sklearn CountVectorizer가 센 빈도 행렬에
       double 식(0.5 + 0.5 · tf / 문서 내 최대 tf)을 희소 행렬 그대로 따로 적용한 뒤
       sklearn TfidfTransformer로 IDF·정규화를 계산해 비교합니다.
  [3] 학습-적용 분리: 학습 문서로 fit → 처음 보는 문서 transform (분류 실험과 같은 방식)

사용법:
    python verify_tfidf.py        (결과는 reports/tfidf_verification_log.txt 에 저장)
"""

import time

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.feature_extraction.text import TfidfVectorizer as SkTfidfVectorizer

from data import load_corpus
from nlp.tfidf import TfidfVectorizer
from report_log import ReportLog

TOLERANCE = 1e-6
MIN_DF = 3
log = ReportLog("tfidf_verification_log.txt")


def identity(tokens):
    return tokens


def sklearn_vectorizer(tf_mode, smooth_idf, norm, min_df):
    return SkTfidfVectorizer(analyzer=identity, lowercase=False,
                             sublinear_tf=(tf_mode == "log"), binary=(tf_mode == "binary"),
                             smooth_idf=smooth_idf, norm=norm, use_idf=True,
                             min_df=min_df, dtype=np.float64)


def sklearn_double_tf(tokens):
    """sklearn 쪽 double TF-IDF: CountVectorizer 빈도 → double 식 → TfidfTransformer."""
    cv = CountVectorizer(analyzer=identity, lowercase=False, min_df=MIN_DF, dtype=np.float64)
    C = cv.fit_transform(tokens).tocsr()
    row_max = C.max(axis=1).toarray().ravel()
    D = C.copy()
    rows = np.repeat(np.arange(C.shape[0]), np.diff(C.indptr))
    D.data = 0.5 + 0.5 * C.data / row_max[rows]
    X = TfidfTransformer(smooth_idf=True, norm="l2", sublinear_tf=False).fit_transform(D)
    return cv.get_feature_names_out(), X.toarray()


def compare_double(tokens):
    """double TF는 sklearn에 옵션이 없어 별도 경로로 비교합니다. PASS 여부를 반환."""
    mine = TfidfVectorizer(tf_mode="double", smooth_idf=True, norm="l2", min_df=MIN_DF)
    X_mine = mine.fit_transform(tokens)
    vocab_sk, X_sk = sklearn_double_tf(tokens)
    vocab_same = list(mine.vocab_) == list(vocab_sk)
    max_err = float(np.max(np.abs(X_mine - X_sk))) if vocab_same and X_mine.shape == X_sk.shape else float("nan")
    passed = vocab_same and max_err <= TOLERANCE
    log("[double TF (TF = 0.5 + 0.5 · tf / 문서 내 최대 tf)]")
    log("  - sklearn 경로: CountVectorizer(analyzer=identity, min_df=3) 빈도 행렬 → 0이 아닌 칸에 double 식 적용")
    log("    → TfidfTransformer(smooth_idf=True, norm='l2'). sklearn TfidfVectorizer에는 double 옵션이 없기 때문")
    log(f"  - 직접 구현 설정: tf_mode='double', smooth_idf=True, norm='l2', min_df={MIN_DF}")
    log(f"  - TF-IDF 행렬 shape: 직접 구현 {X_mine.shape} / sklearn {X_sk.shape}")
    log(f"  - 어휘 일치: {vocab_same}   최대 오차: {max_err:.2e}")
    log(f"  - 결과: {'PASS' if passed else 'FAIL'} (허용 오차 {TOLERANCE:g} 이내)")
    log()
    return passed


def compare(name, tf_mode, smooth_idf, norm, fit_tokens, transform_tokens=None):
    """직접 구현과 sklearn을 같은 설정으로 실행하고 오차를 기록합니다. PASS 여부를 반환."""
    transform_tokens = fit_tokens if transform_tokens is None else transform_tokens

    t0 = time.perf_counter()
    mine = TfidfVectorizer(tf_mode=tf_mode, smooth_idf=smooth_idf, norm=norm, min_df=MIN_DF)
    mine.fit(fit_tokens)
    X_mine = mine.transform(transform_tokens)
    t_mine = time.perf_counter() - t0

    t0 = time.perf_counter()
    sk = sklearn_vectorizer(tf_mode, smooth_idf, norm, MIN_DF)
    sk.fit(fit_tokens)
    X_sk = sk.transform(transform_tokens).toarray()
    t_sk = time.perf_counter() - t0

    vocab_same = list(mine.vocab_) == list(sk.get_feature_names_out())
    idf_err = float(np.max(np.abs(mine.idf_ - sk.idf_))) if vocab_same else float("nan")
    shape_same = X_mine.shape == X_sk.shape
    if vocab_same and shape_same:
        diff = np.abs(X_mine - X_sk)
        max_err, mean_err = float(diff.max()), float(diff.mean())
    else:
        max_err = mean_err = float("nan")
    passed = vocab_same and shape_same and max_err <= TOLERANCE

    log(f"[{name}]")
    log(f"  - sklearn 설정: sublinear_tf={tf_mode == 'log'}, binary={tf_mode == 'binary'}, "
        f"smooth_idf={smooth_idf}, norm={norm!r}, min_df={MIN_DF}, analyzer=identity")
    log(f"  - 직접 구현 설정: tf_mode={tf_mode!r}, smooth_idf={smooth_idf}, norm={norm!r}, min_df={MIN_DF}")
    log(f"  - TF-IDF 행렬 shape: 직접 구현 {X_mine.shape} / sklearn {X_sk.shape}, "
        f"0이 아닌 원소 {np.count_nonzero(X_mine):,}개 ({np.count_nonzero(X_mine) / X_mine.size:.3%})")
    log(f"  - 어휘 일치: {vocab_same}   IDF 최대 오차: {idf_err:.2e}")
    log(f"  - 최대 오차: {max_err:.2e}")
    log(f"  - 평균 오차: {mean_err:.2e}")
    log(f"  - 소요 시간: 직접 구현 {t_mine:.2f}s / sklearn {t_sk:.2f}s")
    log(f"  - 결과: {'PASS' if passed else 'FAIL'} (허용 오차 {TOLERANCE:g} 이내)")
    log()
    return passed


def main():
    log("=== TF-IDF 구현 검증 결과 ===")
    corpus = load_corpus()
    s = corpus.stats
    log(f"데이터: 20 Newsgroups 4개 카테고리 {corpus.label_names}")
    log(f"문서 수: {s['n_raw']} → 결측치 제거 후 {s['n_docs']} "
        f"(빈 원문 {s['n_empty_raw']}개, 전처리 후 빈 문서 {s['n_empty_after_preprocess']}개 제거)")
    log(f"비교 방법: 같은 토큰 리스트를 두 구현에 입력 (sklearn analyzer=identity, lowercase=False)")
    log()

    results = []
    log("[1] 기본 설정 (검색·분류에서 사용하는 설정) ─────────────────────────────")
    results.append(compare("기본: raw TF + smooth IDF + L2", "raw", True, "l2", corpus.tokens))

    log("[2] 다른 설정 조합 ──────────────────────────────────────────────────────")
    for name, tf_mode, smooth, norm in [
        ("sublinear_tf=True (TF = 1 + ln tf)", "log", True, "l2"),
        ("smooth_idf=False (IDF = ln(N/df) + 1)", "raw", False, "l2"),
        ("norm='l1'", "raw", True, "l1"),
        ("norm=None (정규화 없음)", "raw", True, None),
        ("binary=True (TF = 1)", "binary", True, "l2"),
    ]:
        results.append(compare(name, tf_mode, smooth, norm, corpus.tokens))
    results.append(compare_double(corpus.tokens))

    log("[3] 학습-적용 분리: 무작위 80% 문서로 fit → 나머지 20% transform (시드 42) ──────────────")
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(corpus))
    cut = int(len(corpus) * 0.8)
    train = [corpus.tokens[i] for i in perm[:cut]]
    test = [corpus.tokens[i] for i in perm[cut:]]
    results.append(compare("fit(train) → transform(test)", "raw", True, "l2", train, test))

    n_pass = sum(results)
    log("=== 요약 ===")
    log(f"{n_pass}/{len(results)}개 설정 PASS (허용 오차 {TOLERANCE:g})")
    log("제출 기준 설정: smooth_idf=True, sublinear_tf=False, norm='l2' (sklearn 기본값과 동일), min_df=3")
    log.save()
    if n_pass != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
