"""
concepts.py
===========
README "개념 설명"에 쓰인 세 가지 질문을 이 프로젝트의 데이터로 직접 확인합니다.
모든 숫자는 실행 결과입니다.

  [1] IDF에 왜 로그를 쓰는가?
      로그 없는 IDF (1+N)/(1+df) 와 로그 IDF ln((1+N)/(1+df)) + 1 을 비교합니다.
      - 가중치 범위(최대/최소 비율)
      - 문서 벡터에서 단어 하나가 L2 노름을 차지하는 비율 (희귀어 독점 정도)
      - 검색 성능 (정답 쿼리 20개 P@5, 테스트→학습 문서 검색 P@5)

  [2] 코사인 유사도 vs 유클리드 거리
      - 정규화하지 않은 TF-IDF에서 유클리드 거리로 검색하면 무엇이 나오는가
      - L2 정규화한 벡터에서는 ||q − d||² = 2 − 2·cos(q, d) 이므로 두 지표의 순위가 같음을 확인

  [3] 다의어 쿼리 "사과" (과일 / Apple / 사과(謝過))
      - 현재 영어 전처리에 한국어를 넣으면 어떻게 되는가
      - 같은 문제를 영어 "apple"로 이 데이터셋에서 재현 (회사 Apple, 관용구, 뉴욕, 과일)

사용법:
    python concepts.py        (→ reports/concepts_log.txt)
"""

import re
from collections import Counter

import numpy as np

from classify import split_indices
from data import load_corpus
from data.queries import LABELED_QUERIES
from nlp.preprocess import make_snippet, preprocess
from nlp.search import SearchEngine
from nlp.similarity import cosine_similarity, cosine_similarity_matrix, top_k
from nlp.tfidf import TfidfVectorizer, normalize_rows
from report_log import ReportLog

log = ReportLog("concepts_log.txt")
K = 5


def reweight(vec, X_no_norm, new_idf):
    """norm=None으로 만든 tf·idf 행렬에서 idf를 new_idf로 바꾸고 L2 정규화합니다."""
    tf = X_no_norm / vec.idf_[None, :]
    return normalize_rows(tf * new_idf[None, :], "l2", inplace=True)


def query_p_at_k(corpus, vec, D, idf):
    ps = []
    for q, cat in LABELED_QUERIES:
        target = corpus.label_names.index(cat)
        qv = reweight(vec, vec.transform([preprocess(q)]), idf)[0]
        ps.append(np.mean(corpus.labels[top_k(cosine_similarity(qv, D), K)] == target))
    return float(np.mean(ps))


def max_term_share(X):
    """L2 정규화된 각 문서 벡터에서 가장 큰 단어 하나가 차지하는 비율 (w_max² / Σw² = w_max²)."""
    nonempty = np.any(X > 0, axis=1)
    return float(np.mean(np.max(X[nonempty] ** 2, axis=1)))


def section_log_idf(corpus):
    log("=" * 72)
    log("[1] IDF에 왜 로그를 쓰는가")
    log("=" * 72)
    vec = TfidfVectorizer(norm=None, min_df=3)
    X_raw = vec.fit_transform(corpus.tokens)
    n = vec.n_docs_
    ratio = (1.0 + n) / (1.0 + vec.df_)          # 로그 없는 IDF
    log_idf = vec.idf_                            # ln(ratio) + 1
    log(f"문서 N = {n}, 어휘 {len(vec.vocab_)}개, df 범위 {int(vec.df_.min())} ~ {int(vec.df_.max())}")
    log()
    log(f"{'단어':<12s} {'df':>5s} {'(1+N)/(1+df)':>14s} {'ln(...)+1':>10s}")
    for w in ["people", "space", "shuttle", "launch", "orbit", "stephanopoulos"]:
        j = vec.vocabulary_[w]
        log(f"{w:<12s} {int(vec.df_[j]):>5d} {ratio[j]:>14.1f} {log_idf[j]:>10.3f}")
    j_min, j_max = int(np.argmax(vec.df_)), int(np.argmin(vec.df_))
    log(f"가장 흔한 단어 '{vec.vocab_[j_min]}'(df={int(vec.df_[j_min])}) 대비 가장 드문 단어의 가중치 배율: "
        f"로그 없음 {ratio.max() / ratio.min():.0f}배, 로그 {log_idf.max() / log_idf.min():.1f}배")
    log()

    X_log = reweight(vec, X_raw, log_idf)
    X_lin = reweight(vec, X_raw, ratio)
    log("문서 벡터(L2 정규화)에서 가장 큰 단어 하나가 차지하는 노름 비율 (평균):")
    log(f"  로그 IDF   : {max_term_share(X_log):.3f}")
    log(f"  로그 없음  : {max_term_share(X_lin):.3f}")
    log()

    # 검색 성능
    log("검색 성능 (TF=raw, L2 정규화, 코사인):")
    log(f"{'IDF':<12s} {'쿼리 20개 P@5':>14s} {'문서→문서 P@5':>14s}")
    train_idx, test_idx = split_indices(corpus.labels, 42)
    vec_tr = TfidfVectorizer(norm=None, min_df=3)
    D_tr_raw = vec_tr.fit_transform([corpus.tokens[i] for i in train_idx])
    Q_raw = vec_tr.transform([corpus.tokens[i] for i in test_idx])
    ratio_tr = (1.0 + vec_tr.n_docs_) / (1.0 + vec_tr.df_)
    y_tr, y_te = corpus.labels[train_idx], corpus.labels[test_idx]
    for name, idf, idf_tr in [("ln(...)+1", log_idf, vec_tr.idf_), ("로그 없음", ratio, ratio_tr)]:
        D = reweight(vec, X_raw, idf)
        qp = query_p_at_k(corpus, vec, D, idf)
        S = cosine_similarity_matrix(reweight(vec_tr, Q_raw, idf_tr), reweight(vec_tr, D_tr_raw, idf_tr))
        dp = float(np.mean([np.mean(y_tr[top_k(S[i], K)] == y_te[i]) for i in range(len(test_idx))]))
        log(f"{name:<12s} {qp:>14.3f} {dp:>14.4f}")
    log()

    # 희귀어 독점 사례: 로그 없는 IDF에서 쿼리 벡터를 단어 하나가 차지하는 예
    q = "space shuttle launch stephanopoulos"
    qtok = preprocess(q)
    qr = vec.transform([qtok])
    log(f'쿼리 "{q}"의 단어별 가중치 (L2 정규화 후):')
    for name, idf in [("ln(...)+1", log_idf), ("로그 없음", ratio)]:
        qv = reweight(vec, qr, idf)[0]
        log(f"  {name:<10s}: " + ", ".join(f"{w}={qv[vec.vocabulary_[w]]:.3f}" for w in qtok))
    log()


def section_euclidean(corpus):
    log("=" * 72)
    log("[2] 코사인 유사도 vs 유클리드 거리")
    log("=" * 72)
    vec = TfidfVectorizer(norm=None, min_df=3)
    X_raw = vec.fit_transform(corpus.tokens)
    X_l2 = normalize_rows(X_raw.copy(), "l2")
    doc_len = np.array([len(t) for t in corpus.tokens])

    # min_df 필터 후 어휘 내 단어가 하나도 없는 문서는 0 벡터입니다. 0 벡터와 쿼리의 거리는 ||q||로
    # 작기 때문에 유클리드 순위에서 항상 위로 올라옵니다. 단위 벡터가 아니므로 항등식에서도 빠집니다.
    # 아래 유클리드 비교에서는 이 문서들을 제외해 "길이" 효과만 보이도록 합니다.
    empty = ~np.any(X_raw > 0, axis=1)

    def euclid_rank(qv, D):
        d2 = np.einsum("ij,ij->i", D, D) - 2 * D @ qv + qv @ qv   # ||d − q||²
        d2[empty] = np.inf
        return top_k(-d2, K)                                        # 거리가 작은 순

    rows = []
    for name, rank_fn, D in [
        ("코사인 (정규화 없는 벡터)", lambda qv, D: top_k(cosine_similarity(qv, D), K), X_raw),
        ("유클리드 (정규화 없는 벡터)", euclid_rank, X_raw),
        ("유클리드 (L2 정규화 벡터)", euclid_rank, X_l2),
    ]:
        ps, lens, shared = [], [], []
        for q, cat in LABELED_QUERIES:
            target = corpus.label_names.index(cat)
            qv = vec.transform([preprocess(q)])[0]
            if D is X_l2:
                qv = qv / np.linalg.norm(qv)
            top = rank_fn(qv, D)
            ps.append(np.mean(corpus.labels[top] == target))
            lens.append(doc_len[top].mean())
            shared.append(np.mean((D[top] @ qv) > 0))
        rows.append((name, np.mean(ps), np.mean(lens), np.mean(shared)))
    log("정답 쿼리 20개, 상위 5개 기준:")
    log(f"{'지표 (벡터)':<28s} {'P@5':>6s} {'평균 길이(토큰)':>14s} {'쿼리 단어 공유 비율':>18s}")
    for name, p, l, s in rows:
        log(f"{name:<28s} {p:>6.3f} {l:>14.1f} {s:>18.3f}")
    log(f"(참고: 전체 문서 평균 길이 {doc_len.mean():.1f}. 어휘 내 단어가 없어 0 벡터인 문서 {int(empty.sum())}개는 "
        f"유클리드 순위에서 제외. 포함하면 거리 = ||q||로 항상 1위권을 차지함)")
    log()

    q = "space shuttle launch"
    qv = vec.transform([preprocess(q)])[0]
    top = euclid_rank(qv, X_raw)
    log(f'정규화 없는 유클리드 거리로 "{q}" 검색한 상위 {K}개:')
    for r, d in enumerate(top, 1):
        dist = np.linalg.norm(X_raw[d] - qv)
        log(f"  {r}. 거리={dist:.3f} ||d||={np.linalg.norm(X_raw[d]):.3f} doc_id={d} "
            f"{corpus.label_names_ko[corpus.labels[d]]} 길이={doc_len[d]} \"{make_snippet(corpus.texts[d], 50)}\"")
    log()

    # 항등식 확인: 단위 벡터에서 ||q − d||² = 2 − 2 cos
    max_err, same_rank = 0.0, 0
    for q, _ in LABELED_QUERIES:
        qv = vec.transform([preprocess(q)])[0]
        qv = qv / np.linalg.norm(qv)
        cos = X_l2 @ qv
        d2 = np.sum((X_l2 - qv) ** 2, axis=1)
        d2[empty] = np.inf                       # 0 벡터는 단위 벡터가 아니므로 제외
        max_err = max(max_err, float(np.max(np.abs(d2[~empty] - (2 - 2 * cos[~empty])))))
        same_rank += np.array_equal(top_k(cos, 10), top_k(-d2, 10))
    log("L2 정규화 벡터에서 ||q − d||² = 2 − 2·cos(q, d) 확인:")
    log(f"  최대 오차 {max_err:.2e}, 상위 10개 순위가 같은 쿼리 {same_rank}/{len(LABELED_QUERIES)}")
    log()


def section_ambiguity(corpus):
    log("=" * 72)
    log('[3] 다의어 쿼리 "사과"')
    log("=" * 72)
    engine = SearchEngine(corpus.texts, tokens=corpus.tokens, min_df=3)
    for q in ["사과", "사과 맛있다", "애플 신제품 사과문"]:
        log(f'"{q}" → 토큰 {preprocess(q)}, 검색 결과 {len(engine.search(q))}개')
    log("→ 현재 전처리는 영문자 [a-z] 외의 문자를 모두 지우므로 한국어 쿼리는 빈 벡터가 됩니다.")
    log()

    ids = [i for i, t in enumerate(corpus.tokens) if "apple" in t]
    log(f'영어 "apple"이 들어간 문서 {len(ids)}개의 카테고리: '
        + ", ".join(f"{k} {v}" for k, v in Counter(corpus.label_names_ko[corpus.labels[i]] for i in ids).most_common()))
    log("그중 회사 Apple이 아닌 의미로 쓰인 예:")
    for doc_id, meaning in [(368, "관용구 'one bite at the apple' (한 번의 기회)"),
                            (2906, "'the Big Apple' (뉴욕시)"),
                            (3432, "'apple pie' (과일·음식)"),
                            (3029, "'Apple Award' (교사상 이름)")]:
        m = re.search(r".{0,35}[Aa]pple.{0,35}", " ".join(corpus.texts[doc_id].split()))
        log(f"  doc_id={doc_id} {corpus.label_names_ko[corpus.labels[doc_id]]}: \"{m.group(0).strip()}\" → {meaning}")
    log()
    for q in ["apple", "apple pie", "apple macintosh"]:
        res = engine.search(q, topk=K)
        log(f'"{q}" 검색 상위 {K}개 카테고리: ' + ", ".join(
            f"{corpus.label_names_ko[corpus.labels[d]]}(doc {d}, {s:.2f})" for s, d, _ in res))
    log("→ 'apple' 하나로는 어떤 의미인지 알 수 없어 문서 수가 많은 '회사 Apple' 의미가 결과를 차지합니다.")
    log("  'pie'를 붙이면 과일 의미 문서(doc 3432)가 2위로 올라오지만, 1위는 여전히 'apple' 가중치가 큰")
    log("  회사 Apple 문서입니다. 문맥 단어 하나가 도움은 되지만, BoW는 'apple pie'를 하나의 의미 단위로 보지 못합니다.")


def main():
    corpus = load_corpus()
    section_log_idf(corpus)
    section_euclidean(corpus)
    section_ambiguity(corpus)
    log.save()


if __name__ == "__main__":
    main()
