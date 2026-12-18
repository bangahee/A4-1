"""
nlp/bm25.py
===========
(보너스) NumPy로 직접 구현한 Okapi BM25 검색기입니다.

    score(q, d) = Σ_{t ∈ q} IDF(t) · tf(t,d) · (k1 + 1) / ( tf(t,d) + k1 · (1 − b + b · |d| / avgdl) )

    IDF(t) = ln( (N − df(t) + 0.5) / (df(t) + 0.5) + 1 )      (Lucene/Elasticsearch 방식, 항상 > 0)

TF-IDF와 다른 점
  * TF 포화(saturation): tf가 커져도 점수는 k1 + 1 에 수렴합니다. 같은 단어를 20번
    반복해도 2번 쓴 것보다 크게 유리하지 않습니다 (TF-IDF raw는 선형으로 증가).
  * 문서 길이 정규화: |d| / avgdl 로 "평균보다 긴 문서"의 tf를 깎습니다. b=1이면
    완전 정규화, b=0이면 길이 무시. TF-IDF는 코사인(L2 정규화)으로 길이를 처리합니다.
  * 쿼리 쪽 가중치가 없습니다: 쿼리 단어마다 점수를 더하기만 하므로 점수 범위가
    0~1이 아니며, 다른 쿼리끼리 점수를 비교할 수 없습니다.

기본값 k1 = 1.5, b = 0.75 (널리 쓰이는 값)
"""

import numpy as np

from nlp.preprocess import make_snippet, preprocess
from nlp.similarity import top_k
from nlp.tfidf import term_count_matrix


class BM25:
    def __init__(self, tokens, k1=1.5, b=0.75, vocabulary=None):
        self.k1 = k1
        self.b = b
        if vocabulary is None:
            vocabulary = {t: j for j, t in enumerate(sorted({w for ts in tokens for w in ts}))}
        self.vocabulary_ = vocabulary
        tf = term_count_matrix(tokens, vocabulary)            # (N, V) 원시 빈도
        n_docs = tf.shape[0]
        doc_len = tf.sum(axis=1)                               # |d| (어휘 내 토큰 수)
        avgdl = doc_len.mean()
        df = np.count_nonzero(tf, axis=0).astype(np.float64)
        self.idf_ = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
        # 쿼리와 무관한 부분을 색인 시점에 미리 계산해 둔다:
        #   W[d, t] = IDF(t) · tf · (k1+1) / (tf + k1·(1 − b + b·|d|/avgdl))
        length_norm = k1 * (1.0 - b + b * doc_len / avgdl)     # (N,)
        denom = tf + length_norm[:, None]
        # b=1 이고 어휘 내 단어가 하나도 없는 문서(|d|=0)는 tf=0, 분모=0 → 0/0 방지
        denom[denom == 0] = 1.0
        tf *= (k1 + 1.0)
        tf /= denom
        tf *= self.idf_[None, :]
        self.weights = tf                                      # (N, V)
        self.doc_len = doc_len
        self.avgdl = avgdl

    def query_counts(self, query_tokens):
        """쿼리의 단어별 출현 횟수 벡터 (V,). 같은 단어가 쿼리에 두 번 나오면 두 번 더한다."""
        return term_count_matrix([query_tokens], self.vocabulary_)[0]

    def scores(self, query_tokens):
        return self.weights @ self.query_counts(query_tokens)


class BM25SearchEngine:
    """SearchEngine과 같은 인터페이스: search(query) -> List[(score, doc_id, snippet)]."""

    def __init__(self, texts, tokens=None, tokenizer=preprocess, k1=1.5, b=0.75, vocabulary=None):
        self.texts = list(texts)
        self.tokenizer = tokenizer
        self.tokens = tokens if tokens is not None else [tokenizer(t) for t in self.texts]
        self.model = BM25(self.tokens, k1=k1, b=b, vocabulary=vocabulary)

    def scores(self, query: str):
        return self.model.scores(self.tokenizer(query))

    def search(self, query: str, topk: int = 5):
        sims = self.scores(query)
        results = []
        for doc_id in top_k(sims, topk):
            if sims[doc_id] <= 0:
                break
            results.append((float(sims[doc_id]), int(doc_id), make_snippet(self.texts[doc_id])))
        return results
