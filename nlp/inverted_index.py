"""
nlp/inverted_index.py
=====================
(보너스) 역색인(Inverted Index): 단어 → [(문서 ID, 가중치), ...]

전체 스캔 검색
    모든 문서 N개와 쿼리의 유사도를 계산합니다. dense 행렬 곱 D @ q 는
    O(N × V) 연산입니다 (V = 어휘 크기). 쿼리 단어가 3개뿐이어도 나머지
    V − 3 개 차원의 0을 곱하고 더합니다.

역색인 검색
    쿼리 단어 t마다 그 단어가 나온 문서 목록(posting list)만 훑으며 점수를
    누적합니다 (term-at-a-time).
        score[d] += q_t · w(t, d)      for t in query, for (d, w) in postings[t]
    비용은 O(Σ_{t∈q} df(t)) 로, 쿼리 단어가 드물수록 훨씬 적습니다.
    (search_vector 기준. search_vector_numpy는 길이 N 배열을 쓰므로 O(N + Σdf))
    대부분의 단어는 df가 N보다 훨씬 작으므로(Zipf 법칙) 실제 검색 엔진이 이
    구조를 씁니다. 단, 마지막 상위 k개 선택은 후보 문서 수 C에 대해 O(C).

L2 정규화된 TF-IDF 가중치를 저장하면, 누적 점수 = q · d = 코사인 유사도이므로
전체 스캔과 "같은 결과"를 냅니다 (tests/test_nlp.py에서 확인).
"""

import numpy as np

from nlp.similarity import top_k


class InvertedIndex:
    def __init__(self, doc_matrix, vocab):
        """doc_matrix: (N, V) 가중치 행렬 (예: L2 정규화된 TF-IDF), vocab: 열 번호 → 단어."""
        doc_matrix = np.asarray(doc_matrix)
        self.n_docs = doc_matrix.shape[0]
        self.vocabulary_ = {t: j for j, t in enumerate(vocab)}
        # 열(단어)마다 0이 아닌 행(문서)을 모은다 → posting list
        self.postings = {}
        cols_major = doc_matrix.T                        # (V, N)
        for j, term in enumerate(vocab):
            doc_ids = np.flatnonzero(cols_major[j])
            if doc_ids.size:
                self.postings[term] = (doc_ids, cols_major[j, doc_ids].copy())

    def posting_lengths(self):
        return np.array([len(ids) for ids, _ in self.postings.values()])

    def search_vector(self, query_vec, vocab, topk=5):
        """쿼리 가중치 벡터(V,)로 검색. (score, doc_id) 리스트와 처리한 posting 수를 반환."""
        scores = {}
        touched = 0
        for j in np.flatnonzero(query_vec):
            entry = self.postings.get(vocab[j])
            if entry is None:
                continue
            doc_ids, weights = entry
            touched += len(doc_ids)
            q_t = query_vec[j]
            for d, w in zip(doc_ids.tolist(), weights.tolist()):
                scores[d] = scores.get(d, 0.0) + q_t * w
        if not scores:
            return [], touched
        cand = np.fromiter(scores.keys(), dtype=np.int64)
        vals = np.fromiter(scores.values(), dtype=np.float64)
        order = top_k(vals, topk)
        return [(float(vals[i]), int(cand[i])) for i in order], touched

    def search_vector_numpy(self, query_vec, vocab, topk=5):
        """같은 알고리즘을 posting 단위 NumPy 연산으로 수행 (파이썬 내부 루프 제거).

        주의: 점수 배열을 문서 수 N 크기로 만들고(np.zeros) 상위 k개도 N개 전체에서 고르므로
        비용은 O(N + Σdf) 입니다. N에 비례하는 부분은 메모리 초기화·선택처럼 아주 가벼운 연산이라
        이 데이터(N=3,607)에서는 dict 방식보다 빠르지만, N이 매우 크면 dict 방식(O(Σdf))처럼
        후보 문서만 다루는 쪽이 유리합니다.
        """
        acc = np.zeros(self.n_docs)
        touched = 0
        for j in np.flatnonzero(query_vec):
            entry = self.postings.get(vocab[j])
            if entry is None:
                continue
            doc_ids, weights = entry
            touched += len(doc_ids)
            acc[doc_ids] += query_vec[j] * weights       # posting list 길이만큼만 갱신
        order = top_k(acc, topk)
        return [(float(acc[i]), int(i)) for i in order if acc[i] > 0], touched
