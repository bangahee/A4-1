"""
nlp/similarity.py
=================
NumPy 벡터 연산으로 직접 구현한 코사인 유사도입니다.

    cos(q, d) = (q · d) / (||q||₂ × ||d||₂)
              = Σ_t q_t d_t / ( sqrt(Σ_t q_t²) × sqrt(Σ_t d_t²) )

* 분자(내적)는 두 문서가 "같은 단어를 얼마나 무겁게 공유하는가"입니다.
* 분모(노름의 곱)로 나누면 벡터의 길이(=문서 길이, 단어 수)의 영향이 사라지고
  방향(=단어 구성 비율)만 비교하게 됩니다. 그래서 긴 문서가 단지 단어가 많다는
  이유로 유리해지지 않습니다.
* TF-IDF 값은 모두 0 이상이므로 코사인 유사도는 0(공유 단어 없음) ~ 1(방향 동일)
  사이입니다.
* 벡터가 이미 L2 정규화되어 있으면 노름이 1이므로 cos(q, d) = q · d 입니다.
  아래 함수는 정규화 여부와 관계없이 정의대로 계산합니다.
"""

import numpy as np


def cosine_similarity(query_vec, doc_matrix):
    """쿼리 벡터 1개(V,)와 문서 행렬(N, V)의 코사인 유사도 (N,)를 반환합니다.

    노름이 0인 벡터(공유 단어가 없거나 빈 쿼리)와의 유사도는 0으로 정의합니다.
    """
    query_vec = np.asarray(query_vec, dtype=np.float64)
    doc_matrix = np.asarray(doc_matrix, dtype=np.float64)
    dots = doc_matrix @ query_vec                                  # (N,) 내적
    q_norm = np.sqrt(query_vec @ query_vec)                        # ||q||
    d_norms = np.sqrt(np.einsum("ij,ij->i", doc_matrix, doc_matrix))  # ||d_i||
    denom = q_norm * d_norms
    sims = np.zeros_like(dots)
    nonzero = denom > 0
    sims[nonzero] = dots[nonzero] / denom[nonzero]
    return sims


def cosine_similarity_matrix(A, B):
    """행렬 A(n, V)의 각 행과 B(m, V)의 각 행 사이의 코사인 유사도 (n, m)."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    a_norms = np.sqrt(np.einsum("ij,ij->i", A, A))
    b_norms = np.sqrt(np.einsum("ij,ij->i", B, B))
    denom = np.outer(a_norms, b_norms)
    dots = A @ B.T
    sims = np.zeros_like(dots)
    nonzero = denom > 0
    sims[nonzero] = dots[nonzero] / denom[nonzero]
    return sims


def top_k(scores, k):
    """점수가 높은 순으로 상위 k개의 인덱스를 반환합니다 (동점이면 doc_id가 작은 쪽 우선).

    전체 정렬 O(N log N) 대신 np.partition으로 k번째 점수를 O(N)에 찾은 뒤
    그 이상인 후보만 정렬합니다.
    """
    scores = np.asarray(scores)
    k = min(k, len(scores))
    if k <= 0:
        return np.array([], dtype=np.int64)
    # k번째로 큰 점수를 O(N)에 찾고, 그 이상인 문서만 후보로 남긴다.
    # (k번째 점수와 동점인 문서가 여러 개면 모두 후보에 넣어야 doc_id 순서로 공정하게 고를 수 있음)
    kth = np.partition(scores, len(scores) - k)[len(scores) - k]
    cand = np.flatnonzero(scores >= kth)
    # lexsort: 마지막 키(-점수)가 1순위, 그다음 doc_id
    order = np.lexsort((cand, -scores[cand]))
    return cand[order][:k]
