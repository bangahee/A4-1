"""
nlp/search.py
=============
TF-IDF + 코사인 유사도 기반 문서 검색기입니다.

    색인(index) 단계: 모든 문서를 전처리 → TF-IDF 행렬 D (N × V) 계산
    검색(search) 단계:
      1. 쿼리를 문서와 "똑같은" 전처리 함수로 토큰화
      2. 문서 집합에서 학습한 어휘·IDF로 쿼리를 TF-IDF 벡터 q (V,)로 변환
         (어휘에 없는 쿼리 단어는 버려짐 → OOV 문제, README 한계 절 참고)
      3. 모든 문서와 코사인 유사도 계산 → 상위 k개 반환

함수 형태 (미션 실행 방법 안 B):
    engine = SearchEngine(corpus)
    engine.search(query: str, topk=5) -> List[(score, doc_id, text_snippet)]
"""

import numpy as np

from nlp.preprocess import make_snippet, preprocess
from nlp.similarity import cosine_similarity, top_k
from nlp.tfidf import TfidfVectorizer


class SearchEngine:
    def __init__(self, texts, tokens=None, tokenizer=preprocess, tf_mode="raw",
                 smooth_idf=True, norm="l2", min_df=3):
        self.texts = list(texts)
        self.tokenizer = tokenizer
        self.tokens = tokens if tokens is not None else [tokenizer(t) for t in self.texts]
        self.vectorizer = TfidfVectorizer(tf_mode=tf_mode, smooth_idf=smooth_idf,
                                          norm=norm, min_df=min_df)
        self.doc_matrix = self.vectorizer.fit_transform(self.tokens)

    def query_vector(self, query: str):
        """쿼리 문자열 → (V,) TF-IDF 벡터, 그리고 어휘에 없어 버려진 단어 목록."""
        toks = self.tokenizer(query)
        vocab = self.vectorizer.vocabulary_
        oov = [t for t in toks if t not in vocab]
        return self.vectorizer.transform([toks])[0], toks, oov

    def scores(self, query: str):
        q, _, _ = self.query_vector(query)
        return cosine_similarity(q, self.doc_matrix)

    def search(self, query: str, topk: int = 5):
        """List[(score, doc_id, text_snippet)] 를 점수 내림차순으로 반환합니다.

        유사도가 0인 문서(쿼리 단어를 하나도 공유하지 않음)는 결과에서 제외합니다.
        """
        sims = self.scores(query)
        results = []
        for doc_id in top_k(sims, topk):
            if sims[doc_id] <= 0:
                break
            results.append((float(sims[doc_id]), int(doc_id), make_snippet(self.texts[doc_id])))
        return results

    def explain(self, query: str, doc_id: int, max_terms: int = 6):
        """코사인 유사도 계산 과정을 사람이 읽을 수 있는 문자열 리스트로 반환합니다."""
        q, toks, oov = self.query_vector(query)
        d = self.doc_matrix[doc_id]
        vocab = self.vectorizer.vocab_
        dot = float(q @ d)
        q_norm = float(np.sqrt(q @ q))
        d_norm = float(np.sqrt(d @ d))
        cos = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0.0

        # 쿼리에 나온 단어(차원)만 보여주면 내적에 기여하는 항을 모두 볼 수 있음
        q_idx = np.flatnonzero(q)
        shown = q_idx[:max_terms]
        lines = [
            f"쿼리 토큰: {toks}" + (f"  (어휘에 없어 무시: {oov})" if oov else ""),
            "쿼리에 나온 차원만 표시 (나머지 차원은 쿼리 값이 0이라 내적에 기여하지 않음):",
            "     " + " | ".join(f"{vocab[j]:>12s}" for j in shown),
            "  q: " + " | ".join(f"{q[j]:12.4f}" for j in shown),
            "  d: " + " | ".join(f"{d[j]:12.4f}" for j in shown),
            "  q·d 항: " + " + ".join(f"{q[j] * d[j]:.4f}" for j in shown) + f" = {dot:.4f}",
            f"||q|| = {q_norm:.4f},  ||d|| = {d_norm:.4f}  (L2 정규화했으므로 둘 다 1)",
            f"cos(q, d) = (q·d) / (||q|| × ||d||) = {dot:.4f} / ({q_norm:.4f} × {d_norm:.4f}) = {cos:.4f}",
            f"문서 벡터에서 0이 아닌 차원 수: {np.count_nonzero(d)} / {len(d)}",
        ]
        return lines
