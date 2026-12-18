"""
nlp/tfidf.py
============
NumPy만으로 구현한 TF-IDF 벡터화기입니다. (scikit-learn은 검증에만 사용)

기호
  N        : 학습(fit) 문서 수
  tf(t,d)  : 문서 d 안에서 단어 t의 출현 횟수
  df(t)    : 단어 t가 한 번이라도 나온 문서 수

1) TF (Term Frequency) — 문서 안에서 그 단어가 얼마나 중요한가
     raw    : tf(t,d)                                (sklearn 기본값)
     log    : 1 + ln tf(t,d)          (tf > 0일 때)  (sklearn sublinear_tf=True)
     binary : 1                       (tf > 0일 때)
     double : 0.5 + 0.5 · tf(t,d) / max_t' tf(t',d)  (tf > 0일 때)

2) IDF (Inverse Document Frequency) — 그 단어가 얼마나 드문가
     smooth_idf=True  : idf(t) = ln( (1 + N) / (1 + df(t)) ) + 1     (sklearn 기본값)
     smooth_idf=False : idf(t) = ln( N / df(t) ) + 1
   분모·분자에 1을 더하는 것은 "모든 단어를 한 번씩 포함한 가상의 문서가 하나 더
   있다"고 보는 것으로, df=0인 단어 때문에 0으로 나누는 일을 막습니다.
   끝의 +1은 모든 문서에 나오는 단어(df=N)도 가중치가 완전히 0이 되지 않게 합니다.

3) TF-IDF
     w(t,d) = tf(t,d) · idf(t)
   이후 행(문서)마다 L2 정규화: w_d ← w_d / ||w_d||₂  (norm='l2')
   L2 정규화를 하면 문서 길이의 영향이 사라지고, 두 벡터의 내적이 곧 코사인 유사도가
   됩니다.

구현 메모
  * 단어 → 열 번호 매핑에만 파이썬 dict를 쓰고, 빈도 행렬 계산(np.add.at), df
    (np.count_nonzero), IDF, 정규화는 모두 NumPy 배열 연산입니다.
  * 어휘는 알파벳순으로 정렬하여 열 순서를 결정적으로 만듭니다 (sklearn과 동일).
  * 행렬은 dense float64 입니다. 메모리를 위해 min_df로 희귀어를 걸러 어휘 크기를
    줄입니다. 이 데이터(3,607문서)에서 min_df=1이면 29,207단어(행렬 약 0.84 GB),
    min_df=3이면 11,547단어(약 0.33 GB)입니다.
"""

import numpy as np

TF_MODES = ("raw", "log", "binary", "double")


def term_count_matrix(token_lists, vocab_index):
    """(문서 수 × 어휘 수) 단어 빈도 행렬을 만듭니다. 어휘에 없는 단어는 무시합니다."""
    rows, cols = [], []
    for i, toks in enumerate(token_lists):
        for tok in toks:
            j = vocab_index.get(tok)
            if j is not None:
                rows.append(i)
                cols.append(j)
    counts = np.zeros((len(token_lists), len(vocab_index)), dtype=np.float64)
    # 같은 (i, j)가 여러 번 나오면 그만큼 1씩 더해짐 (counts[i, j] += 1 의 벡터화)
    np.add.at(counts, (np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)), 1.0)
    return counts


def compute_tf(counts, mode="raw"):
    """단어 빈도 행렬에 TF 변형을 적용합니다."""
    if mode == "raw":
        return counts.copy()
    nonzero = counts > 0
    tf = np.zeros_like(counts)
    if mode == "log":
        tf[nonzero] = 1.0 + np.log(counts[nonzero])
    elif mode == "binary":
        tf[nonzero] = 1.0
    elif mode == "double":
        max_tf = counts.max(axis=1, keepdims=True)
        max_tf[max_tf == 0] = 1.0                      # 빈 문서: 0으로 나누기 방지
        ratio = counts / max_tf
        tf[nonzero] = 0.5 + 0.5 * ratio[nonzero]
    else:
        raise ValueError(f"알 수 없는 TF 방식: {mode} (가능: {TF_MODES})")
    return tf


def compute_df(counts):
    """df(t): 단어 t가 한 번 이상 나온 문서 수 (열마다 0이 아닌 칸의 개수)."""
    return np.count_nonzero(counts, axis=0).astype(np.float64)


def compute_idf(df, n_docs, smooth=True):
    """IDF 벡터. smooth=True면 ln((1+N)/(1+df)) + 1, 아니면 ln(N/df) + 1."""
    df = np.asarray(df, dtype=np.float64)
    if smooth:
        return np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
    return np.log(n_docs / df) + 1.0


def normalize_rows(matrix, norm="l2", inplace=False):
    """행 정규화. 노름이 0인 행(어휘에 있는 단어가 하나도 없는 문서)은 그대로 0으로 둡니다."""
    if norm is None:
        return matrix
    if norm == "l2":
        norms = np.sqrt(np.einsum("ij,ij->i", matrix, matrix))
    elif norm == "l1":
        norms = np.abs(matrix).sum(axis=1)
    else:
        raise ValueError(f"알 수 없는 norm: {norm}")
    norms[norms == 0] = 1.0
    if inplace:
        matrix /= norms[:, None]
        return matrix
    return matrix / norms[:, None]


class TfidfVectorizer:
    """NumPy TF-IDF 벡터화기. 입력은 이미 전처리된 토큰 리스트들입니다.

    매개변수 (sklearn.feature_extraction.text.TfidfVectorizer와 같은 의미)
      tf_mode    : "raw" | "log"(= sublinear_tf) | "binary" | "double"
      smooth_idf : True면 IDF에 +1 평활화
      norm       : "l2" | "l1" | None
      min_df     : 이 개수 미만의 문서에만 나오는 단어는 어휘에서 제외 (정수)
      max_df     : 이 비율 초과의 문서에 나오는 단어는 제외 (0~1 실수)
    """

    def __init__(self, tf_mode="raw", smooth_idf=True, norm="l2", min_df=1, max_df=1.0):
        if tf_mode not in TF_MODES:
            raise ValueError(f"알 수 없는 TF 방식: {tf_mode} (가능: {TF_MODES})")
        self.tf_mode = tf_mode
        self.smooth_idf = smooth_idf
        self.norm = norm
        self.min_df = min_df
        self.max_df = max_df
        self.vocabulary_ = None   # 단어 → 열 번호
        self.vocab_ = None        # 열 번호 → 단어 (np.ndarray)
        self.idf_ = None
        self.df_ = None
        self.n_docs_ = 0

    # ------------------------------------------------------------------ fit
    def fit(self, token_lists):
        n_docs = len(token_lists)
        # 1) 전체 어휘(필터 전) 구성: 알파벳순으로 정렬해 열 순서를 고정
        full_vocab = sorted({tok for toks in token_lists for tok in toks})
        full_index = {t: j for j, t in enumerate(full_vocab)}
        # 2) df 계산: 문서마다 "서로 다른" 단어를 한 번씩만 센다
        doc_ids, term_ids = [], []
        for i, toks in enumerate(token_lists):
            uniq = {full_index[t] for t in toks}
            doc_ids.extend([i] * len(uniq))
            term_ids.extend(uniq)
        df_full = np.bincount(np.array(term_ids, dtype=np.int64),
                              minlength=len(full_vocab)).astype(np.float64)
        # 3) min_df / max_df 필터
        keep = (df_full >= self.min_df) & (df_full <= self.max_df * n_docs)
        vocab = np.array(full_vocab, dtype=object)[keep]
        self.vocab_ = vocab
        self.vocabulary_ = {t: j for j, t in enumerate(vocab)}
        self.df_ = df_full[keep]
        self.n_docs_ = n_docs
        # 4) IDF
        self.idf_ = compute_idf(self.df_, n_docs, smooth=self.smooth_idf)
        return self

    # ------------------------------------------------------------ transform
    def transform(self, token_lists):
        if self.idf_ is None:
            raise RuntimeError("fit()을 먼저 호출하세요.")
        counts = term_count_matrix(token_lists, self.vocabulary_)
        # 행렬이 크므로(문서 수 × 어휘 수) 사본을 줄이기 위해 제자리(in-place) 연산을 사용
        tf = counts if self.tf_mode == "raw" else compute_tf(counts, self.tf_mode)
        del counts
        tf *= self.idf_[None, :]                   # 브로드캐스팅: 열마다 idf 곱하기
        return normalize_rows(tf, self.norm, inplace=True)

    def fit_transform(self, token_lists):
        return self.fit(token_lists).transform(token_lists)

    def get_feature_names(self):
        return list(self.vocab_)
