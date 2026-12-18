"""
scale_estimate.py
=================
문서가 100만 개로 늘어나면 어디가 병목이 되는지, 이 데이터에서 "측정한 값"을 바탕으로
추정합니다. 100만 개를 실제로 돌린 것이 아니라, 3,607개에서 잰 단위 비용(문서당, 원소당,
posting당 시간)과 어휘 증가 법칙을 곱해서 외삽(extrapolation)한 값입니다.

측정 항목
  1. 전처리 속도 (문서/초)
  2. 어휘 크기 증가: Heaps 법칙 V(N) = K · N^β 를 부분 집합에서 맞춰서 N = 100만으로 외삽
  3. 문서당 0이 아닌 원소 수 (희소성)
  4. 메모리: dense 행렬 N×V×8 bytes vs 희소(CSR) 저장 nnz×12 bytes
  5. 쿼리당 검색 시간
       - 전체 스캔 (dense): N·V 원소당 시간 × N·V
       - 희소 행렬 스캔 (CSR, NumPy로 직접 구현): nnz당 시간 × 전체 nnz
       - 역색인: posting당 시간 × Σdf  (Σdf는 N에 비례한다고 가정)
  6. 실측: 실제 문서 3,607개를 복원 추출(시드 42)해 100만 문서를 만들고, CSR 행렬과 역색인을
     NumPy로 실제로 구축·검색해서 메모리와 쿼리 시간을 잽니다. 어휘는 11,547개로 고정되므로
     (같은 문서를 다시 뽑기 때문) 어휘 증가는 [2]의 추정으로 남습니다. dense 행렬은
     100만 × 11,547 × 8B ≈ 92 GB라 이 컴퓨터(16 GB)에서는 만들 수 없어 실측하지 않습니다.

사용법:
    python scale_estimate.py      (→ reports/scale_estimate_log.txt)
"""

import time

import numpy as np

from data import load_corpus
from data.queries import LABELED_QUERIES
from nlp.inverted_index import InvertedIndex
from nlp.preprocess import preprocess
from nlp.similarity import cosine_similarity, top_k
from nlp.tfidf import TfidfVectorizer
from report_log import ReportLog

log = ReportLog("scale_estimate_log.txt")
TARGET = 1_000_000
SEED = 42


def best_time(fn, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def to_csr(X):
    """dense 행렬을 CSR(행 압축) 세 배열로 변환: 0이 아닌 값, 그 열 번호, 행 시작 위치."""
    rows, cols = np.nonzero(X)
    indptr = np.zeros(X.shape[0] + 1, dtype=np.int64)
    np.add.at(indptr, rows + 1, 1)
    return X[rows, cols], cols.astype(np.int32), np.cumsum(indptr)


def csr_scores(data, indices, indptr, q):
    """CSR 문서 행렬 × 쿼리 벡터: 0이 아닌 원소만 곱하고 행별로 합산 (비용 ∝ nnz)."""
    prod = data * q[indices]
    sums = np.add.reduceat(prod, indptr[:-1]) if prod.size else np.zeros(len(indptr) - 1)
    sums[indptr[:-1] == indptr[1:]] = 0.0          # 빈 행은 reduceat이 잘못 채우므로 0으로
    return sums


def count_csr(token_lists, vocab_index):
    """토큰 리스트 → 단어 빈도 CSR (data=빈도, indices=열 번호, indptr=행 시작). 행 안의 열은 오름차순."""
    data, indices, indptr = [], [], [0]
    for toks in token_lists:
        cols = np.array([vocab_index[t] for t in toks if t in vocab_index], dtype=np.int32)
        uniq, cnt = np.unique(cols, return_counts=True)
        indices.append(uniq)
        data.append(cnt.astype(np.float64))
        indptr.append(indptr[-1] + len(uniq))
    return np.concatenate(data), np.concatenate(indices), np.array(indptr, dtype=np.int64)


def resample_csr(data, indices, indptr, rows):
    """CSR에서 행 번호 배열 rows의 행들을 이어 붙인 새 CSR을 만듭니다 (for문 없이)."""
    lengths = indptr[rows + 1] - indptr[rows]
    new_indptr = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum(lengths, out=new_indptr[1:])
    starts = np.repeat(indptr[rows] - new_indptr[:-1], lengths)
    src = np.arange(new_indptr[-1], dtype=np.int64) + starts
    return data[src], indices[src], new_indptr


def tfidf_csr(counts, indices, indptr, n_cols):
    """빈도 CSR → raw TF × smooth IDF → 행별 L2 정규화 (nlp/tfidf.py와 같은 식, 희소 버전)."""
    n_rows = len(indptr) - 1
    df = np.bincount(indices, minlength=n_cols).astype(np.float64)
    idf = np.log((1.0 + n_rows) / (1.0 + df)) + 1.0
    vals = counts * idf[indices]
    sq = np.add.reduceat(vals * vals, indptr[:-1])
    sq[indptr[:-1] == indptr[1:]] = 0.0
    norms = np.sqrt(sq)
    norms[norms == 0] = 1.0
    vals /= np.repeat(norms, np.diff(indptr))
    return vals, idf, df


def build_postings(vals, indices, indptr, n_cols):
    """CSR → 열(단어)별 posting 배열 (CSC와 같음): 단어 j의 문서 = docs[colptr[j]:colptr[j+1]]."""
    rows = np.repeat(np.arange(len(indptr) - 1, dtype=np.int32), np.diff(indptr))
    order = np.argsort(indices, kind="stable")
    colptr = np.zeros(n_cols + 1, dtype=np.int64)
    np.cumsum(np.bincount(indices, minlength=n_cols), out=colptr[1:])
    return rows[order], vals[order], colptr


def postings_search(docs, weights, colptr, q, k):
    """쿼리 단어의 posting만 훑어 점수 누적 → 후보 중 상위 k (비용 ∝ Σdf · log Σdf)."""
    terms = np.flatnonzero(q)
    if len(terms) == 0:
        return np.array([], dtype=np.int64), np.array([])
    cand = np.concatenate([docs[colptr[j]:colptr[j + 1]] for j in terms])
    w = np.concatenate([q[j] * weights[colptr[j]:colptr[j + 1]] for j in terms])
    uniq, inv = np.unique(cand, return_inverse=True)
    sums = np.bincount(inv, weights=w)
    order = top_k(sums, k)
    return uniq[order], sums[order]


def human_bytes(b):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if b < 1024:
            return f"{b:,.1f} {unit}"
        b /= 1024
    return f"{b:,.1f} PB"


def human_time(s):
    if s < 1e-3:
        return f"{s * 1e6:,.1f} µs"
    if s < 1:
        return f"{s * 1e3:,.1f} ms"
    if s < 120:
        return f"{s:,.1f} s"
    if s < 7200:
        return f"{s / 60:,.1f} 분"
    return f"{s / 3600:,.1f} 시간"


def main():
    rng = np.random.default_rng(SEED)
    corpus = load_corpus()
    n = len(corpus)
    scale = TARGET / n
    log(f"=== 100만 문서 규모 추정 (측정: 문서 {n}개, 목표: {TARGET:,}개 = {scale:,.0f}배) ===")
    log("주의: 아래 '100만 추정'은 실제로 100만 개를 처리한 값이 아니라, 측정한 단위 비용 × 규모로 계산한 외삽입니다.")
    log()

    # 1. 전처리 속도
    t_pre = best_time(lambda: [preprocess(t) for t in corpus.texts], repeat=2)
    docs_per_s = n / t_pre
    log(f"[1] 전처리: {n}개 {t_pre:.2f}s → {docs_per_s:,.0f} 문서/초 (단일 프로세스)")
    log(f"    100만 추정: {human_time(TARGET / docs_per_s)} (한 번만 하는 색인 작업이라 병목은 아님. "
        "문서마다 독립이라 프로세스 P개로 나누면 1/P)")
    log()

    # 2. 어휘 증가 (Heaps 법칙)
    perm = rng.permutation(n)
    sizes = [250, 500, 1000, 2000, n]
    v1, v3 = [], []
    for m in sizes:
        sub = [corpus.tokens[i] for i in perm[:m]]
        v1.append(len(TfidfVectorizer(min_df=1).fit(sub).vocab_))
        v3.append(len(TfidfVectorizer(min_df=3).fit(sub).vocab_))
    b1, a1 = np.polyfit(np.log(sizes), np.log(v1), 1)
    b3, a3 = np.polyfit(np.log(sizes), np.log(v3), 1)
    V1, V3_fit = np.exp(a1) * TARGET ** b1, np.exp(a3) * TARGET ** b3
    # min_df=3 어휘는 min_df=1 어휘의 부분집합이므로 V3 ≤ V1 이어야 한다. 작은 N에서는 min_df=3 문턱을
    # 넘는 단어가 빠르게 늘어 β가 크게 나오고, 직선 외삽하면 V1보다 커지는 모순이 생긴다 → V1로 상한을 둔다.
    V3 = min(V3_fit, V1)
    log("[2] 어휘 크기 V(N) (Heaps 법칙 V = K·N^β 를 로그-로그 직선으로 맞춤)")
    log(f"    N        : {sizes}")
    log(f"    min_df=1 : {v1}  → β = {b1:.3f}, 100만 추정 V ≈ {V1:,.0f}")
    log(f"    min_df=3 : {v3}  → β = {b3:.3f}, 직선 외삽 {V3_fit:,.0f}")
    log(f"    min_df=3 어휘는 min_df=1 어휘의 부분집합이라 직선 외삽값({V3_fit:,.0f})이 min_df=1 추정({V1:,.0f})을")
    log(f"    넘을 수 없습니다. 작은 N에서 β를 과대 추정한 결과이므로, 계산에는 상한 V ≈ {V3:,.0f}을 씁니다.")
    log("    (실제 어휘 증가는 N이 커질수록 느려지므로 이 값도 상한에 가까운 보수적 추정입니다)")
    log()

    # 3. 희소성
    vec = TfidfVectorizer(min_df=3)
    X = vec.fit_transform(corpus.tokens)
    V = X.shape[1]
    nnz = int(np.count_nonzero(X))
    nnz_per_doc = nnz / n
    log(f"[3] 희소성: TF-IDF 행렬 {X.shape}, 0이 아닌 원소 {nnz:,}개 = 문서당 평균 {nnz_per_doc:.1f}개 "
        f"(전체의 {nnz / X.size:.3%})")
    log()

    # 4. 메모리
    dense_now = n * V * 8
    csr_now = nnz * (8 + 4) + (n + 1) * 8
    nnz_1m = nnz_per_doc * TARGET
    dense_1m = TARGET * V3 * 8
    csr_1m = nnz_1m * (8 + 4) + (TARGET + 1) * 8
    log("[4] 메모리 (float64 값 8B, int32 열 번호 4B)")
    log(f"    {'':<22s} {'현재 (측정)':>16s} {'100만 추정':>16s}")
    log(f"    {'dense N×V×8B':<22s} {human_bytes(dense_now):>16s} {human_bytes(dense_1m):>16s}")
    log(f"    {'희소 CSR nnz×12B':<22s} {human_bytes(csr_now):>16s} {human_bytes(csr_1m):>16s}")
    log(f"    → dense는 100만 문서에서 {human_bytes(dense_1m)}로 한 대의 메모리에 올릴 수 없고, CSR은 약 "
        f"{human_bytes(csr_1m)}입니다 (문서당 nnz가 일정하다고 가정).")
    log()

    # 5. 쿼리 시간
    qvecs = vec.transform([preprocess(q) for q, _ in LABELED_QUERIES])
    data, indices, indptr = to_csr(X)
    index = InvertedIndex(X, vec.vocab_)

    # 정확성: 세 방식의 상위 5개가 같은지
    same = 0
    for q in qvecs:
        a = top_k(cosine_similarity(q, X), 5)
        b = top_k(csr_scores(data, indices, indptr, q), 5)
        c = [d for _, d in index.search_vector_numpy(q, vec.vocab_, 5)[0]]
        same += list(a) == list(b) == list(c)

    t_dense = best_time(lambda: [cosine_similarity(q, X) for q in qvecs]) / len(qvecs)
    t_csr = best_time(lambda: [csr_scores(data, indices, indptr, q) for q in qvecs]) / len(qvecs)
    sum_df = np.mean([sum(len(index.postings[vec.vocab_[j]][0]) for j in np.flatnonzero(q)) for q in qvecs])
    t_inv = best_time(lambda: [index.search_vector(q, vec.vocab_, 5) for q in qvecs]) / len(qvecs)

    per_elem = t_dense / (n * V)
    per_nnz = t_csr / nnz
    per_post = t_inv / sum_df
    t_dense_1m = per_elem * TARGET * V3
    t_csr_1m = per_nnz * nnz_1m
    sum_df_1m = sum_df * scale
    t_inv_1m = per_post * sum_df_1m
    log(f"[5] 쿼리당 검색 시간 (정답 쿼리 {len(qvecs)}개 평균, 세 방식의 상위 5개 일치: {same}/{len(qvecs)})")
    log(f"    {'방식':<20s} {'비용 기준':<16s} {'현재 (측정)':>12s} {'단위 비용':>16s} {'100만 추정':>12s}")
    log(f"    {'전체 스캔 (dense)':<20s} {'N·V 원소':<16s} {human_time(t_dense):>12s} "
        f"{per_elem * 1e9:>12.3f} ns {human_time(t_dense_1m):>12s}")
    log(f"    {'희소 스캔 (CSR)':<20s} {'전체 nnz':<16s} {human_time(t_csr):>12s} "
        f"{per_nnz * 1e9:>12.3f} ns {human_time(t_csr_1m):>12s}")
    log(f"    {'역색인 (dict)':<20s} {'Σ df(쿼리 단어)':<16s} {human_time(t_inv):>12s} "
        f"{per_post * 1e9:>12.1f} ns {human_time(t_inv_1m):>12s}")
    log(f"    (쿼리 단어 df 합: 현재 평균 {sum_df:.0f} → 100만 추정 {sum_df_1m:,.0f}, df가 N에 비례한다고 가정)")
    log()
    # 6. 실측: 실제 문서 복원 추출로 100만 문서
    log(f"[6] 실측: 실제 문서 {n}개를 복원 추출(시드 {SEED})해 만든 {TARGET:,}개 문서에서 CSR·역색인을 실제로 구축·검색")
    vocab_index = {t: j for j, t in enumerate(vec.vocab_)}
    c_data, c_idx, c_ptr = count_csr(corpus.tokens, vocab_index)
    rows = np.random.default_rng(SEED).integers(0, n, size=TARGET)
    t0 = time.perf_counter()
    m_counts, m_idx, m_ptr = resample_csr(c_data, c_idx, c_ptr, rows)
    m_vals, m_idf, m_df = tfidf_csr(m_counts, m_idx, m_ptr, V)
    t_build_csr = time.perf_counter() - t0
    del m_counts
    t0 = time.perf_counter()
    p_docs, p_w, p_colptr = build_postings(m_vals, m_idx, m_ptr, V)
    t_build_inv = time.perf_counter() - t0
    m_nnz = len(m_vals)
    mem_csr = m_vals.nbytes + m_idx.nbytes + m_ptr.nbytes
    mem_inv = p_docs.nbytes + p_w.nbytes + p_colptr.nbytes
    dense_needed = TARGET * V * 8

    # 쿼리 벡터: 100만 문서의 IDF로 다시 만듦 (raw TF × IDF → L2)
    qv = []
    for q, _ in LABELED_QUERIES:
        v = np.zeros(V)
        for t in preprocess(q):
            if t in vocab_index:
                v[vocab_index[t]] += 1.0
        v *= m_idf
        nrm = np.sqrt(v @ v)
        qv.append(v / nrm if nrm > 0 else v)

    agree = 0
    for q in qv:
        a = csr_scores(m_vals, m_idx, m_ptr, q)
        top_a = top_k(a, 5)
        _, s_b = postings_search(p_docs, p_w, p_colptr, q, 5)
        agree += bool(np.allclose(a[top_a], s_b, rtol=0, atol=1e-12))
    t_csr_m = best_time(lambda: [csr_scores(m_vals, m_idx, m_ptr, q) for q in qv], repeat=2) / len(qv)
    t_inv_m = best_time(lambda: [postings_search(p_docs, p_w, p_colptr, q, 5) for q in qv]) / len(qv)
    sum_df_m = np.mean([m_df[np.flatnonzero(q)].sum() for q in qv])

    log(f"    문서 {TARGET:,}개, 어휘 {V:,}개(고정), 0이 아닌 원소 {m_nnz:,}개 (문서당 {m_nnz / TARGET:.1f}개)")
    log(f"    구축 시간: CSR TF-IDF {t_build_csr:.1f} s, 역색인(posting 배열) {t_build_inv:.1f} s")
    log(f"    {'항목':<26s} {'실측':>12s} {'[4]/[5]의 외삽값':>16s}")
    log(f"    {'CSR 메모리':<26s} {human_bytes(mem_csr):>12s} {human_bytes(csr_1m):>16s}")
    log(f"    {'역색인 메모리':<26s} {human_bytes(mem_inv):>12s} {'—':>16s}")
    log(f"    {'쿼리당 CSR 스캔':<26s} {human_time(t_csr_m):>12s} {human_time(t_csr_1m):>16s}")
    log(f"    {'쿼리당 역색인 검색':<26s} {human_time(t_inv_m):>12s} {human_time(t_inv_1m):>16s}")
    log(f"    {'쿼리 단어 df 합 Σdf':<26s} {sum_df_m:>12,.0f} {sum_df_1m:>16,.0f}")
    log("    (역색인 실측은 posting을 NumPy 배열로 저장한 버전, [5]의 외삽값은 dict 버전(nlp/inverted_index.py)의")
    log("     posting당 파이썬 반복 비용 기준이라 실측이 더 빠름)")
    log(f"    정확성: 정답 쿼리 {len(qv)}개 중 {agree}개에서 CSR 스캔과 역색인의 상위 5개 점수가 같음 (1e-12)")
    log(f"    dense 행렬은 {human_bytes(dense_needed)}가 필요해 이 컴퓨터(메모리 16 GB)에서 만들 수 없음 → dense 시간은 [5]의 추정만 있음")
    log("    한계: 같은 문서를 다시 뽑았으므로 어휘가 늘지 않고 중복 문서가 많음. CSR·역색인 비용은 어휘 크기가 아니라")
    log("    nnz와 Σdf에 비례하므로 이 실측은 유효하지만, 실제 100만 문서의 어휘 증가는 [2]의 추정으로 남음.")
    log()
    log("[요약] 100만 문서에서의 병목")
    log(f"  * 메모리: dense TF-IDF 행렬 {human_bytes(dense_1m)} → 희소 행렬(CSR)이나 역색인으로 저장해야 함")
    log(f"  * 검색 시간: dense 전체 스캔 쿼리당 {human_time(t_dense_1m)}(추정) → 실시간 불가. "
        f"100만 문서 실측: CSR 스캔 {human_time(t_csr_m)}, 역색인 {human_time(t_inv_m)}")
    log(f"  * 색인 구축: 전처리는 단일 프로세스 {human_time(TARGET / docs_per_s)}로 병목이 아님 (병렬화하면 더 짧아짐)")
    log("  * 실시간 갱신: 문서가 추가되면 N과 df가 바뀌어 IDF가 조금씩 낡음 → 새 문서는 posting list에 바로 추가하고,")
    log("    IDF와 정규화는 주기적으로(예: 매일) 다시 계산하는 방식이 일반적")
    log.save()


if __name__ == "__main__":
    main()
