"""
bonus_inverted_index.py
=======================
(보너스 3) 역색인(Inverted Index) 검색과 전체 스캔 검색을 비교합니다.

    전체 스캔 : 모든 문서와 코사인 유사도 계산            → O(N · V)   (dense 행렬 곱)
    역색인    : 쿼리 단어의 posting list만 훑으며 점수 누적 → O(Σ_{t∈q} df(t))
                (NumPy 변형은 길이 N 점수 배열을 쓰므로 O(N + Σdf), 단 N 부분의 상수가 매우 작음)

확인 내용
  1. 정확성: 두 방식의 상위 5개 결과(문서 ID, 점수)가 모든 쿼리에서 같은지
  2. 실제 처리량: 쿼리당 "건드린 원소 수" (전체 스캔 N·V vs 역색인 Σ df)
  3. 실행 시간: 쿼리 520개(정답 쿼리 20개 + 무작위 3단어 쿼리 500개)의 평균
  4. 문서 수 N을 500 → 3,607로 늘릴 때 시간 증가 추세 (figures/bonus_inverted_index.png)

사용법:
    python bonus_inverted_index.py        (→ reports/bonus_inverted_index_log.txt)
"""

import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from data import load_corpus
from data.queries import LABELED_QUERIES
from nlp.inverted_index import InvertedIndex
from nlp.preprocess import preprocess
from nlp.similarity import cosine_similarity, top_k
from nlp.tfidf import TfidfVectorizer
from plot_style import use_korean_font
from report_log import ReportLog

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def make_queries(corpus, rng, n_random=500):
    """정답 쿼리 20개 + 무작위 문서에서 뽑은 3단어 쿼리 n_random개."""
    queries = [q for q, _ in LABELED_QUERIES]
    for d in rng.choice(len(corpus), size=n_random, replace=True):
        toks = corpus.tokens[d]
        picks = rng.choice(len(toks), size=min(3, len(toks)), replace=False)
        queries.append(" ".join(toks[i] for i in picks))
    return queries


def time_per_query(fn, qvecs, repeat=2):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        for q in qvecs:
            fn(q)
        best = min(best, time.perf_counter() - t0)
    return best / len(qvecs)


def run(tokens, queries, topk=5):
    vec = TfidfVectorizer(min_df=3)
    D = vec.fit_transform(tokens)
    vocab = vec.vocab_
    t0 = time.perf_counter()
    index = InvertedIndex(D, vocab)
    build_time = time.perf_counter() - t0
    qvecs = vec.transform([preprocess(q) for q in queries])

    def full_scan(q):
        sims = cosine_similarity(q, D)
        return [(float(sims[i]), int(i)) for i in top_k(sims, topk) if sims[i] > 0]

    def inv(q):
        return index.search_vector(q, vocab, topk)[0]

    def inv_np(q):
        return index.search_vector_numpy(q, vocab, topk)[0]

    # 1) 정확성
    mismatches = ties = 0
    touched = []
    for q in qvecs:
        a = full_scan(q)
        b, t = index.search_vector(q, vocab, topk)
        c = inv_np(q)
        touched.append(t)
        same = (len(a) == len(b) == len(c)
                and all(abs(x[0] - y[0]) < 1e-12 and abs(x[0] - z[0]) < 1e-12 for x, y, z in zip(a, b, c))
                and [x[1] for x in a] == [y[1] for y in b] == [z[1] for z in c])
        if not same and len(a) == len(b) == len(c) and all(
                abs(x[0] - y[0]) < 1e-12 and abs(x[0] - z[0]) < 1e-12 for x, y, z in zip(a, b, c)):
            # 점수는 모두 같고 문서 ID만 다른 경우: 같은 점수의 중복 게시물(동점) 사이에서
            # 덧셈 순서 차이(1e-17 수준 반올림)로 순서가 바뀐 것 → 결과는 동등
            ties += 1
            same = True
        mismatches += not same

    return {
        "N": D.shape[0], "V": D.shape[1], "build_time": build_time,
        "mismatches": mismatches, "ties": ties, "touched_mean": float(np.mean(touched)),
        "postings": index.posting_lengths(),
        "t_full": time_per_query(full_scan, qvecs),
        "t_inv": time_per_query(inv, qvecs),
        "t_inv_np": time_per_query(inv_np, qvecs),
    }


def main():
    parser = argparse.ArgumentParser(description="역색인 vs 전체 스캔 비교")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    log = ReportLog("bonus_inverted_index_log.txt")
    rng = np.random.default_rng(args.seed)

    corpus = load_corpus()
    queries = make_queries(corpus, rng)
    r = run(corpus.tokens, queries)
    pl = r["postings"]

    log("=== 역색인 vs 전체 스캔 (TF-IDF L2, min_df=3, top-5) ===")
    log(f"문서 N={r['N']}, 어휘 V={r['V']}, 쿼리 {len(queries)}개 (정답 쿼리 20 + 무작위 3단어 500, 시드 {args.seed})")
    log(f"역색인 구축 시간: {r['build_time']:.3f}s  (단어 {len(pl)}개의 posting list)")
    log(f"posting list 길이(=df): 평균 {pl.mean():.1f}, 중앙값 {np.median(pl):.0f}, 최대 {pl.max()} "
        f"(df ≤ 10인 단어 {np.mean(pl <= 10):.1%})")
    log()
    log(f"[정확성] 상위 5개 결과(문서 ID·점수 1e-12 이내)가 다른 쿼리: {r['mismatches']}/{len(queries)}"
        f"  (점수는 같고 동점 문서의 순서만 다른 쿼리 {r['ties']}개는 동등한 결과로 처리)")
    log()
    log("[쿼리당 처리하는 원소 수]")
    log(f"  전체 스캔: N × V = {r['N']} × {r['V']} = {r['N'] * r['V']:,}")
    log(f"  역색인   : Σ df(t) 평균 = {r['touched_mean']:,.0f}  "
        f"(전체 스캔의 {r['touched_mean'] / (r['N'] * r['V']):.4%})")
    log()
    log("[쿼리당 평균 실행 시간]")
    log(f"  전체 스캔 (dense 행렬 곱)          : {r['t_full'] * 1e3:8.3f} ms")
    log(f"  역색인 (파이썬 dict 누적)          : {r['t_inv'] * 1e3:8.3f} ms  "
        f"({r['t_full'] / r['t_inv']:.1f}배 빠름)")
    log(f"  역색인 (posting 단위 NumPy 누적)   : {r['t_inv_np'] * 1e3:8.3f} ms  "
        f"({r['t_full'] / r['t_inv_np']:.1f}배 빠름)")
    log()

    log("=== 문서 수 N에 따른 쿼리당 시간 (ms) ===")
    log(f"{'N':>6s} {'V':>7s} {'전체 스캔':>10s} {'역색인(dict)':>13s} {'역색인(NumPy)':>14s} {'평균 Σdf':>9s}")
    sizes = [500, 1000, 2000, len(corpus)]
    perm = rng.permutation(len(corpus))
    scaling = []
    for n in sizes:
        sub = [corpus.tokens[i] for i in perm[:n]]
        s = run(sub, queries)
        scaling.append(s)
        log(f"{s['N']:>6d} {s['V']:>7d} {s['t_full'] * 1e3:>10.3f} {s['t_inv'] * 1e3:>13.3f} "
            f"{s['t_inv_np'] * 1e3:>14.3f} {s['touched_mean']:>9.0f}")
    log("(N이 커지면 어휘 V도 함께 커지므로 전체 스캔은 N·V에 비례해 빠르게 증가하고,")
    log(" 역색인은 쿼리 단어의 df 합에 비례해 완만하게 증가합니다.)")

    use_korean_font()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    Ns = [s["N"] for s in scaling]
    ax.plot(Ns, [s["t_full"] * 1e3 for s in scaling], "o-", label="전체 스캔 O(N·V)")
    ax.plot(Ns, [s["t_inv"] * 1e3 for s in scaling], "s-", label="역색인 (dict) O(Σdf)")
    ax.plot(Ns, [s["t_inv_np"] * 1e3 for s in scaling], "^-", label="역색인 (NumPy) O(N + Σdf)")
    ax.set_xlabel("문서 수 N")
    ax.set_yscale("log")                       # 두 방식의 차이가 수백 배라 로그 축 사용
    # 10^-2 같은 수학 기호 눈금 대신 0.01 형태로 표시 (한글 폰트에 수학 기호 글리프가 없음)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel("쿼리당 평균 시간 (ms, 로그 축)")
    ax.set_title("역색인 vs 전체 스캔 검색 시간")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "bonus_inverted_index.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log()
    log(f"[그림] {os.path.relpath(path)}")
    log.save()


if __name__ == "__main__":
    main()
