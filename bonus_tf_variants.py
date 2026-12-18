"""
bonus_tf_variants.py
====================
(보너스 1) TF 계산 방식 4가지가 검색·분류 성능에 미치는 영향을 비교합니다.

    raw    : tf                              — 많이 나올수록 선형으로 중요
    log    : 1 + ln tf                       — 반복 효과를 로그로 완화 (sublinear)
    binary : 1                               — 나왔는지 여부만 (반복 무시)
    double : 0.5 + 0.5 · tf / max tf(문서)   — 문서 안 최빈 단어 대비 비율, 0.5~1 범위

IDF(smooth), L2 정규화, min_df=3, Train/Test 분할(8:2, seed 42)은 모두 동일하고
TF만 바꿉니다.

평가 지표
  * 분류: 정확도, F1(macro) — classify.py와 같은 로지스틱 회귀
  * 검색 ①: 정답 카테고리가 있는 쿼리 20개(data/queries.py)의 평균 Precision@5
  * 검색 ②: 테스트 문서 722개를 각각 쿼리로 써서 학습 문서 2,885개를 검색했을 때
            상위 5개 중 같은 카테고리 비율의 평균 (문서→문서 검색, P@5)

사용법:
    python bonus_tf_variants.py     (→ reports/bonus_tf_variants_log.txt, figures/bonus_tf_variants.png)
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from classify import split_indices, train_eval
from data import load_corpus
from data.queries import LABELED_QUERIES
from nlp.preprocess import preprocess
from nlp.similarity import cosine_similarity, cosine_similarity_matrix, top_k
from nlp.tfidf import TF_MODES, TfidfVectorizer
from plot_style import use_korean_font
from report_log import ReportLog

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
K = 5


def query_precision(corpus, tf_mode):
    """전체 문서 색인에서 정답 쿼리 20개의 평균 P@5."""
    vec = TfidfVectorizer(tf_mode=tf_mode, min_df=3)
    D = vec.fit_transform(corpus.tokens)
    precisions = []
    for q, cat in LABELED_QUERIES:
        target = corpus.label_names.index(cat)
        sims = cosine_similarity(vec.transform([preprocess(q)])[0], D)
        top = top_k(sims, K)
        precisions.append(np.mean(corpus.labels[top] == target))
    return float(np.mean(precisions))


def doc_query_precision(corpus, train_idx, test_idx, tf_mode):
    """테스트 문서를 쿼리로 학습 문서를 검색했을 때 평균 P@5."""
    vec = TfidfVectorizer(tf_mode=tf_mode, min_df=3)
    D = vec.fit_transform([corpus.tokens[i] for i in train_idx])
    Q = vec.transform([corpus.tokens[i] for i in test_idx])
    S = cosine_similarity_matrix(Q, D)                      # (722, 2885)
    y_train = corpus.labels[train_idx]
    y_test = corpus.labels[test_idx]
    precisions = [np.mean(y_train[top_k(S[i], K)] == y_test[i]) for i in range(len(test_idx))]
    return float(np.mean(precisions))


def main():
    parser = argparse.ArgumentParser(description="TF 변형 비교 실험")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    log = ReportLog("bonus_tf_variants_log.txt")

    corpus = load_corpus()
    train_idx, test_idx = split_indices(corpus.labels, args.seed)
    y_train, y_test = corpus.labels[train_idx], corpus.labels[test_idx]
    train_tok = [corpus.tokens[i] for i in train_idx]
    test_tok = [corpus.tokens[i] for i in test_idx]

    log("=== TF 변형 비교 (IDF=smooth, norm=L2, min_df=3, 분할 8:2 seed {}) ===".format(args.seed))
    log(f"{'TF 방식':<8s} {'정확도':>8s} {'F1(macro)':>10s} {'쿼리 P@5':>10s} {'문서→문서 P@5':>14s}")
    rows = []
    for mode in TF_MODES:
        _, _, _, pred = train_eval(train_tok, test_tok, y_train, y_test, args.seed, tf_mode=mode)
        acc = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred, average="macro")
        qp = query_precision(corpus, mode)
        dp = doc_query_precision(corpus, train_idx, test_idx, mode)
        rows.append((mode, acc, f1, qp, dp))
        log(f"{mode:<8s} {acc:>8.4f} {f1:>10.4f} {qp:>10.3f} {dp:>14.4f}")
    log()

    # 반복이 많은 문서에서 TF 방식에 따라 가중치가 어떻게 달라지는지 예시
    counts = np.array([1, 2, 5, 20], dtype=float)
    log("=== 같은 단어가 1/2/5/20번 나올 때의 TF 값 (문서 최빈 단어가 20번이라고 가정) ===")
    log(f"raw    : {counts}")
    log(f"log    : {np.round(1 + np.log(counts), 3)}")
    log(f"binary : {np.ones_like(counts)}")
    log(f"double : {np.round(0.5 + 0.5 * counts / counts.max(), 3)}")

    use_korean_font()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    modes = [r[0] for r in rows]
    for ax, col, title in zip(axes, [2, 3, 4], ["분류 F1(macro)", "쿼리 20개 평균 P@5", "문서→문서 검색 P@5"]):
        vals = [r[col] for r in rows]
        bars = ax.bar(modes, vals, color=["#4C72B0", "#55A868", "#C44E52", "#8172B2"])
        lo = min(vals)
        ax.set_ylim(max(0, lo - 0.05), min(1.0, max(vals) + 0.03))
        ax.set_title(title)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle("TF 계산 방식별 성능 (IDF·정규화·분할 동일)")
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "bonus_tf_variants.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log()
    log(f"[그림] {os.path.relpath(path)}")
    log.save()


if __name__ == "__main__":
    main()
