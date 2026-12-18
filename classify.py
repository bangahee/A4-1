"""
classify.py
===========
직접 구현한 TF-IDF 벡터를 특성(feature)으로 사용해 문서 분류 모델을 학습하고
평가합니다.

실험 설정 (미션 기본선)
  * 모델: LogisticRegression (scikit-learn, 분류 용도로만 사용)
  * 분할: Train/Test = 8:2, stratify(카테고리 비율 유지), random_state=42 (--seed)
  * 특성: nlp.tfidf.TfidfVectorizer(raw TF, smooth IDF, L2, min_df=3)
  * 데이터 누수 방지: TF-IDF의 어휘와 IDF는 "학습 문서로만" fit 하고, 테스트 문서는
    transform만 합니다. 테스트 문서까지 넣어 IDF를 계산하면 테스트 정보가 학습에
    새어 들어가 성능이 부풀려집니다.

출력
  * 정확도, F1-Score(macro), 카테고리별 precision/recall/F1
  * figures/confusion_matrix.png (혼동 행렬: 개수 + 행 정규화 비율)
  * 오분류 문서 분석 (가장 확신하며 틀린 문서부터, 예측에 기여한 단어 포함)
  * 전처리 설정 비교 실험 (불용어/표기 통합/정제 유무에 따른 성능 차이)
  * 로그: reports/classification_log.txt, reports/misclassified_log.txt

사용법:
    python classify.py                 (기본 시드 42)
    python classify.py --seed 7        (다른 분할로 재현성 확인)
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from data import load_corpus
from nlp.preprocess import clean_text, make_snippet, normalize_tokens, raw_whitespace_tokenize, tokenize
from nlp.tfidf import TfidfVectorizer
from plot_style import use_korean_font
from report_log import ReportLog

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
MIN_DF = 3


def split_indices(labels, seed):
    idx = np.arange(len(labels))
    return train_test_split(idx, test_size=0.2, random_state=seed, stratify=labels)


def train_eval(train_tokens, test_tokens, y_train, y_test, seed, tf_mode="raw"):
    """TF-IDF fit(train) → transform(test) → 로지스틱 회귀 학습 → 예측."""
    vec = TfidfVectorizer(tf_mode=tf_mode, smooth_idf=True, norm="l2", min_df=MIN_DF)
    X_train = vec.fit_transform(train_tokens)
    X_test = vec.transform(test_tokens)
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    return vec, clf, X_test, pred


def plot_confusion(cm, names, acc, f1, path):
    use_korean_font()
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=names, yticklabels=names, ax=axes[0])
    axes[0].set_title("혼동 행렬 (문서 수)")
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=names, yticklabels=names, ax=axes[1])
    axes[1].set_title("혼동 행렬 (실제 카테고리별 비율 = 재현율)")
    for ax in axes:
        ax.set_xlabel("예측 카테고리")
        ax.set_ylabel("실제 카테고리")
        ax.tick_params(axis="x", rotation=0)
        ax.tick_params(axis="y", rotation=0)
    fig.suptitle(f"TF-IDF(직접 구현) + Logistic Regression — 정확도 {acc:.3f}, F1(macro) {f1:.3f}")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def top_contributions(x, coef_row, vocab, k=6):
    """문서 벡터 x에서 해당 클래스 점수(x · coef)에 가장 크게 기여한 단어 k개."""
    contrib = x * coef_row
    nz = np.flatnonzero(contrib > 0)
    order = nz[np.argsort(-contrib[nz])][:k]
    return [(vocab[j], float(contrib[j])) for j in order]


def analyze_misclassified(corpus, test_idx, y_test, pred, proba, X_test, clf, vec, log, n_show):
    names = corpus.label_names_ko
    wrong = np.flatnonzero(pred != y_test)
    # 오분류 중 "가장 확신하며 틀린" 문서부터 (예측 확률이 높은 순)
    conf = proba[wrong, pred[wrong]]
    wrong = wrong[np.argsort(-conf)]
    log(f"=== 오분류 케이스 분석 (테스트 {len(y_test)}개 중 {len(wrong)}개 오분류, 확신도 높은 순 {n_show}개) ===")
    vocab = vec.vocab_
    for rank, i in enumerate(wrong[:n_show], 1):
        doc_id = int(test_idx[i])
        x = X_test[i]
        p, t = pred[i], y_test[i]
        n_tokens = len(corpus.tokens[doc_id])
        log()
        log(f"[케이스 {rank}] doc_id={doc_id}")
        log(f"예측: {names[p]} ({proba[i, p]:.2f}) / 실제: {names[t]} ({proba[i, t]:.2f})")
        log(f"토큰 수: {n_tokens}, TF-IDF 0이 아닌 차원: {np.count_nonzero(x)}")
        log(f"문서: \"{make_snippet(corpus.texts[doc_id], 300)}\"")
        log("예측 클래스 기여 단어: " + ", ".join(f"{w}({c:.2f})" for w, c in
                                         top_contributions(x, clf.coef_[p], vocab)))
        true_words = top_contributions(x, clf.coef_[t], vocab)
        log("실제 클래스 기여 단어: " + (", ".join(f"{w}({c:.2f})" for w, c in true_words) or "(없음)"))
    return wrong


def class_top_words(clf, vec, names, log, k=12):
    log("=== 카테고리별 가중치(계수)가 가장 큰 단어 ===")
    for c, name in enumerate(names):
        top = np.argsort(-clf.coef_[c])[:k]
        log(f"{name:>10s}: " + ", ".join(vec.vocab_[j] for j in top))


def preprocessing_ablation(corpus, train_idx, test_idx, y_train, y_test, seed, log):
    """같은 분할에서 전처리 설정만 바꿔 성능을 비교합니다."""
    log("=== 전처리 설정 비교 (같은 Train/Test 분할, 같은 모델) ===")
    variants = {
        "기본 파이프라인 (정제+불용어+표기 통합)": lambda t: normalize_tokens(tokenize(clean_text(t))),
        "불용어 제거 안 함": lambda t: normalize_tokens(tokenize(clean_text(t)), remove_stopwords=False),
        "표기 통합(동의어) 안 함": lambda t: normalize_tokens(tokenize(clean_text(t)), synonyms=False),
        "정제만 안 함 (공백 분할 + 불용어·길이 필터)": lambda t: normalize_tokens(raw_whitespace_tokenize(t)),
        "정제 없이 공백 분할만 (대소문자·구두점 유지)": raw_whitespace_tokenize,
    }
    log(f"{'설정':<40s} {'어휘 수':>8s} {'정확도':>8s} {'F1(macro)':>10s}")
    rows = []
    for name, fn in variants.items():
        toks = [fn(t) for t in corpus.texts]
        vec, clf, X_test, pred = train_eval([toks[i] for i in train_idx], [toks[i] for i in test_idx],
                                            y_train, y_test, seed)
        acc, f1 = accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro")
        rows.append((name, len(vec.vocab_), acc, f1))
        log(f"{name:<40s} {len(vec.vocab_):>8d} {acc:>8.4f} {f1:>10.4f}")
    return rows


def main():
    parser = argparse.ArgumentParser(description="TF-IDF 특성 기반 문서 분류 실험")
    parser.add_argument("--seed", type=int, default=42, help="Train/Test 분할 및 모델 시드 (기본 42)")
    parser.add_argument("--n-show", type=int, default=8, help="자세히 출력할 오분류 문서 수 (기본 8)")
    args = parser.parse_args()

    log = ReportLog("classification_log.txt" if args.seed == 42 else f"classification_log_seed{args.seed}.txt")
    mlog = ReportLog("misclassified_log.txt" if args.seed == 42 else f"misclassified_log_seed{args.seed}.txt")

    corpus = load_corpus()
    y = corpus.labels
    train_idx, test_idx = split_indices(y, args.seed)
    y_train, y_test = y[train_idx], y[test_idx]
    names = corpus.label_names_ko

    vec, clf, X_test, pred = train_eval([corpus.tokens[i] for i in train_idx],
                                        [corpus.tokens[i] for i in test_idx], y_train, y_test, args.seed)
    proba = clf.predict_proba(X_test)
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, average="macro")
    cm = confusion_matrix(y_test, pred)

    log("=== 분류 성능 평가 ===")
    log(f"모델: Logistic Regression (max_iter=2000, C=1.0, random_state={args.seed})")
    log(f"특성: 직접 구현 TF-IDF (raw TF, smooth_idf=True, norm='l2', min_df={MIN_DF}), "
        f"어휘 {len(vec.vocab_)}개 (학습 문서로만 fit)")
    log(f"데이터: Train {len(train_idx)} / Test {len(test_idx)} (8:2, stratify, random_state={args.seed})")
    log(f"카테고리: " + ", ".join(f"{n}({e})" for n, e in zip(names, corpus.label_names)))
    log()
    log(f"정확도: {acc:.4f}")
    log(f"F1-Score (macro): {f1:.4f}")
    log()
    log("카테고리별 성능:")
    log(classification_report(y_test, pred, target_names=corpus.label_names, digits=4))
    log("혼동 행렬 (행 = 실제, 열 = 예측):")
    log(" " * 20 + "".join(f"{n:>20s}" for n in corpus.label_names))
    for n, row in zip(corpus.label_names, cm):
        log(f"{n:>20s}" + "".join(f"{v:>20d}" for v in row))
    log()

    fig_path = os.path.join(FIG_DIR, "confusion_matrix.png" if args.seed == 42 else f"confusion_matrix_seed{args.seed}.png")
    plot_confusion(cm, names, acc, f1, fig_path)
    log(f"[그림] {os.path.relpath(fig_path)}")
    log()

    class_top_words(clf, vec, names, log)
    log()

    wrong = analyze_misclassified(corpus, test_idx, y_test, pred, proba, X_test, clf, vec, mlog, args.n_show)
    log(f"오분류 {len(wrong)}개 상세 분석은 {os.path.relpath(mlog.path)} 참고")
    short = sum(len(corpus.tokens[test_idx[i]]) <= 10 for i in wrong)
    log(f"  - 오분류 문서 중 토큰 10개 이하인 짧은 문서: {short}/{len(wrong)} "
        f"(테스트 전체에서는 {sum(len(corpus.tokens[i]) <= 10 for i in test_idx)}/{len(test_idx)})")
    log()

    preprocessing_ablation(corpus, train_idx, test_idx, y_train, y_test, args.seed, log)

    mlog.save()
    log.save()


if __name__ == "__main__":
    main()
