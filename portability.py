"""
portability.py
==============
이 검색·분류 파이프라인이 "다른 데이터"에도 코드 수정 없이 동작하는지 확인합니다.

  [A] 20 Newsgroups의 다른 4개 카테고리 조합 (주제가 겹치는 정도가 다른 데이터)
  [B] 주제가 매우 가까운 2개 카테고리 (PC 하드웨어 vs 맥 하드웨어) — 어려운 경우
  [C] CSV 파일 경로: 기본 데이터셋을 CSV로 저장했다가 load_csv()로 다시 읽어도 결과가 같은지
  [D] 언어가 다른 데이터(한국어)를 영어 전처리에 넣으면 무엇이 깨지는지, check_dataset()이 잡아내는지

모든 실험은 classify.py와 같은 설정입니다: TF-IDF(raw, smooth, L2, min_df=3),
LogisticRegression, 8:2 stratify 분할, 시드 42.

사용법:
    python portability.py      (→ reports/portability_log.txt)
"""

import csv
import os
import re
import tempfile

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from classify import split_indices, train_eval
from data import load_corpus
from data.custom import check_dataset, load_csv
from data.newsgroups import build_corpus
from nlp.preprocess import preprocess
from nlp.similarity import cosine_similarity_matrix, top_k
from nlp.tfidf import TfidfVectorizer
from report_log import ReportLog

log = ReportLog("portability_log.txt")
SEED = 42

DATASETS = [
    ("기본 (제출 데이터)", ["comp.graphics", "rec.sport.baseball", "sci.space", "talk.politics.misc"]),
    ("[A] 다른 4개 주제", ["rec.autos", "sci.med", "comp.sys.mac.hardware", "talk.religion.misc"]),
    ("[B] 가까운 2개 주제", ["comp.sys.ibm.pc.hardware", "comp.sys.mac.hardware"]),
]


def evaluate(corpus):
    """분류 정확도·F1과 문서→문서 검색 P@5."""
    train_idx, test_idx = split_indices(corpus.labels, SEED)
    y_tr, y_te = corpus.labels[train_idx], corpus.labels[test_idx]
    tr = [corpus.tokens[i] for i in train_idx]
    te = [corpus.tokens[i] for i in test_idx]
    vec, _, _, pred = train_eval(tr, te, y_tr, y_te, SEED)
    acc = accuracy_score(y_te, pred)
    f1 = f1_score(y_te, pred, average="macro")
    v = TfidfVectorizer(min_df=3)
    S = cosine_similarity_matrix(v.fit(tr).transform(te), v.transform(tr))
    p5 = float(np.mean([np.mean(y_tr[top_k(S[i], 5)] == y_te[i]) for i in range(len(te))]))
    return acc, f1, p5, len(vec.vocab_)


def section_datasets():
    log("=== [A][B] 다른 카테고리 조합 (코드 수정 없이 load_corpus(categories=...)만 변경) ===")
    log(f"{'데이터':<18s} {'문서':>5s} {'제거':>4s} {'어휘':>6s} {'정확도':>7s} {'F1':>7s} {'문서→문서 P@5':>13s}")
    for name, cats in DATASETS:
        c = load_corpus(categories=cats)
        s = c.stats
        acc, f1, p5, vsize = evaluate(c)
        removed = s["n_empty_raw"] + s["n_empty_after_preprocess"]
        log(f"{name:<18s} {len(c):>5d} {removed:>4d} {vsize:>6d} {acc:>7.4f} {f1:>7.4f} {p5:>13.4f}")
        log(f"{'':<18s} 카테고리: {', '.join(cats)}")
        for w in check_dataset(c):
            log(f"{'':<18s} 점검 경고: {w}")
    log()


def section_csv():
    log("=== [C] CSV 파일로 불러오기 (load_csv) ===")
    base = load_corpus()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "docs.csv")
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["text", "label"])
            for text, lab in zip(base.texts, base.labels):
                w.writerow([text, base.label_names[lab]])
            w.writerow(["", "sci.space"])                 # 결측: 빈 텍스트
            w.writerow(["a post without a label", ""])    # 결측: 빈 레이블
        c = load_csv(path, text_col="text", label_col="label")
    log(f"CSV 행 {c.stats['n_raw']}개 → 빈 텍스트 {c.stats['n_empty_raw']}개, 빈 레이블 {c.stats['n_no_label']}개 제거 "
        f"→ {len(c)}개 (원래 Corpus {len(base)}개)")
    same_tokens = c.tokens == base.tokens and np.array_equal(c.labels, base.labels)
    a1, f1a, _, _ = evaluate(base)
    a2, f1b, _, _ = evaluate(c)
    log(f"토큰·레이블 동일: {same_tokens}, 정확도 {a1:.4f} vs {a2:.4f}, F1 {f1a:.4f} vs {f1b:.4f}")
    log()


KOREAN_DOCS = [
    ("우주선이 발사대에서 성공적으로 발사되었다", "우주"),
    ("우주선을 발사하는 일정이 연기되었다", "우주"),
    ("우주선은 궤도에 진입했다", "우주"),
    ("투수가 홈런을 맞았다", "야구"),
    ("투수는 이번 시즌 최고의 성적을 냈다", "야구"),
    ("투수를 교체한 감독의 판단이 옳았다", "야구"),
]


def korean_whitespace(text):
    """한글을 남기고 공백으로 자르는 단순 토크나이저 (형태소 분석 없음, 비교용)."""
    return re.sub(r"[^가-힣a-z\s]", " ", text.lower()).split()


def section_language():
    log("=== [D] 언어가 다른 데이터: 한국어 문장 6개 (예시로 직접 작성) ===")
    texts = [t for t, _ in KOREAN_DOCS]
    names = sorted({lab for _, lab in KOREAN_DOCS})
    labels = [names.index(lab) for _, lab in KOREAN_DOCS]
    c = build_corpus(texts, labels, names, tokenizer=preprocess)
    log(f"영어 전처리(preprocess): 남은 문서 {len(c)}/{len(texts)}개, 예: preprocess('{texts[0]}') = {preprocess(texts[0])}")
    for w in check_dataset(c):
        log(f"  점검 경고: {w}")
    c2 = build_corpus(texts, labels, names, tokenizer=korean_whitespace)
    log(f"한글 유지 + 공백 분할: 남은 문서 {len(c2)}/{len(texts)}개")
    for t in texts[:3]:
        log(f"  {korean_whitespace(t)}")
    v = TfidfVectorizer().fit(c2.tokens)
    X = v.transform(c2.tokens)
    log(f"  어휘 {len(v.vocab_)}개 중 '우주선'으로 시작하는 토큰: "
        f"{[w for w in v.vocab_ if w.startswith('우주선')]}")
    log(f"  같은 주제인 문서 0과 1의 코사인 유사도: {float(X[0] @ X[1]):.4f} (공유 토큰 없음)")
    log("  → 조사(이/을/은)가 붙은 어절이 서로 다른 토큰이 되어 같은 단어가 연결되지 않습니다.")
    log("    한국어는 형태소 분석기(KoNLPy Okt/Mecab)로 '우주선 + 이'처럼 나눈 뒤 명사만 남기는 tokenizer를")
    log("    build_corpus(..., tokenizer=...)와 SearchEngine(..., tokenizer=...)에 넘기면 됩니다.")


def main():
    section_datasets()
    section_csv()
    section_language()
    log.save()


if __name__ == "__main__":
    main()
