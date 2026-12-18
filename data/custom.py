"""
data/custom.py
==============
20 Newsgroups가 아닌 다른 데이터셋을 이 프로젝트에 넣기 위한 도구입니다.

    corpus = load_csv("my_reviews.csv", text_col="review", label_col="label")
    for warning in check_dataset(corpus):
        print(warning)
    engine = SearchEngine(corpus.texts, tokens=corpus.tokens)     # 검색
    # 분류: classify.train_eval(...)에 corpus.tokens / corpus.labels를 그대로 전달

필요한 데이터 형태
  * 문서 하나 = 문자열 하나, 레이블 하나 (CSV라면 텍스트 열 + 레이블 열)
  * 레이블은 문자열이어도 됩니다. 알파벳(가나다)순으로 정수 0, 1, 2, ...에 대응시킵니다.
  * 빈 텍스트, 빈 레이블, 전처리 후 토큰이 0개인 문서는 build_corpus()가 제거합니다.

언어가 다르면 tokenizer만 바꿉니다 (README "다른 데이터셋에 적용하기" 참고).
"""

import csv

import numpy as np

from data.newsgroups import Corpus, build_corpus
from nlp.preprocess import preprocess

MIN_DOCS = 500            # 미션 조건
MIN_DOCS_PER_CLASS = 10   # stratify 분할 후 테스트 세트에 클래스당 2개 이상 남도록 하는 최소치 (8:2 분할)


def load_csv(path, text_col, label_col, tokenizer=preprocess, encoding="utf-8", delimiter=",") -> Corpus:
    """CSV/TSV 파일을 Corpus로 불러옵니다. 레이블이 빈 칸인 행은 결측치로 제거합니다."""
    with open(path, encoding=encoding, newline="") as f:
        rows = list(csv.DictReader(f, delimiter=delimiter))
    if rows and (text_col not in rows[0] or label_col not in rows[0]):
        raise KeyError(f"열 이름을 확인하세요: {list(rows[0].keys())}")
    raw_labels = [(r.get(label_col) or "").strip() for r in rows]
    label_names = sorted({lab for lab in raw_labels if lab})
    to_id = {name: i for i, name in enumerate(label_names)}
    labels = [to_id[lab] if lab else None for lab in raw_labels]
    texts = [r.get(text_col) or "" for r in rows]
    return build_corpus(texts, labels, label_names, tokenizer)


def check_dataset(corpus: Corpus):
    """미션 조건과 실험이 제대로 돌아가기 위한 조건을 점검하고, 경고 문장 리스트를 반환합니다."""
    warnings = []
    n = len(corpus)
    counts = np.bincount(corpus.labels, minlength=len(corpus.label_names)) if n else np.array([])
    if n < MIN_DOCS:
        warnings.append(f"문서가 {n}개입니다. 미션 조건은 {MIN_DOCS}개 이상입니다.")
    if np.count_nonzero(counts) < 2:
        warnings.append("카테고리가 2개 미만이라 분류 문제가 되지 않습니다.")
    for name, c in zip(corpus.label_names, counts):
        if 0 < c < MIN_DOCS_PER_CLASS:
            warnings.append(f"'{name}' 카테고리 문서가 {c}개뿐입니다. 8:2 stratify 분할 시 테스트에 거의 남지 않습니다.")
    if counts.size and counts.min() > 0 and counts.max() / counts.min() > 3:
        warnings.append(f"클래스 불균형이 큽니다 (최대/최소 = {counts.max() / counts.min():.1f}배). "
                        "정확도보다 macro F1을 기준으로 보세요.")
    lengths = np.array([len(t) for t in corpus.tokens])
    if n and np.median(lengths) < 5:
        warnings.append(f"전처리 후 토큰 수 중앙값이 {np.median(lengths):.0f}개입니다. 토크나이저가 언어에 맞는지 "
                        "(예: 한국어인데 영어 전처리 사용) 확인하세요.")
    dropped = corpus.stats.get("n_empty_after_preprocess", 0)
    if corpus.stats.get("n_raw") and dropped / corpus.stats["n_raw"] > 0.2:
        warnings.append(f"전처리 후 빈 문서가 {dropped}개({dropped / corpus.stats['n_raw']:.0%})입니다. "
                        "토크나이저가 텍스트를 대부분 지우고 있습니다.")
    return warnings
