"""
bonus_bm25.py
=============
(보너스 2) 같은 쿼리에서 TF-IDF(코사인)와 BM25의 검색 결과를 비교합니다.

비교 내용
  1. 정답 쿼리 20개(data/queries.py)의 평균 P@5, P@10
  2. 두 방식의 상위 5개 결과가 얼마나 겹치는지 (Jaccard 대신 단순 겹침 개수)
  3. 상위 5개 문서의 평균 길이(토큰 수) — 길이 정규화 방식 차이 확인
  4. 대표 쿼리 3개의 상위 5개 결과 나란히 보기
  5. BM25의 b(길이 정규화 강도)를 0 / 0.75 / 1.0 으로 바꿨을 때의 변화

공정한 비교를 위해 BM25도 TF-IDF와 같은 어휘(min_df=3)를 사용합니다.

사용법:
    python bonus_bm25.py      (→ reports/bonus_bm25_log.txt)
"""

import numpy as np

from data import load_corpus
from data.queries import LABELED_QUERIES
from nlp.bm25 import BM25SearchEngine
from nlp.search import SearchEngine
from report_log import ReportLog

SHOW_QUERIES = ["space shuttle launch", "pitcher home run season", "president clinton tax plan"]


def precision_at(engine, corpus, k):
    ps = []
    for q, cat in LABELED_QUERIES:
        target = corpus.label_names.index(cat)
        res = engine.search(q, topk=k)
        hits = [corpus.labels[d] == target for _, d, _ in res]
        ps.append(sum(hits) / k)          # 결과가 k개보다 적으면 부족분은 오답 처리
    return float(np.mean(ps))


def main():
    log = ReportLog("bonus_bm25_log.txt")
    corpus = load_corpus()
    tfidf = SearchEngine(corpus.texts, tokens=corpus.tokens, min_df=3)
    vocab = tfidf.vectorizer.vocabulary_
    bm25 = BM25SearchEngine(corpus.texts, tokens=corpus.tokens, vocabulary=vocab)
    doc_len = np.array([len(t) for t in corpus.tokens])
    names = corpus.label_names_ko

    log("=== TF-IDF(코사인) vs BM25 (k1=1.5, b=0.75) ===")
    log(f"문서 {len(corpus)}개, 공통 어휘 {len(vocab)}개, 문서 평균 길이 {doc_len.mean():.1f} 토큰 "
        f"(중앙값 {np.median(doc_len):.0f})")
    log()
    log(f"{'방식':<16s} {'P@5':>6s} {'P@10':>6s}")
    for name, eng in [("TF-IDF (cosine)", tfidf), ("BM25", bm25)]:
        log(f"{name:<16s} {precision_at(eng, corpus, 5):>6.3f} {precision_at(eng, corpus, 10):>6.3f}")
    log()

    log("=== 쿼리별 상위 5개 비교 ===")
    log(f"{'쿼리':<32s} {'겹침':>4s} {'TF-IDF 평균길이':>14s} {'BM25 평균길이':>12s} {'TF-IDF P@5':>10s} {'BM25 P@5':>9s}")
    overlaps, len_t, len_b = [], [], []
    for q, cat in LABELED_QUERIES:
        target = corpus.label_names.index(cat)
        rt = [d for _, d, _ in tfidf.search(q, 5)]
        rb = [d for _, d, _ in bm25.search(q, 5)]
        ov = len(set(rt) & set(rb))
        overlaps.append(ov)
        lt, lb = doc_len[rt].mean(), doc_len[rb].mean()
        len_t.append(lt)
        len_b.append(lb)
        pt = np.mean(corpus.labels[rt] == target)
        pb = np.mean(corpus.labels[rb] == target)
        log(f"{q:<32s} {ov:>4d} {lt:>14.1f} {lb:>12.1f} {pt:>10.1f} {pb:>9.1f}")
    log(f"{'평균':<32s} {np.mean(overlaps):>4.1f} {np.mean(len_t):>14.1f} {np.mean(len_b):>12.1f}")
    log()

    for q in SHOW_QUERIES:
        log(f'=== 나란히 보기: "{q}" ===')
        for name, eng in [("TF-IDF", tfidf), ("BM25", bm25)]:
            log(f"[{name}]")
            for rank, (s, d, snip) in enumerate(eng.search(q, 5), 1):
                log(f"  {rank}. [{s:.3f}] doc_id={d:<5d} {names[corpus.labels[d]]:<8s} "
                    f"길이={doc_len[d]:<4d} \"{snip[:60]}\"")
        log()

    log("=== BM25 길이 정규화 강도 b 에 따른 변화 (k1=1.5) ===")
    log(f"{'b':>5s} {'P@5':>6s} {'상위5 평균길이':>14s}")
    for b in [0.0, 0.75, 1.0]:
        eng = BM25SearchEngine(corpus.texts, tokens=corpus.tokens, b=b, vocabulary=vocab)
        lens = [doc_len[[d for _, d, _ in eng.search(q, 5)]].mean() for q, _ in LABELED_QUERIES]
        log(f"{b:>5.2f} {precision_at(eng, corpus, 5):>6.3f} {np.mean(lens):>14.1f}")
    log.save()


if __name__ == "__main__":
    main()
