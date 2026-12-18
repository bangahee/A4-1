"""
eval_subject_queries.py
=======================
검색 평가 규모 확장: 손으로 만든 쿼리 20개 대신, 게시물 제목(Subject 줄) 1,587개를 쿼리로 씁니다.

왜 제목인가
  * 사람이 직접 쓴 짧은 문장이라 실제 검색어와 비슷합니다 ("Life on Mars.", "BGI Drivers for SVGA").
  * 각 제목은 그 글이 올라온 게시판(= 정답 주제)이 정해져 있어서 따로 정답을 만들 필요가 없습니다.
  * 쿼리를 제가 고르지 않으므로 "평가용 쿼리를 유리하게 골랐다"는 문제가 없습니다.

공정성 장치
  * 문서 본문은 머리글을 지운 상태라 제목 문자열이 본문에 그대로 들어 있지 않습니다.
  * 제목 앞의 "Re:" 등을 지운 같은 제목 = 같은 스레드로 보고, 쿼리를 만든 스레드의 글은
    검색 결과에서 모두 제외합니다 (자기 자신·답글을 찾는 것은 쉬우므로).
  * 스레드 하나당 쿼리 하나만 씁니다. 정답 주제는 스레드 글들의 다수 주제입니다.
  * 결과가 k개보다 적으면 부족분은 오답으로 셉니다 (bonus_bm25.py와 같은 규칙).
  * 95% 신뢰구간은 쿼리를 다시 뽑는 부트스트랩(2,000회, 시드 42)으로 계산합니다.

사용법:
    python eval_subject_queries.py    (→ reports/subject_query_eval_log.txt)
"""

import re
from collections import defaultdict

import numpy as np

from data import load_corpus
from data.newsgroups import CATEGORIES, DATA_HOME
from nlp.bm25 import BM25SearchEngine
from nlp.search import SearchEngine
from nlp.similarity import top_k
from report_log import ReportLog

K_LIST = (5, 10)
N_BOOT = 2000
SEED = 42
_PREFIX_RE = re.compile(r"^\s*(re|fwd?)\s*(\[\d+\])?\s*:\s*", re.I)


def clean_subject(raw_text):
    """머리글의 Subject 줄에서 Re:/Fwd: 접두어를 반복해서 지운 제목을 돌려줍니다."""
    m = re.search(r"^Subject:\s*(.*)$", raw_text, re.M)
    s = m.group(1) if m else ""
    while True:
        s2 = _PREFIX_RE.sub("", s)
        if s2 == s:
            return s.strip()
        s = s2


def load_subjects(corpus):
    """Corpus의 문서마다 원본 게시물의 제목을 찾아 돌려줍니다 (source_index로 연결)."""
    from sklearn.datasets import fetch_20newsgroups  # 데이터 다운로드에만 사용
    raw = fetch_20newsgroups(subset="all", categories=list(CATEGORIES), remove=(),
                             shuffle=False, data_home=DATA_HOME)
    return [clean_subject(raw.data[i]) for i in corpus.source_index]


def build_queries(corpus, subjects):
    """스레드(같은 제목)마다 쿼리 하나: (제목, 정답 주제, 스레드 문서 번호 배열)."""
    threads = defaultdict(list)
    for doc_id, s in enumerate(subjects):
        if s:
            threads[s.lower()].append(doc_id)
    queries = []
    for docs in threads.values():
        docs = np.array(docs)
        target = int(np.bincount(corpus.labels[docs]).argmax())
        queries.append((subjects[docs[0]], target, docs))
    return queries


def precision_per_query(engine, corpus, queries, ks=K_LIST):
    """쿼리마다 P@k (스레드 문서 제외, 점수 0 이하 제외, 부족분은 오답). {k: 배열}을 반환."""
    out = {k: np.empty(len(queries)) for k in ks}
    kmax = max(ks)
    for qi, (q, target, docs) in enumerate(queries):
        s = np.asarray(engine.scores(q), dtype=np.float64).copy()
        s[docs] = -np.inf
        top = [d for d in top_k(s, kmax) if s[d] > 0]
        hits = corpus.labels[top] == target if top else np.array([], dtype=bool)
        for k in ks:
            out[k][qi] = np.sum(hits[:k]) / k
    return out


def bootstrap_ci(values, rng):
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    means = values[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    log = ReportLog("subject_query_eval_log.txt")
    corpus = load_corpus()
    subjects = load_subjects(corpus)
    queries = build_queries(corpus, subjects)

    tfidf = SearchEngine(corpus.texts, tokens=corpus.tokens, min_df=3)
    vocab = tfidf.vectorizer.vocabulary_
    engines = [
        ("TF-IDF raw (제출 기본값)", tfidf),
        ("TF-IDF log", SearchEngine(corpus.texts, tokens=corpus.tokens, tf_mode="log", min_df=3)),
        ("BM25 (k1=1.5, b=0.75)", BM25SearchEngine(corpus.texts, tokens=corpus.tokens, vocabulary=vocab)),
    ]

    q_tokens = [tfidf.query_vector(q)[1] for q, _, _ in queries]
    known = [sum(t in vocab for t in toks) for toks in q_tokens]
    n_none = sum(1 for k in known if k == 0)
    per_topic = np.bincount([t for _, t, _ in queries], minlength=len(corpus.label_names))
    thread_sizes = np.array([len(d) for _, _, d in queries])

    log("=== 제목(Subject) 쿼리 평가 ===")
    log(f"문서 {len(corpus)}개 → 스레드(제목 기준) {len(queries)}개 = 쿼리 {len(queries)}개")
    log("주제별 쿼리 수: " + ", ".join(f"{corpus.label_names_ko[i]} {n}" for i, n in enumerate(per_topic)))
    log(f"스레드 크기: 평균 {thread_sizes.mean():.2f}, 최대 {thread_sizes.max()} "
        f"(스레드의 글은 모두 그 쿼리의 검색 결과에서 제외)")
    log(f"쿼리 길이(전처리 후 토큰): 평균 {np.mean([len(t) for t in q_tokens]):.2f}, "
        f"어휘에 아는 단어가 하나도 없는 쿼리 {n_none}개 ({n_none / len(queries):.1%}, 결과 0개 → 오답 처리)")
    log("예시 쿼리: " + " / ".join(f'"{q}"' for q, _, _ in queries[:5]))
    log()

    rng = np.random.default_rng(SEED)
    per_engine = {}
    log(f"{'방식':<26s} {'P@5':>6s} {'95% CI':>16s} {'P@10':>6s} {'95% CI':>16s}")
    for name, eng in engines:
        row = f"{name:<26s}"
        ps = precision_per_query(eng, corpus, queries)
        for k in K_LIST:
            p = ps[k]
            per_engine[(name, k)] = p
            lo, hi = bootstrap_ci(p, rng)
            row += f" {p.mean():>6.3f} [{lo:.3f}, {hi:.3f}]"
        log(row)
    log()

    log("=== 짝지은 차이 (같은 쿼리에서 방식 B − 방식 A, P@5) ===")
    base = per_engine[(engines[0][0], 5)]
    for name, _ in engines[1:]:
        d = per_engine[(name, 5)] - base
        lo, hi = bootstrap_ci(d, rng)
        verdict = "차이 있음 (구간이 0을 포함하지 않음)" if lo > 0 or hi < 0 else "차이가 있다고 말할 수 없음"
        log(f"{name:<26s} − TF-IDF raw: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] → {verdict}")
    log()

    log("=== 주제별 P@5 (TF-IDF raw / BM25) ===")
    labels_q = np.array([t for _, t, _ in queries])
    for i, nm in enumerate(corpus.label_names_ko):
        m = labels_q == i
        log(f"  {nm:<10s} {per_engine[(engines[0][0], 5)][m].mean():.3f} / "
            f"{per_engine[(engines[2][0], 5)][m].mean():.3f}  (쿼리 {m.sum()}개)")
    log()
    log("참고: 손으로 만든 쿼리 20개(bonus_bm25_log.txt)에서는 TF-IDF P@5 0.940, BM25 1.000이었습니다.")
    log("제목은 더 짧고 모호한 실제 검색어라 점수가 낮은 것이 자연스럽습니다. 20개 결과는 규모가 작아 낙관적입니다.")
    log.save()


if __name__ == "__main__":
    main()
