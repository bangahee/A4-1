"""
main.py
=======
TF-IDF + 코사인 유사도 문서 검색기의 명령줄(CLI) 진입점입니다. (미션 실행 방법 안 A)

검색할 때마다 전체 문서(3,607개)를 전처리하고 TF-IDF 색인을 새로 만듭니다
(노트북 CPU 기준 약 2초).

사용법:
    python main.py --query "space shuttle launch" --topk 5
    python main.py --query "jpeg image compression" --explain        # 1위 문서의 코사인 계산 과정 표시
    python main.py --query "space shuttle launch" --method bm25       # (보너스) BM25로 검색
    python main.py --demo                                             # 예시 쿼리 모음 실행 → reports/search_log.txt

함수로 사용하기 (미션 실행 방법 안 B):
    from main import build_engine
    engine = build_engine()
    engine.search("space shuttle launch", topk=5)   # -> List[(score, doc_id, text_snippet)]
"""

import argparse

from data import load_corpus
from nlp.bm25 import BM25SearchEngine
from nlp.search import SearchEngine
from report_log import ReportLog

DEMO_QUERIES = [
    "space shuttle launch",
    "jpeg image compression format",
    "pitcher home run season",
    "president clinton tax plan",
    "nasa moon mission",
    "3d rendering software",
]

_CORPUS = None


def get_corpus():
    global _CORPUS
    if _CORPUS is None:
        _CORPUS = load_corpus()
    return _CORPUS


def build_engine(method="tfidf"):
    """검색기를 만듭니다. method: "tfidf"(기본) 또는 "bm25"."""
    corpus = get_corpus()
    if method == "tfidf":
        return SearchEngine(corpus.texts, tokens=corpus.tokens, min_df=3)
    if method == "bm25":
        return BM25SearchEngine(corpus.texts, tokens=corpus.tokens)
    raise ValueError(f"알 수 없는 검색 방식: {method}")


def search(query: str, topk: int = 5, method: str = "tfidf"):
    """search(query: str) -> List[(score, doc_id, text_snippet)]"""
    return build_engine(method).search(query, topk=topk)


def print_results(engine, query, topk, out=print, explain=False):
    corpus = get_corpus()
    results = engine.search(query, topk=topk)
    out(f'Query: "{query}"')
    out(f"Top {topk} 결과:" if results else "결과 없음 (쿼리 단어가 어휘에 없거나 불용어뿐입니다)")
    for rank, (score, doc_id, snippet) in enumerate(results, 1):
        label = corpus.label_names_ko[corpus.labels[doc_id]]
        out(f'{rank}. [{score:.3f}] (doc_id={doc_id}, {label}) "{snippet}"')
    if explain and results and isinstance(engine, SearchEngine):
        out()
        out(f"=== 코사인 유사도 계산 과정 (1위 문서 doc_id={results[0][1]}) ===")
        for line in engine.explain(query, results[0][1]):
            out(line)
    return results


def main():
    parser = argparse.ArgumentParser(description="TF-IDF 코사인 유사도 문서 검색기 (20 Newsgroups)")
    parser.add_argument("--query", type=str, help="검색할 문장 (영어)")
    parser.add_argument("--topk", type=int, default=5, help="반환할 문서 수 (기본 5)")
    parser.add_argument("--method", choices=["tfidf", "bm25"], default="tfidf",
                        help="검색 방식 (기본 tfidf, bm25는 보너스)")
    parser.add_argument("--explain", action="store_true", help="1위 문서의 코사인 유사도 계산 과정 출력")
    parser.add_argument("--demo", action="store_true", help="예시 쿼리 모음을 실행하고 reports/search_log.txt에 저장")
    args = parser.parse_args()

    if not args.query and not args.demo:
        parser.error("--query 또는 --demo 중 하나를 지정하세요.")

    engine = build_engine(args.method)
    print(f"[색인] 문서 {len(engine.texts)}개, 방식={args.method}"
          + (f", 어휘 {len(engine.vectorizer.vocab_)}개" if args.method == "tfidf" else ""))
    print()

    if args.query:
        print("=== 검색 결과 ===")
        print_results(engine, args.query, args.topk, explain=args.explain)

    if args.demo:
        log = ReportLog(f"search_log{'_bm25' if args.method == 'bm25' else ''}.txt")
        log(f"=== 검색 결과 (방식: {args.method}, 문서 {len(engine.texts)}개) ===")
        for i, q in enumerate(DEMO_QUERIES):
            log()
            print_results(engine, q, args.topk, out=log, explain=(i == 0 and args.method == "tfidf"))
        log.save()


if __name__ == "__main__":
    main()
