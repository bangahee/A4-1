"""
bow_limits.py
=============
BoW(Bag of Words) 기반 TF-IDF의 한계를 실제 이 프로젝트의 벡터화기·분류기로
재현합니다. 모든 숫자는 실행 결과이며, 지어낸 예시가 아닙니다.

    [문제 1] 어순 무시        : 단어 순서만 다른 두 문장 → 같은 벡터
    [문제 2] 부정어 소실      : "not"은 불용어 → 긍정/부정 문장이 같은 벡터
    [문제 3] 동음이의어       : "space"(우주/수학 공간/디스크 공간), "bat", "pitch"
    [문제 4] 동의어           : "car"와 "automobile", "picture"와 "image"는 서로 다른 축 → 유사도 0
    [문제 5] 어휘 밖 단어(OOV): 학습 어휘에 없는 단어는 버려짐

사용법:
    python bow_limits.py       (→ reports/bow_limits_log.txt)
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

from classify import split_indices
from data import load_corpus
from nlp.preprocess import preprocess
from nlp.similarity import cosine_similarity_matrix
from nlp.tfidf import TfidfVectorizer
from report_log import ReportLog

log = ReportLog("bow_limits_log.txt")


def main():
    corpus = load_corpus()
    train_idx, _ = split_indices(corpus.labels, 42)
    vec = TfidfVectorizer(min_df=3)
    X_train = vec.fit_transform([corpus.tokens[i] for i in train_idx])
    clf = LogisticRegression(max_iter=2000, random_state=42).fit(X_train, corpus.labels[train_idx])
    names = corpus.label_names_ko

    def vecs(sentences):
        return vec.transform([preprocess(s) for s in sentences])

    def cos(a, b):
        return float(cosine_similarity_matrix(vecs([a]), vecs([b]))[0, 0])

    def predict(s):
        p = clf.predict_proba(vecs([s]))[0]
        c = int(np.argmax(p))
        return f"{names[c]} ({p[c]:.2f})"

    log("=== BoW 한계 분석 (학습 문서 2,885개로 fit한 TF-IDF + 로지스틱 회귀) ===")
    log()

    log("[문제 1: 어순 무시]")
    a, b = "the pitcher hit the batter", "the batter hit the pitcher"
    log(f'"{a}" vs "{b}"')
    log(f"  토큰: {preprocess(a)} vs {preprocess(b)}")
    log(f"  코사인 유사도 = {cos(a, b):.4f}, 벡터 완전히 동일: {np.array_equal(vecs([a]), vecs([b]))}")
    log("  → 누가 누구를 맞혔는지(주어/목적어)가 사라집니다. BoW는 단어의 '집합'만 봅니다.")
    log()

    log("[문제 2: 부정어 소실 (불용어 제거의 부작용)]")
    a, b = "the shuttle launch was a success", "the shuttle launch was not a success"
    log(f'"{a}" vs "{b}"')
    log(f"  토큰: {preprocess(a)} vs {preprocess(b)}")
    log(f"  코사인 유사도 = {cos(a, b):.4f}")
    log("  → 'not'이 불용어라 제거되어 정반대 의미가 같은 벡터가 됩니다. 불용어를 남겨도")
    log("    'not'과 'success'의 관계(수식 범위)는 BoW로 표현할 수 없습니다.")
    log()

    log("[문제 3: 동음이의어 — 같은 철자, 다른 의미]")
    log("  단어마다 카테고리별 계수(가중치)가 하나씩만 있습니다:")
    log("  " + " " * 8 + "".join(f"{n:>10s}" for n in names))
    for w in ["space", "pitch", "launch", "strike"]:
        j = vec.vocabulary_[w]
        log(f"  {w:>8s}" + "".join(f"{clf.coef_[c, j]:>+12.2f}" for c in range(len(names))))
    for s, meaning in [("disk space for files", "디스크 공간 → 정답은 컴퓨터"),
                       ("a vector space has a basis", "수학의 벡터 공간 → 우주와 무관"),
                       ("his sales pitch was rejected", "영업 제안(pitch) → 야구와 무관"),
                       ("the launch of the new software product", "제품 출시(launch) → 정답은 컴퓨터"),
                       ("the strike was called by the union", "노조 파업(strike) → 야구와 무관"),
                       ("I need more disk space for my image files", "디스크 공간, 단 'image'·'files'가 함께 있음")]:
        log(f'  "{s}"  ({meaning})')
        log(f"    → 예측: {predict(s)}")
    log("  → 'space'·'launch'는 우주, 'pitch'·'strike'는 야구 쪽 계수가 커서, 다른 의미로 쓰여도")
    log("    그 카테고리로 끌려갑니다. 마지막 문장은 맞혔지만 문맥을 이해해서가 아니라 'image'·'files'의")
    log("    계수 합이 'space'보다 컸을 뿐입니다. 단어 하나에 축이 하나뿐이라 의미 구분이 불가능합니다.")
    log("    (classify.py 오분류 케이스 8의 \"3-space\"가 실제 테스트 데이터에서 같은 이유로 틀린 사례)")
    log()

    log("[문제 4: 동의어 — 다른 철자, 같은 의미]")
    for a, b in [("car", "automobile"), ("picture", "image"), ("spaceship", "spacecraft")]:
        in_vocab = [w for w in (a, b) if w in vec.vocabulary_]
        log(f'  "{a}" vs "{b}": 코사인 유사도 = {cos(a, b):.4f}  (어휘에 있는 단어: {in_vocab})')
    log("  → 의미가 같아도 서로 다른 차원(축)이므로 내적이 0입니다. 'picture'로 검색하면")
    log("    'image'만 쓴 문서는 찾지 못합니다. 표기 통합 사전으로는 일부만 해결됩니다.")
    log()

    log("[문제 5: 어휘 밖 단어(OOV)]")
    for s in ["covid vaccine smartphone", "quarterback touchdown"]:
        toks = preprocess(s)
        oov = [t for t in toks if t not in vec.vocabulary_]
        log(f'  "{s}" → 토큰 {toks}, 어휘에 없는 단어 {oov}, 벡터 노름 = '
            f"{np.linalg.norm(vecs([s])[0]):.1f}")
    log("  → 1993년 게시물로 만든 어휘에는 새 단어가 없어 쿼리 벡터가 0이 되고 검색 결과도 없습니다.")
    log("    (미식축구 용어처럼 '비슷한 주제'라는 사실조차 알 수 없습니다.)")
    log.save()


if __name__ == "__main__":
    main()
