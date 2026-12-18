"""
data/newsgroups.py
==================
20 Newsgroups 데이터셋 중 4개 카테고리를 불러와 전처리까지 마친 말뭉치(Corpus)를
만듭니다.

데이터셋 선택 근거
  * 공개 데이터셋: 1990년대 Usenet 공개 게시물을 모은 연구용 말뭉치로, scikit-learn 내장 다운로더로
    받습니다. 별도의 라이선스 파일은 없지만 연구·교육용 벤치마크로 널리 배포·사용됩니다.
    원문은 저장소에 재배포하지 않습니다 (.gitignore의 datasets/).
  * 서로 주제가 뚜렷한 4개 카테고리 → 분류 문제 (미션 조건: 2개 이상)
  * 약 3,600개 문서 (미션 조건: 500개 이상)

개인정보 처리
  * remove=('headers', 'footers', 'quotes')로 작성자 이름·이메일이 담긴 헤더,
    서명(footer), 인용문을 제거합니다. 헤더를 남기면 분류기가 "Newsgroups:" 줄을
    보고 정답을 맞히는 부정행위(데이터 누수)도 생깁니다.
  * 본문에 남은 이메일·URL은 전처리에서 제거하고, 화면에 보이는 스니펫에서는
    이메일·전화번호를 [EMAIL]/[PHONE]으로 가립니다.

결측치 처리
  * 원문이 비어 있거나(헤더 제거 후 내용이 없는 글), 전처리 후 토큰이 하나도
    남지 않는 문서는 제거합니다.

데이터는 첫 실행 시 ./datasets/ 에 내려받으며(약 14 MB), git에는 커밋하지 않습니다.
"""

import os
from dataclasses import dataclass, field

import numpy as np

from nlp.preprocess import preprocess

CATEGORIES = ["comp.graphics", "rec.sport.baseball", "sci.space", "talk.politics.misc"]
LABEL_KO = {
    "comp.graphics": "컴퓨터 그래픽스",
    "rec.sport.baseball": "야구",
    "sci.space": "우주",
    "talk.politics.misc": "정치",
}
DATA_HOME = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets")


@dataclass
class Corpus:
    texts: list            # 원문 (스니펫 표시용)
    tokens: list           # 전처리된 토큰 리스트
    labels: np.ndarray     # 정수 레이블
    label_names: list      # 레이블 이름 (영문)
    source_index: np.ndarray  # 원본 데이터에서의 원래 위치 (추적용)
    stats: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.texts)

    @property
    def label_names_ko(self):
        return [LABEL_KO.get(n, n) for n in self.label_names]


def build_corpus(raw_texts, raw_labels, label_names, tokenizer=preprocess, source_index=None) -> Corpus:
    """원문·레이블 리스트에서 결측치를 제거하고 전처리한 Corpus를 만듭니다 (데이터셋과 무관).

    제거 대상: 원문이 비었거나 공백뿐인 문서, 레이블이 없는(None) 문서, 전처리 후 토큰이 0개인 문서.
    다른 데이터셋도 이 함수만 거치면 검색기·분류 실험을 그대로 쓸 수 있습니다 (data/custom.py 참고).
    """
    n_raw = len(raw_texts)
    texts, tokens, labels, src = [], [], [], []
    n_empty_raw = n_no_label = n_empty_tok = 0
    for i, (text, label) in enumerate(zip(raw_texts, raw_labels)):
        if label is None:
            n_no_label += 1
            continue
        if not isinstance(text, str) or not text.strip():
            n_empty_raw += 1
            continue
        toks = tokenizer(text)
        if not toks:
            n_empty_tok += 1
            continue
        texts.append(text)
        tokens.append(toks)
        labels.append(int(label))
        src.append(i if source_index is None else source_index[i])

    stats = {"n_raw": n_raw, "n_empty_raw": n_empty_raw, "n_no_label": n_no_label,
             "n_empty_after_preprocess": n_empty_tok, "n_docs": len(texts)}
    return Corpus(texts, tokens, np.array(labels, dtype=np.int64), list(label_names),
                  np.array(src, dtype=np.int64), stats)


def load_corpus(categories=CATEGORIES, tokenizer=preprocess, verbose=False) -> Corpus:
    """20 Newsgroups를 불러오고, 결측치를 제거하고, 전처리한 Corpus를 반환합니다.

    doc_id는 반환된 Corpus 안에서의 위치(0, 1, 2, ...)입니다.
    categories를 바꾸면 20개 뉴스그룹 중 다른 조합으로도 같은 실험을 할 수 있습니다.
    """
    from sklearn.datasets import fetch_20newsgroups  # 데이터 다운로드에만 사용

    raw = fetch_20newsgroups(subset="all", categories=list(categories),
                             remove=("headers", "footers", "quotes"),
                             shuffle=False, data_home=DATA_HOME)
    corpus = build_corpus(raw.data, list(raw.target), raw.target_names, tokenizer)
    if verbose:
        s = corpus.stats
        print(f"원본 문서 {s['n_raw']}개 → 빈 문서 {s['n_empty_raw']}개, 전처리 후 빈 문서 "
              f"{s['n_empty_after_preprocess']}개 제거 → {len(corpus)}개 사용")
    return corpus
