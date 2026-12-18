"""
data/queries.py
===============
검색 성능을 정량적으로 비교하기 위한 "정답 카테고리가 있는" 영어 쿼리 20개입니다.
카테고리마다 5개씩, 그 주제의 사람이 실제로 검색할 법한 표현으로 직접 작성했습니다.

평가 지표 Precision@k: 상위 k개 결과 중 쿼리의 정답 카테고리에 속한 문서의 비율.
(문서 단위 정답(relevance) 레이블이 없으므로, 같은 카테고리면 관련 문서로 간주하는
근사 지표입니다.)
"""

LABELED_QUERIES = [
    ("jpeg image compression format", "comp.graphics"),
    ("3d rendering software", "comp.graphics"),
    ("convert gif to tiff", "comp.graphics"),
    ("polygon ray tracing algorithm", "comp.graphics"),
    ("vga graphics card driver", "comp.graphics"),
    ("pitcher home run season", "rec.sport.baseball"),
    ("world series champions", "rec.sport.baseball"),
    ("batting average stats", "rec.sport.baseball"),
    ("red sox yankees game", "rec.sport.baseball"),
    ("baseball hall of fame", "rec.sport.baseball"),
    ("space shuttle launch", "sci.space"),
    ("nasa moon mission", "sci.space"),
    ("orbit satellite earth", "sci.space"),
    ("mars probe spacecraft", "sci.space"),
    ("hubble telescope repair", "sci.space"),
    ("president clinton tax plan", "talk.politics.misc"),
    ("gun control batf waco", "talk.politics.misc"),
    ("gay rights military", "talk.politics.misc"),
    ("health care reform", "talk.politics.misc"),
    ("government spending deficit", "talk.politics.misc"),
]
