"""
nlp/preprocess.py
=================
원문 텍스트를 토큰 리스트로 바꾸는 전처리 파이프라인입니다.

    원문 ─▶ ① 정제(clean) ─▶ ② 토큰화(tokenize) ─▶ ③ 표기 통합(동의어) ─▶ ④ 불용어·길이 필터 ─▶ 토큰 리스트

설계 기준 (근거는 README "전처리 설계" 절 참고)
------------------------------------------------
① 정제
   * 소문자 변환: "Space"와 "space"는 같은 단어입니다. 대소문자가 다르다고 차원을
     나누면 같은 단어의 빈도가 흩어져 TF-IDF가 약해집니다.
   * URL·이메일 제거: 글마다 다른 문자열이라 거의 모두 df=1인 잡음이고, 이메일은
     개인정보이기도 합니다.
   * 소유격 's 제거, 아포스트로피 제거: "nasa's" → "nasa", "don't" → "dont"(불용어).
   * 영문자 이외(숫자·특수문자) 제거: 숫자는 "1993", "100" 처럼 주제와 무관하게
     모든 카테고리에 나타나고, 야구 타율 같은 숫자도 값이 매번 달라 단어로서
     재사용되지 않습니다. 하이픈·슬래시는 공백으로 바꿔 "e-mail" → "e", "mail".
② 토큰화
   * 영어는 단어 사이가 공백으로 구분되므로 정제 후 공백 기준 분할로 충분합니다.
     (한국어는 "우주선이", "우주선을"처럼 조사가 붙어 공백 분할만으로는 같은 단어가
     다른 토큰이 되므로 형태소 분석이 필요합니다. README 참고)
③ 표기 통합 (동의어 처리)
   * "govt"/"gov" → "government" 처럼 같은 단어의 축약·표기 변형만 통합합니다.
   * "car"/"automobile" 같은 의미적 동의어는 일부러 통합하지 않습니다.
     사전으로 모든 동의어를 덮을 수 없다는 점이 바로 BoW의 한계이기 때문입니다.
④ 필터
   * 불용어: 아래 STOPWORDS (기능어 + 이 데이터셋에서 모든 카테고리에 흔한 단어).
   * 길이 2 미만(한 글자 잔여물 "s", "e")과 20 초과(uuencode 등 깨진 문자열)는 제거.
"""

import re

# ---------------------------------------------------------------------------
# 불용어 목록
# ---------------------------------------------------------------------------
# (1) 영어 기능어: 관사, 대명사, 전치사, 접속사, 조동사, be/have/do 활용형 등.
#     문법적 역할만 하고 주제 정보가 없으며, 모든 문서에 자주 나타나 TF는 크고
#     IDF는 작습니다. 남겨 두면 벡터의 노름(norm)만 키우고 유사도를 흐립니다.
FUNCTION_WORDS = """
a about above after again against all am an and any are as at be because been
before being below between both but by can cannot could did do does doing down
during each few for from further had has have having he her here hers herself
him himself his how i if in into is it its itself just me more most my myself
no nor not now of off on once only or other our ours ourselves out over own
same she should so some such than that the their theirs them themselves then
there these they this those through to too under until up very was we were
what when where which while who whom why will with would you your yours
yourself yourselves
im ive id ill youre youve youd youll hes shes its were theyre theyve weve
isnt arent wasnt werent hasnt havent hadnt doesnt dont didnt wont wouldnt
shant shouldnt cant couldnt mustnt lets thats whats heres theres wheres
whos hows
also although always among another anyone anything anyway around away else
ever every everyone everything however may might must much never nothing
often perhaps quite rather really since still though thus upon us via whether
within without yet
""".split()

# (2) 이 데이터셋(뉴스그룹 게시물)에서 네 카테고리 모두에 흔한 단어.
#     게시판 말투("think", "know", "get")와 의미 없는 수량어("one", "two")로,
#     특정 주제를 가리키지 않습니다. 주제어("space", "game", "image",
#     "government")는 포함하지 않았습니다.
DOMAIN_STOPWORDS = """
like get got go going know think say said says see seem seems seemed make made
want well good way thing things lot lots even one two three first new many
use used using us anybody somebody someone something sure yes ok okay oh etc
article writes wrote post posted posting read reading question questions
""".split()

STOPWORDS = frozenset(FUNCTION_WORDS) | frozenset(DOMAIN_STOPWORDS)

# ---------------------------------------------------------------------------
# 표기 통합(동의어) 사전: 같은 단어의 축약·표기 변형만 대표형으로 바꿉니다.
# ---------------------------------------------------------------------------
SYNONYMS = {
    "govt": "government",
    "gov": "government",
    "gvt": "government",
    "pres": "president",
    "prez": "president",
    "img": "image",
    "imgs": "images",
    "pic": "picture",
    "pics": "pictures",
    "gfx": "graphics",
    "jpg": "jpeg",
    "tif": "tiff",
    "ss": "shuttle",       # sci.space에서 "SS"는 대부분 space shuttle/station 축약
    "mlb": "baseball",
}

MIN_TOKEN_LEN = 2
MAX_TOKEN_LEN = 20

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
_EMAIL_RE = re.compile(r"\S+@\S+")
_POSSESSIVE_RE = re.compile(r"'s\b")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")


def clean_text(text: str) -> str:
    """① 정제: 소문자화 → URL/이메일 제거 → 소유격·아포스트로피 제거 → 영문자 외 제거."""
    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _POSSESSIVE_RE.sub("", text)
    text = text.replace("'", "")
    text = _NON_ALPHA_RE.sub(" ", text)
    return text


def tokenize(text: str) -> list[str]:
    """② 토큰화: 공백 기준 분할 (정제된 영어 텍스트용)."""
    return text.split()


def normalize_tokens(tokens, remove_stopwords=True, synonyms=True):
    """③ 표기 통합 + ④ 불용어·길이 필터."""
    out = []
    for tok in tokens:
        if synonyms:
            tok = SYNONYMS.get(tok, tok)
        if not (MIN_TOKEN_LEN <= len(tok) <= MAX_TOKEN_LEN):
            continue
        if remove_stopwords and tok in STOPWORDS:
            continue
        out.append(tok)
    return out


def preprocess(text: str, remove_stopwords=True, synonyms=True) -> list[str]:
    """원문 한 개를 토큰 리스트로 변환합니다. (검색 쿼리에도 똑같이 적용)"""
    return normalize_tokens(tokenize(clean_text(text)),
                            remove_stopwords=remove_stopwords, synonyms=synonyms)


def raw_whitespace_tokenize(text: str) -> list[str]:
    """비교 실험용 기준선: 정제·불용어 처리 없이 공백으로만 자릅니다."""
    return text.split()


_MASK_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
_MASK_PHONE_RE = re.compile(r"\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b")


def make_snippet(text: str, length: int = 90) -> str:
    """검색 결과 표시용 스니펫. 공백을 한 칸으로 줄이고, 이메일·전화번호는 가립니다."""
    text = _MASK_EMAIL_RE.sub("[EMAIL]", text)
    text = _MASK_PHONE_RE.sub("[PHONE]", text)
    text = " ".join(text.split())
    return text if len(text) <= length else text[:length].rstrip() + "..."
