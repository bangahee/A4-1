"""
전처리, TF-IDF, 코사인 유사도, 검색, BM25, 역색인에 대한 단위 테스트입니다.
데이터셋을 내려받지 않고 손으로 계산할 수 있는 작은 예제만 사용합니다.

실행 방법:  python -m unittest discover tests -v
"""

import csv
import math
import os
import tempfile
import unittest

import numpy as np

from data.custom import check_dataset, load_csv
from data.newsgroups import build_corpus
from nlp.bm25 import BM25
from nlp.inverted_index import InvertedIndex
from nlp.preprocess import make_snippet, preprocess
from nlp.search import SearchEngine
from nlp.similarity import cosine_similarity, cosine_similarity_matrix, top_k
from nlp.tfidf import TfidfVectorizer, compute_idf, compute_tf

DOCS = [["apple", "banana"], ["apple", "cherry", "cherry"], ["banana", "banana", "durian"]]


class TestPreprocess(unittest.TestCase):
    def test_lowercase_punctuation_digits_stopwords(self):
        self.assertEqual(preprocess("The Space Shuttle launched in 1993!!"),
                         ["space", "shuttle", "launched"])

    def test_email_url_removed(self):
        self.assertEqual(preprocess("Mail me at john.doe@nasa.gov or see http://x.org/a"),
                         ["mail"])

    def test_possessive_and_contraction(self):
        # nasa's → nasa, don't → dont (불용어)
        self.assertEqual(preprocess("NASA's budget, don't cut it"), ["nasa", "budget", "cut"])

    def test_synonym_normalization(self):
        self.assertEqual(preprocess("the govt and the gov"), ["government", "government"])

    def test_length_filter(self):
        self.assertEqual(preprocess("x " + "a" * 25 + " ok fine"), ["fine"])

    def test_snippet_masks_contacts(self):
        s = make_snippet("call 555-123-4567 or mail jane@example.com now", 200)
        self.assertNotIn("jane@example.com", s)
        self.assertNotIn("555-123-4567", s)
        self.assertIn("[EMAIL]", s)
        self.assertIn("[PHONE]", s)


class TestTfidf(unittest.TestCase):
    def test_hand_computed_values(self):
        # 어휘(알파벳순): apple, banana, cherry, durian / N = 3
        # df = [2, 2, 1, 1] → idf = ln(4/3)+1, ln(4/3)+1, ln(4/2)+1, ln(4/2)+1
        vec = TfidfVectorizer(norm=None)
        X = vec.fit_transform(DOCS)
        self.assertEqual(vec.get_feature_names(), ["apple", "banana", "cherry", "durian"])
        i_common, i_rare = math.log(4 / 3) + 1, math.log(2) + 1
        expected = np.array([[i_common, i_common, 0, 0],
                             [i_common, 0, 2 * i_rare, 0],
                             [0, 2 * i_common, 0, i_rare]])
        np.testing.assert_allclose(X, expected, atol=1e-12)

    def test_l2_rows_have_unit_norm(self):
        X = TfidfVectorizer().fit_transform(DOCS)
        np.testing.assert_allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-12)

    def test_idf_without_smoothing(self):
        np.testing.assert_allclose(compute_idf([1, 3], 3, smooth=False),
                                   [math.log(3) + 1, 1.0])

    def test_tf_variants(self):
        counts = np.array([[1.0, 2.0, 0.0, 4.0]])
        np.testing.assert_allclose(compute_tf(counts, "log"), [[1, 1 + math.log(2), 0, 1 + math.log(4)]])
        np.testing.assert_allclose(compute_tf(counts, "binary"), [[1, 1, 0, 1]])
        np.testing.assert_allclose(compute_tf(counts, "double"), [[0.625, 0.75, 0, 1.0]])

    def test_min_df_filters_rare_terms(self):
        vec = TfidfVectorizer(min_df=2).fit(DOCS)
        self.assertEqual(vec.get_feature_names(), ["apple", "banana"])

    def test_transform_ignores_unknown_words(self):
        vec = TfidfVectorizer().fit(DOCS)
        X = vec.transform([["zebra", "apple"], ["zebra"]])
        self.assertAlmostEqual(np.linalg.norm(X[0]), 1.0)
        self.assertTrue(np.all(X[1] == 0))   # 모르는 단어뿐인 문서는 0 벡터 (NaN 아님)

    def test_matches_sklearn(self):
        from sklearn.feature_extraction.text import TfidfVectorizer as Sk
        for sub, smooth, norm in [(False, True, "l2"), (True, False, "l1"), (False, True, None)]:
            mine = TfidfVectorizer(tf_mode="log" if sub else "raw", smooth_idf=smooth, norm=norm)
            sk = Sk(analyzer=lambda d: d, sublinear_tf=sub, smooth_idf=smooth, norm=norm)
            np.testing.assert_allclose(mine.fit_transform(DOCS), sk.fit_transform(DOCS).toarray(), atol=1e-12)


class TestCosine(unittest.TestCase):
    def test_definition(self):
        q = np.array([1.0, 2.0, 0.0])
        D = np.array([[2.0, 4.0, 0.0], [0.0, 0.0, 5.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        sims = cosine_similarity(q, D)
        np.testing.assert_allclose(sims, [1.0, 0.0, 1 / math.sqrt(5), 0.0])

    def test_matrix_version_agrees(self):
        rng = np.random.default_rng(0)
        A, B = rng.random((4, 6)), rng.random((5, 6))
        S = cosine_similarity_matrix(A, B)
        for i in range(4):
            np.testing.assert_allclose(S[i], cosine_similarity(A[i], B))

    def test_top_k_order_and_ties(self):
        scores = np.array([0.2, 0.9, 0.5, 0.9, 0.1])
        np.testing.assert_array_equal(top_k(scores, 3), [1, 3, 2])   # 동점이면 doc_id 작은 쪽 먼저
        np.testing.assert_array_equal(top_k(scores, 10), [1, 3, 2, 0, 4])


class TestSearch(unittest.TestCase):
    TEXTS = ["The space shuttle launch was delayed by weather.",
             "The pitcher threw a perfect game last season.",
             "JPEG image compression and file formats.",
             "NASA plans another shuttle mission to the space station.",
             "Congress debated the tax plan of the president."]

    def test_search_returns_ranked_tuples(self):
        engine = SearchEngine(self.TEXTS, min_df=1)
        res = engine.search("space shuttle", topk=5)
        self.assertEqual({doc_id for _, doc_id, _ in res}, {0, 3})   # 공유 단어가 없는 문서는 제외
        scores = [s for s, _, _ in res]
        self.assertEqual(scores, sorted(scores, reverse=True))
        score, doc_id, snippet = res[0]
        self.assertIsInstance(score, float)
        self.assertIsInstance(doc_id, int)
        self.assertIsInstance(snippet, str)

    def test_oov_query_returns_nothing(self):
        self.assertEqual(SearchEngine(self.TEXTS, min_df=1).search("quarterback"), [])

    def test_inverted_index_matches_full_scan(self):
        engine = SearchEngine(self.TEXTS, min_df=1)
        index = InvertedIndex(engine.doc_matrix, engine.vectorizer.vocab_)
        for q in ["space shuttle", "tax plan president", "image file", "game season shuttle"]:
            qv, _, _ = engine.query_vector(q)
            full = [(round(s, 12), d) for s, d, _ in engine.search(q, topk=3)]
            inv = [(round(s, 12), d) for s, d in index.search_vector(qv, engine.vectorizer.vocab_, 3)[0]]
            inv_np = [(round(s, 12), d) for s, d in index.search_vector_numpy(qv, engine.vectorizer.vocab_, 3)[0]]
            self.assertEqual(full, inv)
            self.assertEqual(full, inv_np)


class TestBM25(unittest.TestCase):
    def test_hand_computed_score(self):
        k1, b = 1.5, 0.75
        model = BM25(DOCS, k1=k1, b=b)
        # 쿼리 "cherry": df=1, N=3 → idf = ln((3-1+0.5)/(1+0.5) + 1)
        idf = math.log((3 - 1 + 0.5) / 1.5 + 1)
        avgdl = (2 + 3 + 3) / 3
        tf, dl = 2, 3
        expected = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
        np.testing.assert_allclose(model.scores(["cherry"]), [0, expected, 0])

    def test_tf_saturation(self):
        # 같은 길이라면 tf가 10배여도 점수는 (k1+1)배를 넘지 못한다
        docs = [["x"] + ["pad"] * 19, ["x"] * 10 + ["pad"] * 10]
        s = BM25(docs).scores(["x"])
        self.assertLess(s[1] / s[0], 2.5)


class TestCustomData(unittest.TestCase):
    def _write_csv(self, rows):
        tmp = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8", newline="")
        w = csv.writer(tmp)
        w.writerow(["text", "label"])
        w.writerows(rows)
        tmp.close()
        self.addCleanup(os.remove, tmp.name)
        return tmp.name

    def test_load_csv_removes_missing_and_maps_labels(self):
        path = self._write_csv([["The shuttle launch", "space"], ["", "space"],
                                ["Home run in the ninth", "baseball"], ["no label here", ""],
                                ["the and of", "space"]])
        c = load_csv(path, "text", "label")
        self.assertEqual(c.label_names, ["baseball", "space"])         # 알파벳순 → 0, 1
        self.assertEqual(c.labels.tolist(), [1, 0])
        self.assertEqual(c.tokens, [["shuttle", "launch"], ["home", "run", "ninth"]])
        self.assertEqual((c.stats["n_empty_raw"], c.stats["n_no_label"],
                          c.stats["n_empty_after_preprocess"]), (1, 1, 1))

    def test_check_dataset_flags_wrong_language(self):
        c = build_corpus(["우주선이 발사되었다", "투수가 홈런을 맞았다"], [0, 1], ["a", "b"])
        warnings = " ".join(check_dataset(c))
        self.assertIn("빈 문서", warnings)
        self.assertIn("500", warnings)

    def test_custom_tokenizer_is_used(self):
        c = build_corpus(["우주선이 발사되었다"], [0], ["a"], tokenizer=str.split)
        self.assertEqual(c.tokens, [["우주선이", "발사되었다"]])


if __name__ == "__main__":
    unittest.main()
