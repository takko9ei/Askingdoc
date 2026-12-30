import unittest

from src.retrieval.fusion import rrf_fuse
from src.retrieval.hit import Hit


class TestRrfFuse(unittest.TestCase):
    def setUp(self):
        self.k = 10
        self.dense = [
            Hit("dense", "Dense only", 1, 0.9, "p1"),
            Hit("shared", "Both lists", 2, 0.7, "p2"),
        ]
        self.sparse = [
            Hit("shared", "Both lists", 2, 8.0, "p2"),
            Hit("sparse", "Sparse only", 3, 5.0, "p3"),
        ]

    def test_shared_hit_ranks_first_with_both_contributions(self):
        fused = rrf_fuse(self.dense, self.sparse, self.k)

        self.assertEqual(fused[0].cid, "shared")
        self.assertAlmostEqual(fused[0].score, 1 / (self.k + 2) + 1 / (self.k + 1))

    def test_single_list_hits_use_their_own_rank(self):
        scores = {hit.cid: hit.score for hit in rrf_fuse(self.dense, self.sparse, self.k)}

        self.assertAlmostEqual(scores["dense"], 1 / (self.k + 1))
        self.assertAlmostEqual(scores["sparse"], 1 / (self.k + 2))

    def test_empty_lists(self):
        self.assertEqual(rrf_fuse([], [], self.k), [])

    def test_descending_scores_and_preserved_fields(self):
        fused = rrf_fuse(self.dense, self.sparse, self.k)

        self.assertGreater(fused[0].score, fused[1].score)
        self.assertGreater(fused[1].score, fused[2].score)
        self.assertEqual(
            [(h.cid, h.text, h.page_no, h.parent_id) for h in fused],
            [
                ("shared", "Both lists", 2, "p2"),
                ("dense", "Dense only", 1, "p1"),
                ("sparse", "Sparse only", 3, "p3"),
            ],
        )
