"""Kiểm thử metrics.py bằng dữ liệu giả + đối chiếu seqeval (nếu có cài).
    python -m pytest tests/tests_metrics.py       (hoặc: python -m unittest tests.tests_metrics)
"""
import random
import unittest

from src.common.metrics import compute_metrics, extract_entities, to_latex_table

GOLD = [["B-PER", "I-PER", "O", "B-LOC"],      # 2 thực thể
        ["O", "B-ORG", "I-ORG", "O"]]          # 1 thực thể
PRED = [["B-PER", "I-PER", "O", "O"],          # PER đúng, LOC bỏ sót
        ["O", "B-ORG", "O", "B-LOC"]]          # ORG sai biên, LOC thừa


class TestMetrics(unittest.TestCase):
    def test_extract_entities(self):
        self.assertEqual(extract_entities(["O", "B-LOC", "I-LOC", "O", "B-PER"]),
                         {(1, 3, "LOC"), (4, 5, "PER")})
        self.assertEqual(extract_entities(["I-LOC", "I-LOC"]), {(0, 2, "LOC")})                # I- đầu câu
        self.assertEqual(extract_entities(["B-LOC", "I-PER"]), {(0, 1, "LOC"), (1, 2, "PER")})  # I- khác loại
        self.assertEqual(extract_entities(["B-LOC", "B-LOC"]), {(0, 1, "LOC"), (1, 2, "LOC")})
        self.assertEqual(extract_entities(["B-SYMPTOM_AND_DISEASE", "I-SYMPTOM_AND_DISEASE"]),
                         {(0, 2, "SYMPTOM_AND_DISEASE")})

    def test_hand_computed_example(self):
        r = compute_metrics(GOLD, PRED)
        o = r["overall"]
        self.assertEqual((o["tp"], o["fp"], o["fn"]), (1, 2, 2))
        self.assertAlmostEqual(o["precision"], 1 / 3, delta=1e-9)
        self.assertAlmostEqual(o["recall"], 1 / 3, delta=1e-9)
        self.assertEqual(r["per_type"]["PER"]["f1"], 1.0)
        self.assertEqual(r["per_type"]["LOC"]["f1"], 0.0)
        self.assertEqual(r["per_type"]["ORG"]["f1"], 0.0)
        self.assertTrue(to_latex_table({"Demo": r}).strip())

    def test_perfect_and_empty(self):
        # Dự đoán hoàn hảo -> F1 = 1; không có thực thể nào -> 0 (không chia cho 0)
        self.assertEqual(compute_metrics(GOLD, GOLD)["overall"]["f1"], 1.0)
        self.assertEqual(compute_metrics([["O", "O"]], [["O", "O"]])["overall"]["f1"], 0.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            compute_metrics([["O"]], [["O", "O"]])
        with self.assertRaises(ValueError):
            compute_metrics([["O"]], [])

    def test_matches_seqeval_on_random_data(self):
        try:
            from seqeval.metrics import f1_score, precision_score, recall_score
        except ImportError:
            self.skipTest("chưa cài seqeval")
        rng = random.Random(0)
        types = ["PER", "LOC", "ORG", "SYMPTOM_AND_DISEASE"]
        tags = [f"{p}-{t}" for p in "BI" for t in types]

        def rand_seq(n):
            return [rng.choice(["O", "O"] + tags) for _ in range(n)]

        G = [rand_seq(rng.randint(1, 15)) for _ in range(2000)]
        P = [[t if rng.random() < .6 else rng.choice(["O"] + tags) for t in g] for g in G]
        mine = compute_metrics(G, P)["overall"]
        # cả trường hợp I- không có B- đứng trước
        for name, fn, key in [("P", precision_score, "precision"), ("R", recall_score, "recall"),
                              ("F1", f1_score, "f1")]:
            self.assertAlmostEqual(fn(G, P), mine[key], delta=1e-9, msg=name)


if __name__ == "__main__":
    unittest.main()
