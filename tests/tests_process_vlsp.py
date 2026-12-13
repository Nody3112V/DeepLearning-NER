"""
tests_process_vlsp.py - Bộ kiểm định chất lượng tiền xử lý tập dữ liệu VLSP 2016.

Kiểm tra:
  1. sanitize_bio_sequence: sửa I- mồ côi đầu câu, sau O, sai loại, tiền tố lạ.
  2. word_to_syllables: tách từ nối '_' sang âm tiết và bảo toàn 100% thực thể.
  3. parse_conll_file & process_vlsp_dataset: chạy khép kín trên TemporaryDirectory.
  4. Kiểm định toàn vẹn dữ liệu đã xử lý (nếu có sẵn data/processed/vlsp):
     tokens == tags, nhãn hợp lệ, ID duy nhất, chuỗi BIO chặt, bảo toàn thực thể, tập tách biệt.
"""
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from src.common.schema import TAG_SETS, load_jsonl
from src.data_prep.process_vlsp import (
    count_entities,
    parse_conll_file,
    process_vlsp_dataset,
    sanitize_bio_sequence,
    word_to_syllables,
)

PROCESSED_BASE = Path("data/processed/vlsp")


class TestProcessVLSP(unittest.TestCase):
    def test_sanitize_bio_sequence(self) -> None:
        raw = ["I-PER", "I-PER", "O", "I-LOC", "B-ORG", "I-MISC", "X-BAD", "UNKNOWN"]
        fixed, num_fixed = sanitize_bio_sequence(raw)
        self.assertEqual(
            fixed,
            ["B-PER", "I-PER", "O", "B-LOC", "B-ORG", "B-MISC", "B-BAD", "O"],
        )
        self.assertEqual(num_fixed, 3)

    def test_word_to_syllables_preserves_entities(self) -> None:
        tokens = ["Ông", "Nguyễn_Văn_A", "tại", "Hà_Nội", "."]
        tags = ["O", "B-PER", "O", "B-LOC", "O"]
        syl_toks, syl_tags = word_to_syllables(tokens, tags)
        self.assertEqual(syl_toks, ["Ông", "Nguyễn", "Văn", "A", "tại", "Hà", "Nội", "."])
        self.assertEqual(syl_tags, ["O", "B-PER", "I-PER", "I-PER", "O", "B-LOC", "I-LOC", "O"])
        self.assertEqual(count_entities(tags), count_entities(syl_tags))

    def test_parse_conll_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "sample.txt"
            p.write_text("Hà_Nội\tB-LOC\nđẹp\tO\n\nNam\tB-PER\n", encoding="utf-8")
            sents = parse_conll_file(p)
            self.assertEqual(
                sents,
                [(["Hà_Nội", "đẹp"], ["B-LOC", "O"]), (["Nam"], ["B-PER"])],
            )

    def test_process_vlsp_dataset_in_tempdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_dir = tmp / "raw"
            out_dir = tmp / "processed"
            raw_dir.mkdir()
            for split, body in (
                ("train", "Ông\tO\nNguyễn_A\tB-PER\n\n"),
                ("dev", "Ở\tO\nHà_Nội\tI-LOC\n\n"),
                ("test", "Bộ_Y_tế\tB-ORG\n.\tO\n\n"),
            ):
                (raw_dir / f"{split}.txt").write_text(body, encoding="utf-8")

            stats_json = tmp / "vlsp_stats.json"
            stats_md = tmp / "vlsp_stats.md"
            stats = process_vlsp_dataset(
                raw_dir=raw_dir,
                out_dir=out_dir,
                stats_json=stats_json,
                stats_md=stats_md,
            )
            self.assertTrue(stats_json.exists())
            self.assertTrue(stats_md.exists())
            self.assertEqual(stats["word"]["dev"]["bio_fixes"], 1)
            dev_syl = list(load_jsonl(str(out_dir / "syllable" / "dev.jsonl")))
            self.assertEqual(dev_syl[0].tokens, ["Ở", "Hà", "Nội"])
            self.assertEqual(dev_syl[0].tags, ["O", "B-LOC", "I-LOC"])

    def test_processed_vlsp_dataset_integrity_if_present(self) -> None:
        if not (PROCESSED_BASE / "word" / "test.jsonl").exists():
            self.skipTest("Chưa có dữ liệu data/processed/vlsp cục bộ.")

        valid_tags = TAG_SETS.get("vlsp")
        self.assertIsNotNone(valid_tags, "Bộ nhãn VLSP chưa được khai báo trong schema.py!")

        for gran in ("word", "syllable"):
            for split in ("train", "dev", "test"):
                jsonl_file = PROCESSED_BASE / gran / f"{split}.jsonl"
                self.assertTrue(jsonl_file.exists(), f"Không tìm thấy file: {jsonl_file}")
                samples = list(load_jsonl(str(jsonl_file)))
                self.assertGreater(len(samples), 0, f"Tập {gran}/{split} bị rỗng!")

                split_ids = set()
                for s in samples:
                    self.assertEqual(len(s.tokens), len(s.tags), f"Lệch độ dài tại {s.id}")
                    self.assertNotIn(s.id, split_ids, f"Trùng lặp ID trong {split}: {s.id}")
                    split_ids.add(s.id)
                    self.assertGreater(len(s.tokens), 0, f"Mẫu rỗng tại {s.id}")

                    prev_tag = "O"
                    for tok in s.tokens:
                        self.assertIsInstance(tok, str)
                        self.assertGreater(len(tok), 0, f"Token hỏng tại {s.id}")
                    for tag in s.tags:
                        self.assertIn(tag, valid_tags, f"Nhãn lạ '{tag}' tại {s.id}")
                        if tag.startswith("I-"):
                            etype = tag[2:]
                            self.assertIn(prev_tag, (f"B-{etype}", f"I-{etype}"), f"Lỗi BIO tại {s.id}")
                        prev_tag = tag

        for split in ("train", "dev", "test"):
            w_samples = list(load_jsonl(str(PROCESSED_BASE / "word" / f"{split}.jsonl")))
            s_samples = list(load_jsonl(str(PROCESSED_BASE / "syllable" / f"{split}.jsonl")))
            self.assertEqual(len(w_samples), len(s_samples))
            w_entities: Counter = Counter()
            s_entities: Counter = Counter()
            for ws, ss in zip(w_samples, s_samples):
                w_entities.update(count_entities(ws.tags))
                s_entities.update(count_entities(ss.tags))
            self.assertEqual(w_entities, s_entities, f"Thất thoát thực thể tại {split}")

        train_ids = {s.id for s in load_jsonl(str(PROCESSED_BASE / "word" / "train.jsonl"))}
        dev_ids = {s.id for s in load_jsonl(str(PROCESSED_BASE / "word" / "dev.jsonl"))}
        test_ids = {s.id for s in load_jsonl(str(PROCESSED_BASE / "word" / "test.jsonl"))}
        self.assertEqual(len(train_ids & dev_ids), 0)
        self.assertEqual(len(train_ids & test_ids), 0)
        self.assertEqual(len(dev_ids & test_ids), 0)


if __name__ == "__main__":
    unittest.main()
