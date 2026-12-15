"""
tests_process_phoner.py - Bộ unit test & kiểm định chất lượng tiền xử lý PhoNER_COVID19 (Thành viên 1).

Kiểm tra:
  1. sanitize_bio_sequence: sửa nhãn I- mồ côi đầu câu, sau O, sai loại liền trước, nhãn lạ.
  2. count_entities: đếm chính xác thực thể theo nhãn B-.
  3. process_split: tạo tệp JSONL đúng chuẩn NERSample và thống kê khớp trên dữ liệu giả lập (TemporaryDirectory).
  4. Kiểm định toàn vẹn dữ liệu đã xử lý (nếu có sẵn data/processed/phoner_covid19):
     - Đủ 5.027 / 2.000 / 3.000 câu ở cả word & syllable.
     - len(tokens) == len(tags) > 0, ID duy nhất, nhãn hợp lệ trong TAG_SETS['phoner_covid19'].
     - Chuỗi BIO hợp lệ 100% (không có I-X mồ côi).
     - Bảo toàn tuyệt đối số lượng thực thể giữa bản word và bản syllable, khớp phoner_stats.json.
"""
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from src.common.schema import TAG_SETS, load_jsonl
from src.data_prep import process_phoner
from src.data_prep.process_phoner import count_entities, process_split, sanitize_bio_sequence

PROCESSED_BASE = Path("data/processed/phoner_covid19")
STATS_FILE = Path("outputs/tables/phoner_stats.json")
EXPECTED_SPLIT_COUNTS = {"train": 5027, "dev": 2000, "test": 3000}


class TestProcessPhoNER(unittest.TestCase):
    def test_sanitize_bio_sequence_fixes_orphan_and_mismatched_i_tags(self) -> None:
        raw = ["I-NAME", "I-NAME", "O", "I-LOCATION", "B-AGE", "I-DATE", "UNKNOWN", "B-JOB"]
        fixed, num_fixed = sanitize_bio_sequence(raw)
        self.assertEqual(
            fixed,
            ["B-NAME", "I-NAME", "O", "B-LOCATION", "B-AGE", "B-DATE", "O", "B-JOB"],
        )
        self.assertEqual(num_fixed, 3)

        valid = ["O", "B-LOCATION", "I-LOCATION", "B-DATE", "O"]
        fixed_valid, n_valid = sanitize_bio_sequence(valid)
        self.assertEqual(fixed_valid, valid)
        self.assertEqual(n_valid, 0)

    def test_count_entities_counts_only_b_tags(self) -> None:
        tags = ["B-LOCATION", "I-LOCATION", "O", "B-AGE", "B-LOCATION", "I-LOCATION", "O"]
        counts = count_entities(tags)
        self.assertEqual(dict(counts), {"LOCATION": 2, "AGE": 1})

    def test_process_split_writes_valid_jsonl_and_stats(self) -> None:
        sample_rows = [
            {
                "words": ["Bệnh_nhân", "18", "tại", "Hà_Nội", "."],
                "tags": ["O", "B-PATIENT_ID", "O", "I-LOCATION", "O"],
            },
            {
                "words": ["Nam", ",", "45", "tuổi", "."],
                "tags": ["B-GENDER", "O", "B-AGE", "O", "O"],
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_dir = tmp / "raw"
            out_dir = tmp / "processed"
            (raw_dir / "word").mkdir(parents=True, exist_ok=True)
            in_file = raw_dir / "word" / "test_word.json"
            in_file.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in sample_rows) + "\n",
                encoding="utf-8",
            )

            with mock.patch.object(process_phoner, "RAW_BASE", raw_dir), mock.patch.object(
                process_phoner, "OUT_BASE", out_dir
            ):
                stats = process_split("word", "test")

            out_file = out_dir / "word" / "test.jsonl"
            self.assertTrue(out_file.exists())

            loaded = list(load_jsonl(str(out_file)))
            self.assertEqual(len(loaded), 2)
            self.assertEqual([s.id for s in loaded], ["phoner_word_test_00000", "phoner_word_test_00001"])
            self.assertEqual(loaded[0].tags[3], "B-LOCATION")
            self.assertEqual(stats["num_sentences"], 2)
            self.assertEqual(stats["total_tokens"], 10)
            self.assertEqual(stats["bio_fixes"], 1)
            self.assertEqual(stats["entity_counts"], {"PATIENT_ID": 1, "LOCATION": 1, "GENDER": 1, "AGE": 1})
            self.assertEqual(stats["o_token_ratio"], 60.0)

    def test_processed_phoner_dataset_integrity_if_present(self) -> None:
        if not (PROCESSED_BASE / "word" / "test.jsonl").exists():
            self.skipTest("Chưa có dữ liệu data/processed/phoner_covid19 cục bộ.")

        valid_tags = set(TAG_SETS["phoner_covid19"])
        per_gran_entities = {"word": {}, "syllable": {}}
        per_gran_tokens = {"word": {}, "syllable": {}}

        for gran in ("word", "syllable"):
            seen_ids = set()
            for split, expected_n in EXPECTED_SPLIT_COUNTS.items():
                path = PROCESSED_BASE / gran / f"{split}.jsonl"
                self.assertTrue(path.exists(), f"Thiếu tệp: {path}")
                samples = list(load_jsonl(str(path)))
                self.assertEqual(len(samples), expected_n)

                ent_counter: Counter = Counter()
                tok_total = 0
                for s in samples:
                    self.assertNotIn(s.id, seen_ids)
                    seen_ids.add(s.id)
                    self.assertGreater(len(s.tokens), 0)
                    self.assertEqual(len(s.tokens), len(s.tags))
                    tok_total += len(s.tokens)

                    prev_tag = "O"
                    for tag in s.tags:
                        self.assertIn(tag, valid_tags)
                        if tag.startswith("I-"):
                            etype = tag[2:]
                            self.assertIn(prev_tag, (f"B-{etype}", f"I-{etype}"))
                        prev_tag = tag
                    ent_counter.update(count_entities(s.tags))

                per_gran_entities[gran][split] = dict(ent_counter)
                per_gran_tokens[gran][split] = tok_total

        # Bảo toàn 100% thực thể giữa bản word và bản syllable trên cả 3 tập
        for split in EXPECTED_SPLIT_COUNTS:
            self.assertEqual(per_gran_entities["word"][split], per_gran_entities["syllable"][split])

        # Đối chiếu lại với outputs/tables/phoner_stats.json nếu có
        if STATS_FILE.exists():
            saved_stats = json.loads(STATS_FILE.read_text(encoding="utf-8"))
            for gran in ("word", "syllable"):
                for split, expected_n in EXPECTED_SPLIT_COUNTS.items():
                    self.assertEqual(saved_stats[gran][split]["num_sentences"], expected_n)
                    self.assertEqual(saved_stats[gran][split]["total_tokens"], per_gran_tokens[gran][split])
                    self.assertEqual(saved_stats[gran][split]["entity_counts"], per_gran_entities[gran][split])


if __name__ == "__main__":
    unittest.main()
