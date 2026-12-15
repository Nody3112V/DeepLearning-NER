"""Kiểm thử schema.py.
    python -m pytest tests/tests_schema.py        (hoặc: python -m unittest tests.tests_schema)
"""
import json
import os
import tempfile
import unittest

from src.common.schema import (NERSample, get_tag_set, load_jsonl, make_sample_id,
                               parse_sample_id, save_jsonl)


def ok(**kw):
    d = dict(id="phoner_word_train_00001", dataset="phoner_covid19", granularity="word",
             tokens=["Bệnh_nhân", "số", "204", "ở", "Hà_Nội"],
             tags=["O", "O", "B-PATIENT_ID", "O", "B-LOCATION"])
    d.update(kw)
    return NERSample(**d)


class TestSchema(unittest.TestCase):
    def must_fail(self, fn):
        with self.assertRaises(ValueError):
            fn()

    def test_validate(self):
        ok().validate()
        self.must_fail(lambda: ok(tokens=[]).validate())
        self.must_fail(lambda: ok(tags=["O"]).validate())                          # lệch độ dài
        self.must_fail(lambda: ok(tags=["O", "O", "B-ABC", "O", "O"]).validate())  # loại không thuộc PhoNER
        self.must_fail(lambda: ok(tags=["O", "O", "B-", "O", "O"]).validate())     # thiếu loại
        self.must_fail(lambda: ok(tags=["O", "O", "X-NAME", "O", "O"]).validate())  # sai tiền tố
        self.must_fail(lambda: ok(dataset="abc").validate())
        self.must_fail(lambda: ok(granularity="char").validate())
        ok(tags=["O", "O", "I-NAME", "O", "O"]).validate()                    # mặc định: cho phép I- lẻ
        self.must_fail(lambda: ok(tags=["O", "O", "I-NAME", "O", "O"]).validate(strict_bio=True))
        ok(tags=["B-NAME", "I-NAME", "O", "O", "O"]).validate(strict_bio=True)

    def test_vlsp_tag_set(self):
        # VLSP đã khai báo 4 loại chuẩn -> kiểm tra bộ nhãn VLSP
        self.assertEqual(get_tag_set("vlsp"), frozenset(
            ["O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG", "B-MISC", "I-MISC"]))
        ok(id="vlsp_word_train_00001", dataset="vlsp",
           tags=["O", "O", "B-PER", "O", "B-LOC"]).validate()
        self.must_fail(lambda: ok(id="vlsp_word_train_00001", dataset="vlsp",
                                  tags=["O", "O", "B-INVALID", "O", "O"]).validate())

    def test_sample_id(self):
        self.assertEqual(parse_sample_id("phoner_word_train_00001"), {
            "dataset": "phoner_covid19", "granularity": "word", "split": "train", "index": "00001"})
        self.assertEqual(make_sample_id("vlsp", "syllable", "test", 12), "vlsp_syllable_test_00012")
        self.must_fail(lambda: parse_sample_id("foo_bar"))
        self.must_fail(lambda: parse_sample_id("zzz_word_train_00001"))

    def test_read_write_jsonl(self):
        # đọc/ghi, gồm cả định dạng 3 trường theo chuẩn thống nhất
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.jsonl")
            self.assertEqual(save_jsonl([ok(), ok(id="phoner_word_train_00002")], p), 2)
            back = list(load_jsonl(p))
            self.assertEqual(back[0], ok())
            self.assertEqual(len(back), 2)

            p3 = os.path.join(d, "3fields.jsonl")           # chỉ id/tokens/tags
            with open(p3, "w", encoding="utf-8") as f:
                f.write(json.dumps({"id": "phoner_syllable_test_00007", "tokens": ["Hà", "Nội"],
                                    "tags": ["B-LOCATION", "I-LOCATION"]}, ensure_ascii=False) + "\n\n")
            s = next(load_jsonl(p3))
            self.assertEqual((s.dataset, s.granularity), ("phoner_covid19", "syllable"))

            pb = os.path.join(d, "bad.jsonl")               # báo lỗi kèm số dòng
            with open(pb, "w", encoding="utf-8") as f:
                f.write(ok().to_json_line() + "\n")
                f.write(json.dumps({"id": "phoner_word_train_00009", "tokens": ["a"], "tags": []}) + "\n")
            with self.assertRaises(ValueError) as ctx:
                list(load_jsonl(pb))
            self.assertIn(":2:", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
