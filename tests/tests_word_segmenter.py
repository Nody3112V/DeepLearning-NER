"""Kiểm thử word_segmenter.py: phần chiếu nhãn (không cần Java) + phần VnCoreNLP thật (nếu có Java).
    python -m pytest tests/tests_word_segmenter.py   (hoặc: python -m unittest tests.tests_word_segmenter)
"""
import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from src.common import word_segmenter as ws
from src.common.schema import NERSample, load_jsonl, save_jsonl
from src.common.word_segmenter import (AlignmentError, WordSegmenter, convert_file, project_tags,
                                       resolve_jvm_dir)


class TestProjectTags(unittest.TestCase):
    def test_project_tags(self):
        # "Hà Nội" (B-LOC I-LOC) gộp thành 1 từ -> B-LOC
        self.assertEqual(project_tags(["ở", "Hà", "Nội"], ["O", "B-LOC", "I-LOC"], ["ở", "Hà_Nội"]),
                         (["O", "B-LOC"], 0))
        # thực thể 3 âm tiết, tách thành 2 từ -> B-PER, I-PER
        self.assertEqual(project_tags(["Nguyễn", "Khắc", "Chúc"], ["B-PER", "I-PER", "I-PER"],
                                      ["Nguyễn_Khắc", "Chúc"]), (["B-PER", "I-PER"], 0))
        # từ bắt đầu giữa token ("TP.HCM" -> "TP." + "HCM"): B- chuyển thành I-
        self.assertEqual(project_tags(["ở", "TP.HCM"], ["O", "B-LOC"], ["ở", "TP.", "HCM"]),
                         (["O", "B-LOC", "I-LOC"], 0))
        # từ vắt qua biên thực thể: "Nam" (B-NAME) + "bị" (O) gộp -> lấy nhãn đầu, đếm conflict
        self.assertEqual(project_tags(["Nam", "bị", "sốt"], ["B-NAME", "O", "O"], ["Nam_bị", "sốt"]),
                         (["B-NAME", "O"], 1))
        # O rồi B-X trong cùng một từ cũng là conflict
        self.assertEqual(project_tags(["đã", "Hà", "Nội"], ["O", "B-LOC", "I-LOC"], ["đã_Hà", "Nội"]),
                         (["O", "I-LOC"], 1))

    def test_character_mismatch_raises(self):
        with self.assertRaises(AlignmentError):
            project_tags(["a", "b"], ["O", "O"], ["a", "c"])
        with self.assertRaises(AlignmentError):
            project_tags(["a"], ["O"], ["a", "b"])

    def test_segment_sample_with_fake_segmenter(self):
        # kiểm tra id, granularity, validate
        fake = WordSegmenter(segment_fn=lambda t: ["Bệnh_nhân số 204 ở Hà_Nội ."])
        s = NERSample("vlsp_syllable_test_00003", "vlsp", "syllable",
                      ["Bệnh", "nhân", "số", "204", "ở", "Hà", "Nội", "."],
                      ["O", "O", "O", "O", "O", "B-LOC", "I-LOC", "O"])
        new, c = fake.segment_sample(s)
        self.assertEqual((new.id, new.granularity, c), ("vlsp_word_test_00003", "word", 0))
        self.assertEqual(new.tokens, ["Bệnh_nhân", "số", "204", "ở", "Hà_Nội", "."])
        self.assertEqual(new.tags, ["O", "O", "O", "O", "B-LOC", "O"])
        with self.assertRaises(ValueError):                 # đầu vào đã là mức word
            fake.segment_sample(new)


class TestJvmDirectory(unittest.TestCase):
    """Đường dẫn có dấu / dấu cách phải được thay bằng bản đệm an toàn cho JVM (không cần Java)."""

    def test_safe_path_is_kept(self):
        for p in (r"C:\Users\PC\DeepLearning-NER\resources\vncorenlp", "/home/user/ner/resources/vncorenlp"):
            self.assertTrue(ws._jvm_safe(Path(p)), p)
            self.assertEqual(resolve_jvm_dir(Path(p)), Path(p))

    def test_unsafe_path_is_copied_to_cache(self):
        with tempfile.TemporaryDirectory() as t:
            for name in ("Học sâu", "Year 3 period 1"):
                src = Path(t) / name / "vncorenlp"
                self.assertFalse(ws._jvm_safe(src))
                for rel in ws._REQUIRED_FILES:
                    (src / rel).parent.mkdir(parents=True, exist_ok=True)
                    (src / rel).write_text(f"{name}:{rel}", encoding="utf-8")
                cache = Path(t) / f"cache_{len(name)}"
                with mock.patch.object(ws, "_safe_cache_dir", return_value=cache):
                    self.assertEqual(resolve_jvm_dir(src), cache)
                    self.assertEqual(resolve_jvm_dir(src), cache)      # lần 2: không chép lại, không lỗi
                for rel in ws._REQUIRED_FILES:
                    self.assertEqual((cache / rel).read_text(encoding="utf-8"), f"{name}:{rel}")

    def test_unsafe_path_without_cache_falls_back(self):
        p = Path("C:/Học sâu/vncorenlp")
        with mock.patch.object(ws, "_safe_cache_dir", return_value=None):
            self.assertEqual(resolve_jvm_dir(p), p)

    def test_load_runs_once_under_concurrency(self):
        calls = []
        seg = WordSegmenter(save_dir="unused")

        class FakeVnCoreNLP:
            def __init__(self, **kw):
                calls.append(kw)

            def word_segment(self, text):
                return [text.replace("Hà Nội", "Hà_Nội")]

        fake_module = mock.MagicMock(VnCoreNLP=FakeVnCoreNLP)
        cwd = os.getcwd()
        out = []
        with mock.patch.dict("sys.modules", {"py_vncorenlp": fake_module}), \
                mock.patch.object(ws, "_ensure_model"), \
                mock.patch.object(ws, "resolve_jvm_dir", side_effect=lambda p: p):
            threads = [threading.Thread(target=lambda: out.append(seg.segment_text("ở Hà Nội")))
                       for _ in range(8)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
        self.assertEqual(len(calls), 1)                       # JVM chỉ được nạp một lần
        self.assertEqual(out, [["ở", "Hà_Nội"]] * 8)
        self.assertEqual(os.getcwd(), cwd)


class TestRealVnCoreNLP(unittest.TestCase):
    """VnCoreNLP thật: bỏ qua nếu không có Java hoặc py_vncorenlp."""

    @classmethod
    def setUpClass(cls):
        if shutil.which("java") is None:
            raise unittest.SkipTest("không có Java")
        try:
            import py_vncorenlp  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("chưa cài py_vncorenlp")
        cls.dir = os.environ.get("VNCORENLP_TEST_DIR",
                                 os.path.join(tempfile.gettempdir(), "vncorenlp_min"))
        cls.seg = WordSegmenter(save_dir=cls.dir)

    def test_segment_text(self):
        cwd = os.getcwd()
        self.assertEqual(self.seg.segment_text("Bệnh nhân số 204 ở Hà Nội .")[:2], ["Bệnh_nhân", "số"])
        self.assertEqual(os.getcwd(), cwd, "py_vncorenlp đã đổi thư mục làm việc!")
        self.assertFalse(os.path.exists(os.path.join(self.dir, "models", "ner")),
                         "đã tải thừa mô hình NER")

    def test_convert_file_syllable_to_word(self):
        # câu có "TP.HCM" (VnCoreNLP tách thành 'TP.' + 'HCM')
        syl = [
            NERSample("phoner_syllable_test_00001", "phoner_covid19", "syllable",
                      ["Bệnh", "nhân", "số", "204", "ở", "Hà", "Nội", "."],
                      ["O", "O", "O", "B-PATIENT_ID", "O", "B-LOCATION", "I-LOCATION", "O"]),
            NERSample("phoner_syllable_test_00002", "phoner_covid19", "syllable",
                      ["Ca", "nhiễm", "ở", "TP.HCM", "tăng"], ["O", "O", "O", "B-LOCATION", "O"]),
        ]
        with tempfile.TemporaryDirectory() as t:
            pin, pout = os.path.join(t, "in.jsonl"), os.path.join(t, "out.jsonl")
            save_jsonl(syl, pin)
            stats = convert_file(pin, pout, segmenter=self.seg)
            res = list(load_jsonl(pout))
        self.assertEqual([r.id for r in res], ["phoner_word_test_00001", "phoner_word_test_00002"])
        self.assertIn(("Hà_Nội", "B-LOCATION"), list(zip(res[0].tokens, res[0].tags)))
        self.assertEqual(stats.n_failed, 0)


if __name__ == "__main__":
    unittest.main()
