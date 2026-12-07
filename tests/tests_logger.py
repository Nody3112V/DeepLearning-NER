"""Kiểm thử logger.py (phần W&B/TensorBoard chỉ chạy khi đã cài thư viện).
    python -m pytest tests/tests_logger.py        (hoặc: python -m unittest tests.tests_logger)
"""
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from src.common.logger import ExperimentLogger
from src.common.metrics import compute_metrics

GOLD = [["B-LOCATION", "I-LOCATION", "O"], ["O", "B-NAME", "O"]]
PRED = [["B-LOCATION", "I-LOCATION", "O"], ["O", "O", "O"]]


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class FakeScalar:                     # giả lập tensor/numpy scalar
    def __init__(self, v):
        self.v = v

    def item(self):
        return self.v


class Boom:                           # backend luôn lỗi (mất mạng)
    name = "boom"

    def log(self, *a):
        raise ConnectionError("mất mạng")

    def summary(self, *a):
        raise ConnectionError("mất mạng")

    def finish(self):
        raise ConnectionError("mất mạng")


class TestExperimentLogger(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # Không để biến môi trường của máy (W&B đã đăng nhập, NER_LOGGER...) ảnh hưởng tới test,
        # và trả lại nguyên trạng sau mỗi test.
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for k in ("WANDB_API_KEY", "WANDB_MODE", "NER_LOGGER"):
            os.environ.pop(k, None)

    def test_local_backend_steps_scalars_and_summary(self):
        # step tự tăng, step tường minh, scalar giả, giá trị không hợp lệ
        tmp = self.tmp
        with ExperimentLogger(run_name="t1 bilstm/phoner", member="tv1",
                              config={"lr": 1e-3, "nested": {"a": 1}},
                              backends="local", log_dir=tmp, verbose=False) as lg:
            self.assertEqual(lg.backend_names, ["local"])
            self.assertEqual(lg.run_name, "t1_bilstm_phoner")
            lg.log({"train/loss": 0.9})                      # step 0
            lg.log({"train/loss": FakeScalar(0.7)})          # step 1
            lg.log({"dev/f1": 0.5, "bad": [1, 2]}, step=10)  # step 10, 'bad' bị bỏ qua
            lg.log({"x": 1.0})                               # step 11
            lg.log({"only_bad": [1]})                        # rỗng sau khi lọc -> không ghi
            lg.log_summary({"best_dev_f1": FakeScalar(0.5), "note": "ok"})
        run = Path(tmp) / "t1_bilstm_phoner"
        rows = read_jsonl(run / "metrics.jsonl")
        self.assertEqual([r["step"] for r in rows], [0, 1, 10, 11])
        self.assertEqual(rows[1]["metrics"], {"train/loss": 0.7})
        self.assertEqual(rows[2]["metrics"], {"dev/f1": 0.5})
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        self.assertEqual((cfg["lr"], cfg["member"], cfg["nested"]), (1e-3, "tv1", {"a": 1}))
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["best_dev_f1"], 0.5)

    def test_log_ner_metrics(self):
        res = compute_metrics(GOLD, PRED)
        lg = ExperimentLogger(run_name="t2", backends="local", log_dir=self.tmp, verbose=False)
        lg.log_ner_metrics(res, prefix="dev", step=3)
        lg.finish()
        m = read_jsonl(Path(self.tmp) / "t2" / "metrics.jsonl")[0]["metrics"]
        self.assertEqual(m["dev/f1"], res["overall"]["f1"])
        self.assertEqual(m["dev/macro_f1"], res["macro_f1"])
        self.assertEqual((m["dev/f1/LOCATION"], m["dev/f1/NAME"]), (1.0, 0.0))
        self.assertIn("dev/precision", m)

    def test_failing_backend_is_dropped_and_finish_is_idempotent(self):
        lg = ExperimentLogger(run_name="t3", backends="local", log_dir=self.tmp, verbose=False)
        lg._backends.append(Boom())
        lg.log({"a": 1.0})
        lg.log({"a": 2.0})
        lg.log_summary({"s": 1})
        lg.finish()
        self.assertEqual(lg.backend_names, ["local"])                       # Boom đã bị tắt
        self.assertEqual(len(read_jsonl(Path(self.tmp) / "t3" / "metrics.jsonl")), 2)  # file cục bộ vẫn đủ
        lg.finish()                                                         # idempotent
        with self.assertRaises(RuntimeError):                               # log sau finish báo lỗi rõ ràng
            lg.log({"a": 3.0})

    def test_auto_never_waits_for_login_and_unknown_backends_are_skipped(self):
        tmp = self.tmp
        os.environ["HOME"] = os.environ["USERPROFILE"] = tmp                # không có netrc
        t0 = time.time()
        lg = ExperimentLogger(run_name="t5", log_dir=tmp, verbose=False)    # backends mặc định = auto
        self.assertNotIn("wandb", lg.backend_names)
        self.assertLess(time.time() - t0, 10)
        lg.finish()
        lg = ExperimentLogger(run_name="t5b", backends="khong_biet", log_dir=tmp, verbose=False)
        self.assertEqual(lg.backend_names, ["local"])
        lg.finish()
        with mock.patch.dict(sys.modules, {"wandb": None}):                 # giả lập chưa cài wandb
            lg = ExperimentLogger(run_name="t5c", backends="wandb", log_dir=tmp, verbose=False)
            self.assertEqual(lg.backend_names, ["local"])
            lg.log({"a": 1.0})
            lg.finish()

    def test_wandb_offline(self):
        try:
            import wandb  # noqa: F401
        except ImportError:
            self.skipTest("chưa cài wandb")
        tmp = self.tmp
        res = compute_metrics(GOLD, PRED)
        os.environ["WANDB_MODE"] = "offline"
        os.environ["WANDB_SILENT"] = "true"
        with ExperimentLogger(run_name="t6_wandb", member="tv3", config={"k": 5}, backends="wandb",
                              log_dir=tmp, verbose=False) as lg:
            self.assertEqual(lg.backend_names, ["local", "wandb"])
            lg.log({"train/loss": 1.0}, step=0)
            lg.log_ner_metrics(res, "dev", step=0)
            lg.log_summary({"best": 0.5})
        self.assertTrue(list((Path(tmp) / "t6_wandb").glob("wandb/offline-run-*")),
                        "không thấy thư mục run offline")
        # 'auto' + WANDB_MODE=offline phải chọn wandb
        lg = ExperimentLogger(run_name="t6b", log_dir=tmp, verbose=False)
        self.assertIn("wandb", lg.backend_names)
        lg.finish()

    def test_tensorboard(self):
        try:
            import tensorboard  # noqa: F401
            import tensorboardX  # noqa: F401
        except ImportError:
            self.skipTest("chưa cài tensorboard/tensorboardX")
        with ExperimentLogger(run_name="t7_tb", backends="tensorboard", log_dir=self.tmp,
                              verbose=False) as lg:
            self.assertEqual(lg.backend_names, ["local", "tensorboard"])
            lg.log({"train/loss": 1.0, "name": "text-bi-bo-qua"}, step=0)
            lg.log_summary({"best": 1})
        self.assertTrue(list((Path(self.tmp) / "t7_tb" / "tb").glob("events.out.tfevents.*")),
                        "không có file event")


if __name__ == "__main__":
    unittest.main()
