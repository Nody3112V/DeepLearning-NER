"""Kiểm thử api_client.py bằng client Gemini GIẢ (không gọi mạng, không cần khóa API).
Dùng các lớp lỗi và cấu hình THẬT của thư viện google-genai để kiểm tra việc ánh xạ.
    python -m pytest tests/tests_api_client.py    (hoặc: python -m unittest tests.tests_api_client)
"""
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

try:
    from google.genai import errors
except ImportError:                                   # pip install -U google-genai
    errors = None

from src.models.llm_ner.api_client import (DEFAULT_MAX_OUTPUT_TOKENS, DailyQuotaExceeded,
                                           GeminiClient, LLMError)


def resp(text="ok", finish="STOP", pin=10, pout=5, think=0):
    return NS(text=text, candidates=[NS(finish_reason=NS(name=finish))],
              usage_metadata=NS(prompt_token_count=pin, candidates_token_count=pout,
                                thoughts_token_count=think))


def err(code, status="X", details=None, msg="m"):
    if code < 500:
        return errors.ClientError(code, {"error": {"code": code, "message": msg, "status": status,
                                                   "details": details or []}})
    return errors.ServerError(code, {"error": {"code": code, "message": msg, "status": status}})


class FakeModels:
    def __init__(self, script):
        self.script, self.calls, self.configs = list(script), 0, []

    def generate_content(self, model, contents, config):
        self.calls += 1
        self.configs.append(config)
        item = self.script.pop(0) if self.script else resp()
        if isinstance(item, Exception):
            raise item
        return item

    def list(self):
        return [NS(name="models/gemini-a", supported_actions=["generateContent"]),
                NS(name="models/embed-b", supported_actions=["embedContent"]),
                NS(name="models/gemini-c", supported_actions=["generateContent", "countTokens"])]


@unittest.skipIf(errors is None, "chưa cài google-genai")
class TestGeminiClient(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def make(self, script, sub="", **kw):
        """Client với mô hình giả; `sub` = thư mục cache riêng (cùng `sub` -> cùng tệp cache)."""
        fake = NS(models=FakeModels(script))
        c = GeminiClient(model="m1", client=fake, cache_path=Path(self.tmp) / sub / "c.jsonl", **kw)
        c.sleeps = []
        c._sleep = c.sleeps.append
        return c, fake.models

    def test_01_success_text_tokens_latency_and_config(self):
        c, m = self.make([resp("xin chào", pin=7, pout=3, think=2)], temperature=0.0, seed=42,
                         thinking="low")
        r = c.generate("p", system="sys", json_mode=True)
        self.assertEqual((r.text, r.ok, r.attempts, r.cached), ("xin chào", True, 1, False))
        self.assertEqual((r.input_tokens, r.output_tokens, r.thinking_tokens), (7, 3, 2))
        self.assertGreaterEqual(r.latency_s, 0)
        cfg = m.configs[0]
        self.assertEqual((cfg.temperature, cfg.seed, cfg.system_instruction), (0.0, 42, "sys"))
        self.assertEqual(cfg.response_mime_type, "application/json")
        self.assertEqual(cfg.thinking_config.thinking_level.name, "LOW")

    def test_02_thinking_mapping(self):
        # int -> budget; sai -> lỗi; None -> không gửi; temperature None -> không gửi
        c2, m2 = self.make([resp()], "b", thinking=0)
        c2.generate("p")
        self.assertEqual(m2.configs[0].thinking_config.thinking_budget, 0)
        self.assertIsNone(m2.configs[0].temperature)
        for bad in ("sieu", True):
            with self.assertRaises(ValueError):
                self.make([], thinking=bad)
        c3, m3 = self.make([resp()], "c")
        c3.generate("p")
        self.assertIsNone(m3.configs[0].thinking_config)

    def test_03_cache_reuse_and_resume(self):
        # lần 2 không gọi API, giữ độ trễ gốc; tiếp tục được sau khi 'sập' (instance mới)
        c, m = self.make([resp("A"), resp("B")], "d")
        a1 = c.generate("câu 1")
        self.assertEqual(m.calls, 1)
        a2 = c.generate("câu 1")
        self.assertEqual(m.calls, 1)
        self.assertTrue(a2.cached)
        self.assertEqual((a2.text, a2.latency_s), ("A", a1.latency_s))
        c_new, m_new = self.make([], "d")                    # chạy lại từ đầu, cùng file cache
        self.assertTrue(c_new.generate("câu 1").cached)
        self.assertEqual(m_new.calls, 0)
        self.assertFalse(c_new.generate("câu 2").cached)     # câu khác thì gọi
        self.assertEqual(m_new.calls, 1)
        c_np, m_np = self.make([resp("X")], "d")
        c_np.generate("câu 1", use_cache=False)
        self.assertEqual(m_np.calls, 1)

    def test_04_other_parameters_give_other_cache_keys(self):
        # không dùng nhầm kết quả của cấu hình khác
        c, m = self.make([resp("A")], "d")
        c.generate("câu 1")
        c_t, m_t = self.make([resp()], "d", temperature=0.3)
        c_t.generate("câu 1")
        self.assertEqual(m_t.calls, 1)
        c_m, m_m = self.make([resp()], "d", max_output_tokens=1024)   # trần token đầu ra khác
        self.assertFalse(c_m.generate("câu 1").cached)
        self.assertEqual(m_m.calls, 1)
        self.assertTrue(c_m.generate("câu 1").cached)
        # giá trị mặc định không đổi khóa: cache đã ghi trước đây vẫn dùng được
        c_d, m_d = self.make([], "d", max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS)
        self.assertTrue(c_d.generate("câu 1").cached)
        self.assertEqual(m_d.calls, 0)
        self.assertNotIn("max_output_tokens", c_d._cache_params())
        self.assertEqual(c_m._cache_params()["max_output_tokens"], 1024)

    def test_05_retry_429_respects_server_delay(self):
        retry_info = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "34s"}]
        c, m = self.make([err(429, "RESOURCE_EXHAUSTED", retry_info), err(503), resp("sau thử lại")])
        r = c.generate("p")
        self.assertEqual((r.text, r.attempts, m.calls), ("sau thử lại", 3, 3))
        self.assertEqual(len(c.sleeps), 2)
        self.assertTrue(34 <= c.sleeps[0] <= 41)
        self.assertGreaterEqual(c.sleeps[1], 2)             # 503 -> lùi dần
        self.assertGreaterEqual(r.wall_s, r.latency_s)

    def test_06_daily_quota_stops_at_once(self):
        daily = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                  "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]
        c, m = self.make([err(429, "RESOURCE_EXHAUSTED", daily)])
        with self.assertRaises(DailyQuotaExceeded):
            c.generate("p")
        self.assertEqual((m.calls, c.sleeps), (1, []))      # không thử lại, không chờ

    def test_07_fatal_errors_and_retry_limit(self):
        # 400/403/404: 1 lần gọi rồi LLMError; hết số lần thử cũng LLMError
        for code in (400, 403, 404):
            c, m = self.make([err(code, "INVALID_ARGUMENT")], f"g{code}")
            with self.assertRaises(LLMError) as ctx:
                c.generate("p")
            self.assertNotIsInstance(ctx.exception, DailyQuotaExceeded)
            self.assertEqual(m.calls, 1)
        c, m = self.make([err(503)] * 10, "h", max_retries=2)
        with self.assertRaises(LLMError):
            c.generate("p")
        self.assertEqual((m.calls, len(c.sleeps)), (3, 2))  # 1 lần đầu + 2 lần thử lại

    def test_08_network_errors_are_retried(self):
        c, m = self.make([TimeoutError("hết giờ"), resp("ok")])
        self.assertEqual(c.generate("p").attempts, 2)

    def test_09_abnormal_responses_are_returned_but_not_cached(self):
        c, m = self.make([resp("{\"a\":", finish="MAX_TOKENS"), resp("", finish="STOP"), resp("tốt")])
        x = c.generate("p")
        self.assertFalse(x.ok)
        self.assertEqual(x.finish_reason, "MAX_TOKENS")
        y = c.generate("p")                                 # rỗng, không lấy từ cache
        self.assertFalse(y.ok or y.cached)
        self.assertEqual(m.calls, 2)
        z = c.generate("p")
        self.assertTrue(z.ok)
        self.assertEqual(m.calls, 3)
        blocked = NS(text=None, candidates=None,
                     prompt_feedback=NS(block_reason=NS(name="SAFETY")), usage_metadata=None)
        c, m = self.make([blocked], "k")
        b = c.generate("p")
        self.assertFalse(b.ok)
        self.assertEqual(b.finish_reason, "PROMPT_BLOCKED:SAFETY")
        self.assertIsNone(b.input_tokens)

    def test_10_rpm_spacing(self):
        # 2 yêu cầu liên tiếp phải cách nhau >= 60/rpm giây (đồng hồ giả)
        now = [100.0]
        c, m = self.make([resp(), resp()], rpm=6)           # 10 giây/yêu cầu
        c._clock = lambda: now[0]
        c._sleep = lambda s: (c.sleeps.append(s), now.__setitem__(0, now[0] + s))
        c.generate("a")
        now[0] += 3
        c.generate("b")
        self.assertAlmostEqual(c.sleeps[-1], 7.0, delta=1e-6)   # đã trôi 3s -> chờ thêm 7s

    def test_11_stats(self):
        c, m = self.make([resp("A", pin=10, pout=4, think=1), resp("B", pin=20, pout=6, think=3),
                          resp("", finish="MAX_TOKENS")])
        c.generate("1")
        c.generate("2")
        c.generate("3")
        c.generate("1")                                     # câu 4 lấy từ cache
        s = c.stats()
        self.assertEqual((s["n_responses"], s["n_ok"], s["n_bad"], s["n_from_cache"]), (4, 3, 1, 1))
        # câu 3 (bị cắt) vẫn tốn 10 token vào; câu 4 lấy từ cache nên cộng lại token của câu 1
        self.assertEqual(s["input_tokens"], 10 + 20 + 10 + 10)
        self.assertEqual(s["thinking_tokens"], 1 + 3 + 0 + 1)
        self.assertIsNotNone(s["mean_latency_s"])
        c.reset_stats()
        self.assertEqual(c.stats()["n_responses"], 0)

    def test_12_missing_configuration_is_reported(self):
        with mock.patch.dict(os.environ):
            for k in ("GEMINI_MODEL", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
                os.environ.pop(k, None)
            with self.assertRaises(ValueError) as ctx:
                GeminiClient(cache=False)
            self.assertIn("mô hình", str(ctx.exception))
            with self.assertRaises(ValueError) as ctx:
                GeminiClient(cache=False, model="m")
            self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_13_list_models(self):
        # chỉ lấy mô hình có generateContent, bỏ tiền tố 'models/'
        c, _ = self.make([])
        self.assertEqual(c.list_models(), ["gemini-a", "gemini-c"])


if __name__ == "__main__":
    unittest.main()
