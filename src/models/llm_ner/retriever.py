"""Chọn mẫu ví dụ (demonstrations) đưa vào ngữ cảnh cho LLM few-shot (nhánh LLM - TV3).

Ba cách chọn, cùng một giao diện `ExampleRetriever.select(tokens, k)`:
  * "random" : k câu ngẫu nhiên trong tập mẫu (baseline của thí nghiệm Tuần 4).
  * "bm25"   : k câu có điểm Okapi BM25 cao nhất so với câu cần gán nhãn
               (Robertson & Zaragoza, 2009) - độ tương đồng từ vựng.
  * "tfidf"  : k câu có cosine TF-IDF cao nhất (unigram + bigram âm tiết).
Cả ba đều tự cài đặt bằng Python thuần (chỉ mục ngược), không cần thư viện ngoài.

Biểu diễn câu để so khớp: chữ thường, chuẩn hóa NFC, tách token mức từ theo "_"
("Hà_Nội" -> "hà", "nội") nên dữ liệu mức từ và mức âm tiết dùng chung một cách
so khớp; bỏ token chỉ gồm dấu câu.

Tính TÁI LẬP (quan trọng vì kết quả LLM được cache theo nội dung prompt):
  * "random" dùng bộ sinh ngẫu nhiên gieo theo (seed, nội dung câu) -> cùng một câu
    luôn nhận cùng bộ mẫu, bất kể thứ tự chạy hay chạy lại sau khi dừng giữa chừng.
  * "bm25"/"tfidf": điểm bằng nhau thì ưu tiên câu đứng trước trong tập mẫu.

Chống rò rỉ: tập mẫu phải là tập TRAIN (không phải test). Ngoài ra câu mẫu có nội dung
trùng hệt câu đang hỏi (PhoNER có vài câu trùng giữa các tập) bị loại, và mỗi nội dung
chỉ được chọn một lần.

Thứ tự trong prompt (`order`): mặc định "ascending" - mẫu giống nhất đặt CUỐI, sát câu
cần gán nhãn (Liu et al., 2022 thấy thứ tự này nhỉnh hơn một chút).

Dòng lệnh (xem thử các mẫu được chọn cho vài câu test):
    python -m src.models.llm_ner.retriever --pool data/processed/phoner_covid19/word/train.jsonl \
        --query data/processed/phoner_covid19/word/test.jsonl --k 3 --method bm25 --n 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = ["ExampleRetriever", "METHODS", "normalize_tokens"]

METHODS = ("random", "bm25", "tfidf")
_PUNCT_ONLY = re.compile(r"^[\W_]+$", re.UNICODE)


# --------------------------------------------------------------------------- #
# Biểu diễn câu
# --------------------------------------------------------------------------- #
def normalize_tokens(tokens: Sequence[str]) -> List[str]:
    """Token (mức từ hoặc âm tiết) -> danh sách âm tiết chữ thường, bỏ dấu câu."""
    out: List[str] = []
    for tok in tokens:
        tok = unicodedata.normalize("NFC", str(tok)).lower()
        for syl in tok.replace("_", " ").split():
            if not _PUNCT_ONLY.match(syl):
                out.append(syl)
    return out


def _text_key(tokens: Sequence[str]) -> str:
    """Khóa so trùng nội dung: giữ cả dấu câu, bỏ khác biệt word/syllable và hoa/thường."""
    return " ".join(unicodedata.normalize("NFC", str(t)).lower().replace("_", " ")
                    for t in tokens).strip()


def _tfidf_terms(syls: Sequence[str]) -> List[str]:
    return list(syls) + [f"{a} {b}" for a, b in zip(syls, syls[1:])]


# --------------------------------------------------------------------------- #
# Bộ chọn mẫu
# --------------------------------------------------------------------------- #
class ExampleRetriever:
    """
    pool    : danh sách bản ghi {"id", "tokens", "tags"} (tập train cùng mức token với test).
    method  : "random" | "bm25" | "tfidf".
    seed    : hạt giống cho "random".
    max_len : bỏ khỏi tập mẫu các câu dài hơn max_len token (giữ prompt ngắn, tiết kiệm hạn mức).
    order   : "ascending" (giống nhất đặt cuối) | "descending" (giống nhất đặt đầu).
    k1, b   : tham số BM25.
    """

    def __init__(self, pool: Sequence[Mapping], method: str = "bm25", *, seed: int = 42,
                 max_len: Optional[int] = None, order: str = "ascending",
                 k1: float = 1.5, b: float = 0.75):
        if method not in METHODS:
            raise ValueError(f"method phải là một trong {METHODS}, nhận {method!r}")
        if order not in ("ascending", "descending"):
            raise ValueError("order phải là 'ascending' hoặc 'descending'")
        self.method, self.seed, self.order = method, seed, order
        self.k1, self.b = k1, b

        # Lọc tập mẫu: bỏ câu quá dài và câu trùng nội dung (giữ lần xuất hiện đầu).
        self.pool: List[Mapping] = []
        self._keys: List[str] = []
        seen = set()
        for row in pool:
            if max_len is not None and len(row["tokens"]) > max_len:
                continue
            key = _text_key(row["tokens"])
            if key in seen:
                continue
            seen.add(key)
            self.pool.append(row)
            self._keys.append(key)
        if not self.pool:
            raise ValueError("Tập mẫu rỗng sau khi lọc (kiểm tra pool / max_len).")

        if method == "bm25":
            self._build_bm25()
        elif method == "tfidf":
            self._build_tfidf()

    def __len__(self) -> int:
        return len(self.pool)

    # --- chỉ mục ------------------------------------------------------------
    def _build_bm25(self) -> None:
        self._postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self._doc_len: List[int] = []
        for i, row in enumerate(self.pool):
            terms = normalize_tokens(row["tokens"])
            self._doc_len.append(len(terms))
            for term, tf in Counter(terms).items():
                self._postings[term].append((i, tf))
        n = len(self.pool)
        self._avgdl = (sum(self._doc_len) / n) or 1.0
        # IDF dạng Lucene/BM25+ luôn dương: log(1 + (N - df + 0.5) / (df + 0.5))
        self._idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
                     for t, p in self._postings.items()}

    def _build_tfidf(self) -> None:
        docs = [Counter(_tfidf_terms(normalize_tokens(r["tokens"]))) for r in self.pool]
        n = len(docs)
        df: Counter = Counter()
        for d in docs:
            df.update(d.keys())
        # IDF làm trơn (giống sklearn smooth_idf=True); tf dạng 1 + log(tf)
        self._idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}
        self._postings = defaultdict(list)
        self._norm: List[float] = []
        for i, d in enumerate(docs):
            w = {t: (1 + math.log(tf)) * self._idf[t] for t, tf in d.items()}
            self._norm.append(math.sqrt(sum(v * v for v in w.values())) or 1.0)
            for t, v in w.items():
                self._postings[t].append((i, v))

    # --- chấm điểm ----------------------------------------------------------
    def scores(self, tokens: Sequence[str]) -> Dict[int, float]:
        """Điểm tương đồng (chỉ các câu mẫu có điểm > 0) của câu `tokens` với tập mẫu."""
        if self.method == "bm25":
            out: Dict[int, float] = defaultdict(float)
            for term in set(normalize_tokens(tokens)):
                idf = self._idf.get(term)
                if idf is None:
                    continue
                for i, tf in self._postings[term]:
                    norm = self.k1 * (1 - self.b + self.b * self._doc_len[i] / self._avgdl)
                    out[i] += idf * tf * (self.k1 + 1) / (tf + norm)
            return dict(out)
        if self.method == "tfidf":
            q = Counter(_tfidf_terms(normalize_tokens(tokens)))
            qw = {t: (1 + math.log(tf)) * self._idf[t] for t, tf in q.items() if t in self._idf}
            qn = math.sqrt(sum(v * v for v in qw.values())) or 1.0
            dots: Dict[int, float] = defaultdict(float)
            for t, v in qw.items():
                for i, dv in self._postings[t]:
                    dots[i] += v * dv
            return {i: d / (qn * self._norm[i]) for i, d in dots.items()}
        raise ValueError("method 'random' không có điểm tương đồng")

    # --- chọn mẫu -----------------------------------------------------------
    def select(self, tokens: Sequence[str], k: int,
               exclude_ids: Iterable[str] = ()) -> List[Mapping]:
        """k câu mẫu cho câu `tokens`, đã sắp theo `order` để chèn thẳng vào prompt."""
        if k <= 0:
            return []
        qkey = _text_key(tokens)
        excluded = set(exclude_ids)

        def allowed(i: int) -> bool:
            return self._keys[i] != qkey and str(self.pool[i].get("id")) not in excluded

        if self.method == "random":
            digest = hashlib.sha256(f"{self.seed}\x00{qkey}".encode("utf-8")).hexdigest()
            rng = random.Random(int(digest[:16], 16))
            order = list(range(len(self.pool)))
            rng.shuffle(order)
            chosen = [i for i in order if allowed(i)][:k]
            return [self.pool[i] for i in chosen]   # thứ tự ngẫu nhiên, không có "giống nhất"

        sc = self.scores(tokens)
        ranked = sorted((i for i in sc if allowed(i)), key=lambda i: (-sc[i], i))
        chosen = ranked[:k]
        if len(chosen) < k:  # câu quá ngắn/lạ, không đủ câu có điểm > 0 -> bù theo thứ tự tập mẫu
            taken = set(chosen)
            chosen += [i for i in range(len(self.pool)) if i not in taken and allowed(i)][
                : k - len(chosen)]
        # chosen: giống nhất đứng đầu
        if self.order == "ascending":
            chosen = chosen[::-1]
        return [self.pool[i] for i in chosen]


# --------------------------------------------------------------------------- #
# Dòng lệnh
# --------------------------------------------------------------------------- #
def _load(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Xem thử các mẫu few-shot được chọn")
    ap.add_argument("--pool", required=True, help="JSONL tập train")
    ap.add_argument("--query", required=True, help="JSONL chứa câu cần gán nhãn")
    ap.add_argument("--method", choices=METHODS, default="bm25")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--n", type=int, default=3, help="số câu query in ra")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-len", type=int, default=None)
    args = ap.parse_args()

    r = ExampleRetriever(_load(args.pool), args.method, seed=args.seed, max_len=args.max_len)
    for row in _load(args.query)[: args.n]:
        print("=" * 80)
        print("QUERY:", " ".join(row["tokens"]))
        sc = r.scores(row["tokens"]) if args.method != "random" else {}
        for ex in r.select(row["tokens"], args.k):
            idx = r.pool.index(ex)
            tag = f"{sc.get(idx, 0.0):.3f}" if sc is not None else "rand"
            print(f"  [{tag}] {ex.get('id')}: {' '.join(ex['tokens'])}")


if __name__ == "__main__":
    main()
