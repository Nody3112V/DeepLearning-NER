"""
verify_latex_tv2.py - Kiểm định tự động cú pháp LaTeX, tham chiếu chéo, đường dẫn hình ảnh
và tính trung thực tuyệt đối của mọi số liệu Nhánh 2 (Thành viên 2) so với tệp JSON gốc.
"""
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "report" / "acl_latex"
MAIN_TEX = REPORT_DIR / "full_report.tex"
BIB_PATH = MAIN_TEX

TV2_SECTION_FILES = [
    MAIN_TEX,
]


def strip_comments(tex: str) -> str:
    """Loại bỏ chú thích LaTeX (giữ lại ký tự \\% đã escape)."""
    # Loại bỏ phần filecontents* (chứa BibTeX thô) và khai báo preamble trước \begin{document} khi kiểm cú pháp LaTeX
    tex = re.sub(r"\\begin\{filecontents\*\}.*?\\end\{filecontents\*\}", "", tex, flags=re.DOTALL)
    doc_start = tex.find("\\begin{document}")
    if doc_start != -1:
        tex = tex[doc_start:]
    cleaned_lines = []
    for line in tex.splitlines():
        # Tìm % đầu tiên không đứng sau số lẻ dấu \
        i = 0
        out = []
        while i < len(line):
            if line[i] == "%":
                # Đếm số backslash liền trước
                bs = 0
                j = i - 1
                while j >= 0 and line[j] == "\\":
                    bs += 1
                    j -= 1
                if bs % 2 == 0:
                    break
            out.append(line[i])
            i += 1
        cleaned_lines.append("".join(out))
    return "\n".join(cleaned_lines)


def check_balanced_environments(tex: str, filename: str) -> List[str]:
    errors = []
    clean = strip_comments(tex)
    stack: List[Tuple[str, int]] = []
    for lineno, line in enumerate(clean.splitlines(), start=1):
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", line):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                stack.append((env, lineno))
            else:
                if not stack:
                    errors.append(f"[{filename}:{lineno}] Thừa \\end{{{env}}} không có \\begin tương ứng.")
                else:
                    top_env, top_line = stack.pop()
                    if top_env != env:
                        errors.append(
                            f"[{filename}:{lineno}] Lệch môi trường: đóng \\end{{{env}}} trong khi đang mở \\begin{{{top_env}}} (dòng {top_line})."
                        )
    for env, lineno in stack:
        errors.append(f"[{filename}:{lineno}] Chưa đóng môi trường \\begin{{{env}}}.")
    return errors


def check_balanced_braces(tex: str, filename: str) -> List[str]:
    errors = []
    clean = strip_comments(tex)
    depth = 0
    for lineno, line in enumerate(clean.splitlines(), start=1):
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    errors.append(f"[{filename}:{lineno}] Đóng ngoặc nhọn '}}' vượt quá số ngoặc mở.")
                    return errors
            i += 1
    if depth != 0:
        errors.append(f"[{filename}] Ngoặc nhọn không cân bằng (còn dư {depth} ngoặc mở '{{').")
    return errors


def check_unescaped_underscores(tex: str, filename: str) -> List[str]:
    """Kiểm tra dấu '_' chưa escape bên ngoài math mode và bên ngoài lệnh nhận path/label/ref."""
    errors = []
    clean = strip_comments(tex)
    in_math_env = False
    for lineno, line in enumerate(clean.splitlines(), start=1):
        if re.search(r"\\begin\{(equation|align|eqnarray)\*?\}", line):
            in_math_env = True
            continue
        if re.search(r"\\end\{(equation|align|eqnarray)\*?\}", line):
            in_math_env = False
            continue
        if in_math_env:
            continue

        # Loại bỏ các khối hợp lệ được phép chứa '_' không escape
        masked = line
        masked = re.sub(r"\\(label|ref|eqref|citep|citet|citealt|citealp|cite|bibliography|includegraphics(?:\[[^\]]*\])?)\{[^}]*\}", "", masked)
        masked = re.sub(r"\$[^$]*\$", "", masked)
        # Kiểm tra '_' không đứng sau '\'
        for m in re.finditer(r"(?<!\\)_", masked):
            errors.append(f"[{filename}:{lineno}] Phát hiện '_' chưa escape ngoài math mode: {line.strip()[:120]}")
            break
    return errors


def collect_bib_keys(bib_path: Path) -> Set[str]:
    text = bib_path.read_text(encoding="utf-8")
    return set(re.findall(r"@\w+\{([^,\s]+)\s*,", text))


def collect_all_labels() -> Set[str]:
    labels: Set[str] = set()
    for tex_file in TV2_SECTION_FILES:
        clean = strip_comments(tex_file.read_text(encoding="utf-8"))
        labels.update(re.findall(r"\\label\{([^}]+)\}", clean))
    return labels


def parse_vn_float(s: str) -> float:
    """Chuyển chuỗi số kiểu Việt Nam (vd '1.479,8', '94,74', '$-$0,30\\%', '+1,55\\%') sang float."""
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("\\%", "").replace("%", "").replace("\\times", "").replace("×", "")
    s = s.replace(" ", "").strip()
    # Chuẩn hóa dấu trừ unicode hoặc LaTeX
    s = s.replace("−", "-")
    # Nếu có dấu phẩy thập phân kiểu VN: bỏ dấu chấm phân cách nghìn rồi đổi ',' -> '.'
    if "," in s:
        s = s.replace(".", "").replace(",", ".")
    return float(s)


def check_tv2_numerical_truth() -> Tuple[int, List[str]]:
    """Đối chiếu từng số liệu trong các bảng TV2 (report/acl_latex/full_report.tex) với JSON gốc."""
    errors: List[str] = []
    checks = 0

    # 1. Nạp nguồn chân lý gốc từ outputs/logs/exp* và outputs/tables/
    canonical: Dict[str, Dict[str, float]] = {}
    for d in sorted((ROOT / "outputs" / "logs").glob("exp*")):
        summ_path = d / "summary.json"
        tm_path = ROOT / "outputs" / "tables" / f"{d.name}_test_metrics.json"
        metrics_path = d / "metrics.jsonl"
        if not (summ_path.exists() and tm_path.exists() and metrics_path.exists()):
            continue
        summ = json.loads(summ_path.read_text(encoding="utf-8"))
        tm = json.loads(tm_path.read_text(encoding="utf-8"))
        lines = [json.loads(l) for l in metrics_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        vrams = [l["metrics"]["gpu/max_memory_mb"] for l in lines if "gpu/max_memory_mb" in l.get("metrics", {})]
        canonical[d.name] = {
            "dev_f1": round(summ["best_dev_f1_micro"] * 100, 2),
            "p": round(tm["overall"]["precision"] * 100, 2),
            "r": round(tm["overall"]["recall"] * 100, 2),
            "f1": round(tm["overall"]["f1"] * 100, 2),
            "macro": round(tm["macro_f1"] * 100, 2),
            "time_s": round(summ["total_training_time_s"], 1),
            "vram_mb": round(max(vrams), 1) if vrams else 0.0,
        }

    gc = json.loads((ROOT / "outputs" / "tables" / "granularity_comparison_summary.json").read_text(encoding="utf-8"))
    gran_seq = {e["exp_id"]: e["test_seq_stats"] for e in gc["plm_experiments"]}
    boot = gc["paired_bootstrap"]

    report_tex = "\n".join(
        strip_comments(p.read_text(encoding="utf-8"))
        for p in TV2_SECTION_FILES
        if p.exists()
    )

    def assert_close(label: str, actual: float, expected: float, tol: float = 0.015):
        nonlocal checks
        checks += 1
        if abs(actual - expected) > tol:
            errors.append(f"[TRUTH MISMATCH] {label}: LaTeX={actual} != JSON={expected}")

    # 2. Kiểm tra Bảng tab:plm-ablation trong full_report.tex
    ablation_map = {
        "exp03": "exp03_phobert_freeze_backbone",
        "exp05": "exp05_phobert_freeze_embeddings",
        "exp01": "exp01_phobert_baseline",
        "exp08": "exp08_phobert_sched_cosine",
        "exp10": "exp10_phobert_pooling_concat4",
        "exp02": "exp02_xlmr_baseline",
    }
    m_abl = re.search(r"\\label\{tab:plm-ablation\}", report_tex)
    if not m_abl:
        errors.append("Không tìm thấy bảng tab:plm-ablation")
    else:
        abl_block = report_tex[report_tex.rfind("\\begin{table", 0, m_abl.start()):m_abl.end()]
        for short_id, full_id in ablation_map.items():
            row_m = re.search(rf".*\\texttt\{{{short_id}\}}.*\\\\", abl_block)
            if not row_m:
                errors.append(f"[tab:plm-ablation] Thiếu dòng {short_id}")
                continue
            cols = [c.strip() for c in row_m.group(0).rstrip("\\").split("&")]
            # cols: [name, params, vram, time, dev, p, r, f1, macro]
            ref = canonical[full_id]
            assert_close(f"tab:plm-ablation {short_id} VRAM", parse_vn_float(cols[2]), ref["vram_mb"], tol=0.15)
            assert_close(f"tab:plm-ablation {short_id} Time", parse_vn_float(cols[3]), ref["time_s"], tol=0.15)
            assert_close(f"tab:plm-ablation {short_id} DevF1", parse_vn_float(cols[4]), ref["dev_f1"])
            assert_close(f"tab:plm-ablation {short_id} TestP", parse_vn_float(cols[5]), ref["p"])
            assert_close(f"tab:plm-ablation {short_id} TestR", parse_vn_float(cols[6]), ref["r"])
            assert_close(f"tab:plm-ablation {short_id} MicroF1", parse_vn_float(cols[7]), ref["f1"])
            assert_close(f"tab:plm-ablation {short_id} MacroF1", parse_vn_float(cols[8]), ref["macro"])

    # 3. Kiểm tra Bảng tab:plm-granularity trong full_report.tex
    gran_map = {
        "exp01": "exp01_phobert_baseline",
        "exp13": "exp13_phobert_vlsp_syllable",
        "exp02": "exp02_xlmr_baseline",
        "exp14": "exp14_xlmr_vlsp_word",
        "exp15": "exp15_phobert_phoner_word",
        "exp16": "exp16_phobert_phoner_syllable",
        "exp17": "exp17_xlmr_phoner_syllable",
        "exp18": "exp18_xlmr_phoner_word",
    }
    m_gr = re.search(r"\\label\{tab:plm-granularity\}", report_tex)
    if not m_gr:
        errors.append("Không tìm thấy bảng tab:plm-granularity")
    else:
        gr_block = report_tex[report_tex.rfind("\\begin{table", 0, m_gr.start()):m_gr.end()]
        for short_id, full_id in gran_map.items():
            row_m = re.search(rf".*\\texttt\{{{short_id}\}}.*\\\\", gr_block)
            if not row_m:
                errors.append(f"[tab:plm-granularity] Thiếu dòng {short_id}")
                continue
            cols = [c.strip() for c in row_m.group(0).rstrip("\\").split("&")]
            # cols: [dataset_empty, model, P, R, MicroF1, MacroF1, Time, VRAM, Tok->SW (Fert)]
            ref = canonical[full_id]
            ts = gran_seq[full_id]
            assert_close(f"tab:plm-granularity {short_id} P", parse_vn_float(cols[2]), ref["p"])
            assert_close(f"tab:plm-granularity {short_id} R", parse_vn_float(cols[3]), ref["r"])
            assert_close(f"tab:plm-granularity {short_id} MicroF1", parse_vn_float(cols[4]), ref["f1"])
            assert_close(f"tab:plm-granularity {short_id} MacroF1", parse_vn_float(cols[5]), ref["macro"])
            assert_close(f"tab:plm-granularity {short_id} Time", parse_vn_float(cols[6]), ref["time_s"], tol=0.15)
            assert_close(f"tab:plm-granularity {short_id} VRAM", parse_vn_float(cols[7]), ref["vram_mb"], tol=0.15)
            # Parse Tok -> SW (Fert)
            m_seq = re.search(r"([0-9,]+)\s*\$\\to\$\s*([0-9,]+)\s*\(([0-9,]+)\$\\times\$\)", cols[8])
            if not m_seq:
                errors.append(f"[tab:plm-granularity] Không đọc được cột chuỗi {short_id}: {cols[8]}")
            else:
                assert_close(f"tab:plm-granularity {short_id} AvgTok", parse_vn_float(m_seq.group(1)), round(ts["avg_tokens"], 2))
                assert_close(f"tab:plm-granularity {short_id} AvgSW", parse_vn_float(m_seq.group(2)), round(ts["avg_subwords"], 2))
                assert_close(f"tab:plm-granularity {short_id} Fert", parse_vn_float(m_seq.group(3)), round(ts["subword_fertility"], 2))

    # 4. Kiểm tra Bảng tab:plm-bootstrap trong full_report.tex
    m_bs = re.search(r"\\label\{tab:plm-bootstrap\}", report_tex)
    if not m_bs:
        errors.append("Không tìm thấy bảng tab:plm-bootstrap")
    else:
        bs_block = report_tex[report_tex.rfind("\\begin{table", 0, m_bs.start()):m_bs.end()]
        bs_rows = [
            ("vlsp_phobert_word_vs_syllable", "VLSP 2016", r"PhoBERT \(Word\) vs\.? PhoBERT \(Syl\)"),
            ("vlsp_xlmr_syllable_vs_word", "VLSP 2016", r"XLM-R \(Syl\) vs\.? XLM-R \(Word\)"),
            ("vlsp_phobert_word_vs_xlmr_syllable", "VLSP 2016", r"PhoBERT \(Word\) vs\.? XLM-R \(Syl\)"),
            ("phoner_phobert_word_vs_syllable", "PhoNER", r"PhoBERT \(Word\) vs\.? PhoBERT \(Syl\)"),
            ("phoner_xlmr_syllable_vs_word", "PhoNER", r"XLM-R \(Syl\) vs\.? XLM-R \(Word\)"),
            ("phoner_phobert_word_vs_xlmr_syllable", "PhoNER", r"PhoBERT \(Word\) vs\.? XLM-R \(Syl\)"),
        ]
        if "\\textbf{PhoNER}" not in bs_block:
            errors.append("[tab:plm-bootstrap] Không tìm thấy phân đoạn \\textbf{PhoNER}")
        else:
            vlsp_part, phoner_part = bs_block.split("\\textbf{PhoNER}", 1)
            for key, ds_label, pat in bs_rows:
                part = vlsp_part if ds_label == "VLSP 2016" else phoner_part
                row_m = re.search(rf".*{pat}.*\\\\", part)
                if not row_m:
                    errors.append(f"[tab:plm-bootstrap] Thiếu dòng {key}")
                    continue
                cols = [c.strip() for c in row_m.group(0).rstrip("\\").split("&")]
                ref = boot[key]
                assert_close(f"tab:plm-bootstrap {key} delta", parse_vn_float(cols[2]), round(ref["delta_f1"] * 100, 2))
                assert_close(f"tab:plm-bootstrap {key} p-val", parse_vn_float(cols[4]), round(ref["p_value_two_sided"], 4), tol=0.0005)
                wlt = [int(x.strip().replace(".", "")) for x in cols[5].split("/")]
                assert_close(f"tab:plm-bootstrap {key} win", float(wlt[0]), float(ref["sentence_a_better"]), tol=0.0)
                assert_close(f"tab:plm-bootstrap {key} lose", float(wlt[1]), float(ref["sentence_b_better"]), tol=0.0)
                assert_close(f"tab:plm-bootstrap {key} tie", float(wlt[2]), float(ref["sentence_ties"]), tol=0.0)

    return checks, errors


def main() -> int:
    print("==============================================================================")
    print("KIỂM ĐỊNH BÁO CÁO ACL LATEX — THÀNH VIÊN 2 (NHÁNH PRETRAINED PLM)")
    print("==============================================================================")

    all_errors: List[str] = []

    # 1. Kiểm tra trình biên dịch LaTeX cục bộ
    compilers = {cmd: shutil.which(cmd) for cmd in ("xelatex", "lualatex", "pdflatex", "bibtex", "latexmk")}
    installed = [k for k, v in compilers.items() if v]
    print(f"[1] Trình biên dịch LaTeX cục bộ: {installed if installed else 'Không cài đặt (dự án dùng Overleaf + XeLaTeX)'}")

    # 2. Cú pháp LaTeX cho tệp báo cáo full_report.tex
    print("[2] Kiểm tra cú pháp môi trường, ngoặc nhọn và ký tự '_' chưa escape...")
    for f in TV2_SECTION_FILES:
        tex = f.read_text(encoding="utf-8")
        all_errors.extend(check_balanced_environments(tex, f.name))
        all_errors.extend(check_balanced_braces(tex, f.name))
        all_errors.extend(check_unescaped_underscores(tex, f.name))

    # 3. Tham chiếu chéo, trích dẫn BibTeX và tệp hình ảnh
    print("[3] Kiểm tra \\label/\\ref, trích dẫn filecontents* BibTeX và đường dẫn \\includegraphics...")
    bib_keys = collect_bib_keys(BIB_PATH)
    all_labels = collect_all_labels()
    all_refs: Set[str] = set()
    img_count = 0
    cite_count = 0

    for f in TV2_SECTION_FILES:
        clean = strip_comments(f.read_text(encoding="utf-8"))
        for ref in re.findall(r"\\ref\{([^}]+)\}", clean):
            all_refs.add(ref)
            if ref not in all_labels:
                all_errors.append(f"[{f.name}] \\ref{{{ref}}} không tìm thấy \\label tương ứng.")
        for cite_grp in re.findall(r"\\cite(?:alt|alp|p|t)?\{([^}]+)\}", clean):
            for key in [k.strip() for k in cite_grp.split(",") if k.strip()]:
                cite_count += 1
                if key not in bib_keys:
                    all_errors.append(f"[{f.name}] Khóa trích dẫn '{key}' không tồn tại trong khối BibTeX của full_report.tex.")
        for img_rel in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean):
            img_count += 1
            # Full report đọc ảnh từ đường dẫn gốc repo hoặc outputs/figures/
            img_abs = next((p for p in ((REPORT_DIR / img_rel).resolve(),
                                        (REPORT_DIR / "../../outputs/figures" / img_rel).resolve())
                            if p.exists()), (REPORT_DIR / img_rel).resolve())
            if not img_abs.exists() or img_abs.stat().st_size == 0:
                all_errors.append(f"[{f.name}] Không tìm thấy hình ảnh: {img_rel} (resolved: {img_abs})")

    # Xác nhận mọi bảng & hình của TV2 đều được gọi bằng \ref{}
    tv2_required_labels = [
        "tab:plm-ablation",
        "tab:plm-granularity",
        "tab:plm-bootstrap",
        "tab:plm-case-studies",
        "fig:plm-convergence",
        "fig:plm-granularity-f1",
        "fig:plm-seq-len",
        "fig:attn-layers",
        "fig:attn-heads",
        "fig:attn-phoner-compare",
    ]
    verified_labels = 0
    for lbl in tv2_required_labels:
        if lbl not in all_labels:
            all_errors.append(f"Thiếu \\label{{{lbl}}} của TV2.")
        elif lbl not in all_refs:
            all_errors.append(f"Nhãn \\label{{{lbl}}} chưa được tham chiếu bằng \\ref{{}} trong văn bản.")
        else:
            verified_labels += 1

    # 4. Đối chiếu tính trung thực tuyệt đối từng số liệu với JSON gốc
    print("[4] Đối chiếu tự động số liệu bảng TV2 với tệp JSON gốc...")
    num_checks, truth_errors = check_tv2_numerical_truth()
    all_errors.extend(truth_errors)

    print("------------------------------------------------------------------------------")
    print(f"Tổng số khóa trích dẫn đã kiểm:    {cite_count}")
    print(f"Tổng số hình ảnh đã xác minh:      {img_count}")
    print(f"Tổng số nhãn TV2 có \\ref đầy đủ:   {verified_labels}/{len(tv2_required_labels)}")
    print(f"Tổng số phép đối chiếu JSON gốc:   {num_checks}")
    print(f"Tổng số lỗi phát hiện:             {len(all_errors)}")
    print("------------------------------------------------------------------------------")

    for e in all_errors:
        print(f"[FAIL] {e}")

    if all_errors:
        print("\nKET QUA: THAT BAI — Can sua cac loi tren.")
        return 1

    print("\nKET QUA: DAT 100% — Tat ca cu phap, trich dan, hinh anh va so lieu TV2 khop tuyet doi JSON goc.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
