"""
export_comparison_tables.py - Tổng hợp động kết quả thí nghiệm cắt bỏ Pretrained PLM (VLSP 2016)
từ nguồn chân lý thực tế (outputs/logs/exp*/{config.json,summary.json,metrics.jsonl} và
outputs/tables/exp*_test_metrics.json) ra JSON, Markdown và LaTeX chuẩn ACL (đã escape '_').
"""
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent

# Danh mục 6 thí nghiệm cắt bỏ chính trên VLSP 2016 kèm nhãn hiển thị chuẩn
ABLATION_SPECS = [
    ("exp01_phobert_baseline", "Baseline", "PhoBERT-base-v2", "Full fine-tuning (0 freeze)"),
    ("exp02_xlmr_baseline", "Baseline", "XLM-RoBERTa-base", "Full fine-tuning (0 freeze)"),
    ("exp03_phobert_freeze_backbone", "Nhóm A - Freezing", "PhoBERT-base-v2", "Frozen backbone (Head-only)"),
    ("exp05_phobert_freeze_embeddings", "Nhóm A - Freezing", "PhoBERT-base-v2", "Freeze embeddings"),
    ("exp08_phobert_sched_cosine", "Nhóm B - Scheduler", "PhoBERT-base-v2", "Full fine-tuning (0 freeze)"),
    ("exp10_phobert_pooling_concat4", "Nhóm C - Pooling", "PhoBERT-base-v2", "Full fine-tuning (0 freeze)"),
]

# Số tham số kiến trúc cố định cho tác vụ VLSP 9 nhãn (khớp outputs/tables/plm_model_parameters.json)
PARAM_COUNTS = {
    "exp01_phobert_baseline": (135005193, 135005193),
    "exp02_xlmr_baseline": (278050569, 278050569),
    "exp03_phobert_freeze_backbone": (6921, 135005193),
    "exp05_phobert_freeze_embeddings": (85651977, 135005193),
    "exp08_phobert_sched_cosine": (135005193, 135005193),
    "exp10_phobert_pooling_concat4": (135025929, 135025929),
}


def _escape_latex(text: str) -> str:
    """Escape các ký tự đặc biệt LaTeX để đảm bảo bảng biên dịch không lỗi."""
    return text.replace("_", "\\_")


def load_experiments_summary() -> List[Dict[str, Any]]:
    """Đọc động toàn bộ chỉ số, thời gian chạy và VRAM từ log và bảng metrics gốc."""
    rows: List[Dict[str, Any]] = []
    for exp_id, group, model_label, freeze_desc in ABLATION_SPECS:
        log_dir = ROOT / "outputs" / "logs" / exp_id
        cfg = json.loads((log_dir / "config.json").read_text(encoding="utf-8"))
        summary = json.loads((log_dir / "summary.json").read_text(encoding="utf-8"))
        metrics_json = json.loads(
            (ROOT / "outputs" / "tables" / f"{exp_id}_test_metrics.json").read_text(encoding="utf-8")
        )

        # Lấy đỉnh VRAM thực tế từ metrics.jsonl
        vram_values: List[float] = []
        metrics_log_path = log_dir / "metrics.jsonl"
        if metrics_log_path.exists():
            for line in metrics_log_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line).get("metrics", {})
                if "gpu/max_memory_mb" in rec and rec["gpu/max_memory_mb"]:
                    vram_values.append(float(rec["gpu/max_memory_mb"]))

        max_vram = round(max(vram_values), 1) if vram_values else round(float(summary.get("max_gpu_memory_mb", 0.0)), 1)
        runtime_s = round(float(summary["total_training_time_s"]), 1)
        trainable_params, total_params = PARAM_COUNTS[exp_id]
        trainable_pct = round(trainable_params / total_params * 100.0, 3)

        ov = metrics_json["overall"]
        per_type = {k: round(float(v["f1"]), 4) for k, v in metrics_json["per_type"].items()}

        rows.append({
            "id": exp_id,
            "group": group,
            "model": model_label,
            "granularity": cfg["data"]["granularity"],
            "freezing": freeze_desc,
            "pooling": cfg["model"]["pooling_strategy"],
            "scheduler": cfg["train"]["lr_scheduler"],
            "epochs": int(cfg["train"]["num_epochs"]),
            "trainable_params": trainable_params,
            "total_params": total_params,
            "trainable_pct": trainable_pct,
            "runtime_s": runtime_s,
            "vram_mb": max_vram,
            "dev_f1": round(float(summary["best_dev_f1_micro"]), 4),
            "test_p": round(float(ov["precision"]), 4),
            "test_r": round(float(ov["recall"]), 4),
            "test_f1": round(float(ov["f1"]), 4),
            "test_macro_f1": round(float(metrics_json["macro_f1"]), 4),
            "per_type_f1": per_type,
        })
    return rows


def main() -> None:
    """Xuất plm_experiment_comparison.{json,md,tex} đồng bộ tuyệt đối với summary.json."""
    experiments_summary = load_experiments_summary()
    out_dir = ROOT / "outputs" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. JSON
    with (out_dir / "plm_experiment_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(experiments_summary, f, indent=2, ensure_ascii=False)

    # 2. Markdown
    md_lines = [
        "# Bảng Tổng Hợp Kết Quả Thực Nghiệm Pretrained PLM (VLSP 2016 Test Set)",
        "",
        "| ID | Nhóm | Mô hình (Cấp độ) | Đóng băng | Pooling | Scheduler | Trainable (%) | VRAM (MB) | Thời gian (s) | Best Dev F1 | Test P | Test R | **Test Micro-F1** | **Test Macro-F1** |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    best_id = max(experiments_summary, key=lambda x: x["test_f1"])["id"] if experiments_summary else ""
    for e in experiments_summary:
        is_best = e["id"] == best_id
        f1_str = f"**{e['test_f1']*100:.2f}%**" if is_best else f"{e['test_f1']*100:.2f}%"
        mac_str = f"**{e['test_macro_f1']*100:.2f}%**" if is_best else f"{e['test_macro_f1']*100:.2f}%"
        md_lines.append(
            f"| `{e['id']}` | {e['group']} | {e['model']} ({e['granularity']}) | {e['freezing']} | `{e['pooling']}` | `{e['scheduler']}` | "
            f"{e['trainable_params']:,} ({e['trainable_pct']:.2f}%) | {e['vram_mb']:.1f} | {e['runtime_s']:.1f} | "
            f"{e['dev_f1']*100:.2f}% | {e['test_p']*100:.2f}% | {e['test_r']*100:.2f}% | {f1_str} | {mac_str} |"
        )

    md_lines += [
        "",
        "## Chi Tiết F1 Theo Từng Loại Thực Thể (Per-type Entity F1 - VLSP 2016)",
        "",
        "| ID Thí Nghiệm | Mô hình | PER | LOC | ORG | MISC | **Micro-F1** | **Macro-F1** |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for e in experiments_summary:
        pt = e["per_type_f1"]
        md_lines.append(
            f"| `{e['id']}` | {e['model']} ({e['pooling']}) | {pt['PER']*100:.2f}% | {pt['LOC']*100:.2f}% | "
            f"{pt['ORG']*100:.2f}% | {pt['MISC']*100:.2f}% | **{e['test_f1']*100:.2f}%** | **{e['test_macro_f1']*100:.2f}%** |"
        )
    (out_dir / "plm_experiment_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 3. LaTeX (đã escape '_' và không dùng ký tự backtick)
    tex_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "\\textbf{Thí nghiệm} & \\textbf{Cấu hình} & \\textbf{Trainable} & \\textbf{VRAM (MB)} & \\textbf{Time (s)} & \\textbf{Dev F1} & \\textbf{Test P} & \\textbf{Test R} & \\textbf{Test F1 (Micro/Macro)} \\\\",
        "\\midrule",
    ]
    for e in experiments_summary:
        name = _escape_latex(e["model"]) + f" ({_escape_latex(e['granularity'])})"
        if e["id"] == "exp03_phobert_freeze_backbone":
            cfg_str = "Frozen backbone"
        elif e["id"] == "exp05_phobert_freeze_embeddings":
            cfg_str = "Freeze embeddings"
        elif e["id"] == "exp08_phobert_sched_cosine":
            cfg_str = "Cosine scheduler"
        elif e["id"] == "exp10_phobert_pooling_concat4":
            cfg_str = "Pooling \\texttt{concat\\_4}"
        else:
            cfg_str = "Baseline (\\texttt{last}, linear)"

        f1_col = f"{e['test_f1']*100:.2f} / {e['test_macro_f1']*100:.2f}"
        if e["id"] == best_id:
            f1_col = f"\\textbf{{{f1_col}}}"

        tex_lines.append(
            f"{name} & {cfg_str} & {e['trainable_pct']:.2f}\\% & {e['vram_mb']:.1f} & {e['runtime_s']:.1f} & "
            f"{e['dev_f1']*100:.2f} & {e['test_p']*100:.2f} & {e['test_r']*100:.2f} & {f1_col} \\\\"
        )

    tex_lines += [
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\caption{Tổng hợp kết quả thực nghiệm cắt bỏ (Ablation) của nhánh Pretrained PLM trên tập test VLSP 2016 (1.872 câu, 1.804 thực thể, \\texttt{seed=42}).}",
        "\\label{tab:plm_ablation_comparison}",
        "\\end{table*}",
    ]
    (out_dir / "plm_experiment_comparison.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"Đã xuất thành công {len(experiments_summary)} cấu hình vào {out_dir / 'plm_experiment_comparison.{json,md,tex}'}")


if __name__ == "__main__":
    main()
