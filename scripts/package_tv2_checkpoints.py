"""
package_tv2_checkpoints.py - Đóng gói 4 checkpoint cốt lõi của Nhánh 2 (Pretrained PLM)
sang định dạng gọn FP16 (loại bỏ optimizer/scheduler state, giữ nguyên trọng số & tokenizer)
thành một tệp ZIP duy nhất để tải lên Google Drive / Hugging Face Hub và tích hợp vào
data/download_data.sh.

Cách dùng:
    python scripts/package_tv2_checkpoints.py --output pretrained_checkpoints_fp16.zip
"""
import argparse
import tempfile
import zipfile
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
CKPT_ROOT = ROOT / "outputs" / "checkpoints" / "pretrained"

CORE_EXPERIMENTS = [
    "exp15_phobert_phoner_word",      # Dùng trực tiếp trong demo/app.py
    "exp10_phobert_pooling_concat4",  # Đỉnh VLSP 2016 (94.74% Micro-F1)
    "exp17_xlmr_phoner_syllable",     # Đỉnh PhoNER_COVID19 (94.11% Micro-F1)
    "exp02_xlmr_baseline",            # XLM-R VLSP 2016 (93.47% Micro-F1)
]


def export_fp16_checkpoint(src_pt: Path, dst_pt: Path) -> None:
    """Chuyển trọng số checkpoint sang FP16 và bỏ optimizer state để giảm ~70% dung lượng."""
    ckpt = torch.load(src_pt, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"]
    compact_state = {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in state.items()
    }
    compact_ckpt = {
        "epoch": ckpt.get("epoch"),
        "model_state_dict": compact_state,
        "optimizer_state_dict": None,
        "scheduler_state_dict": None,
        "scaler_state_dict": None,
        "config": ckpt["config"],
        "id2tag": ckpt["id2tag"],
        "tag2id": ckpt.get("tag2id"),
        "best_f1": ckpt.get("best_f1"),
        "metrics": ckpt.get("metrics"),
        "seed": ckpt.get("seed", 42),
        "pooling_strategy": ckpt.get("pooling_strategy"),
        "pytorch_version": str(torch.__version__),
        "saved_fp16": True,
    }
    dst_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(compact_ckpt, dst_pt)


def main() -> None:
    """Đóng gói 4 thư mục checkpoint cốt lõi (FP16 + tokenizer files) thành tệp ZIP."""
    parser = argparse.ArgumentParser(description="Đóng gói checkpoint Nhánh 2 dạng FP16 ZIP.")
    parser.add_argument(
        "--output",
        type=str,
        default="pretrained_checkpoints_fp16.zip",
        help="Đường dẫn tệp ZIP đầu ra (nên đặt ngoài thư mục Git hoặc tải lên Google Drive rồi xóa).",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=CORE_EXPERIMENTS,
        help="Danh sách thư mục thí nghiệm cần đóng gói.",
    )
    args = parser.parse_args()
    out_zip = Path(args.output).resolve()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for exp_name in args.experiments:
                exp_dir = CKPT_ROOT / exp_name
                src_pt = exp_dir / "best_model.pt"
                if not src_pt.exists():
                    raise FileNotFoundError(f"Thiếu checkpoint: {src_pt}")
                dst_pt = tmp_root / exp_name / "best_model.pt"
                export_fp16_checkpoint(src_pt, dst_pt)
                zf.write(dst_pt, arcname=f"{exp_name}/best_model.pt")
                print(
                    f"  [OK] {exp_name}/best_model.pt: "
                    f"{src_pt.stat().st_size / (1024**2):.1f} MB -> {dst_pt.stat().st_size / (1024**2):.1f} MB (FP16)"
                )
                for f in sorted(exp_dir.iterdir()):
                    if f.is_file() and f.name != "best_model.pt":
                        zf.write(f, arcname=f"{exp_name}/{f.name}")

    print(f"\nHoàn tất gói checkpoint: {out_zip} ({out_zip.stat().st_size / (1024**2):.1f} MB)")


if __name__ == "__main__":
    main()
