.PHONY: help install download prep test reproduce demo

PYTHON ?= python
export PYTHONUTF8 = 1

help:
	@echo "Các lệnh khả dụng trong dự án DeepLearning-NER:"
	@echo "  make install    - Cài đặt các thư viện từ requirements.txt"
	@echo "  make download   - Tải toàn bộ dữ liệu (PhoNER_COVID19 & VLSP 2016) và checkpoint"
	@echo "  make prep       - Tiền xử lý dữ liệu về chuẩn JSONL (mức từ & âm tiết)"
	@echo "  make test       - Chạy toàn bộ 21 tệp kiểm thử (pytest: test_*.py và tests_*.py)"
	@echo "  make reproduce  - Tái tạo bảng kết quả chính (scripts/reproduce_main_table.sh)"
	@echo "  make demo       - Chạy ứng dụng trình diễn tại http://127.0.0.1:7860"

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

download:
	PYTHON_BIN=$(PYTHON) bash data/download_data.sh

prep:
	$(PYTHON) -m src.data_prep.process_phoner
	$(PYTHON) -m src.data_prep.process_vlsp

test:
	$(PYTHON) -m pytest tests/ -v

reproduce:
	PYTHON_BIN=$(PYTHON) bash scripts/reproduce_main_table.sh

demo:
	$(PYTHON) demo/app.py
