# =============================================
# SiagaAI ML Backend — Makefile
# =============================================

.PHONY: install pipeline dataset preprocess train evaluate run test clean

# Install semua dependencies
install:
	pip install -r requirements.txt

# Jalankan full pipeline: dataset → preprocess → train → evaluate
pipeline: install
	@echo "=== Step 1: Build Dataset ==="
	python scripts/01_build_dataset.py
	@echo ""
	@echo "=== Step 2: Preprocess ==="
	python scripts/02_preprocess.py
	@echo ""
	@echo "=== Step 3: Train Model ==="
	python scripts/03_train.py
	@echo ""
	@echo "=== Step 4: Evaluate ==="
	python scripts/04_evaluate.py
	@echo ""
	@echo "Pipeline selesai! Jalankan: make run"

# Step individual
dataset:
	python scripts/01_build_dataset.py

preprocess:
	python scripts/02_preprocess.py

train:
	python scripts/03_train.py

evaluate:
	python scripts/04_evaluate.py

# Jalankan API server
run:
	uvicorn main:app --reload --port 8000

run-prod:
	uvicorn main:app --host 0.0.0.0 --port 8000 --workers 2

# Jalankan unit tests
test:
	python -m pytest tests/test_ml.py -v --tb=short

test-quick:
	python -m pytest tests/test_ml.py -v --tb=short -x

# Bersihkan file generated
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache/

clean-data:
	rm -rf data/raw/ data/processed/

clean-models:
	rm -rf models/
	@echo "Models dihapus. Jalankan 'make pipeline' untuk retrain."

# All in one: install + pipeline + run
start: pipeline run
