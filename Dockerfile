FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Jalankan pipeline training saat build (opsional)
# Uncomment baris di bawah jika ingin model di-train saat docker build:
# RUN python scripts/01_build_dataset.py && \
#     python scripts/02_preprocess.py && \
#     python scripts/03_train.py

# Expose port
EXPOSE 8000

# Startup: auto-train jika model belum ada, lalu jalankan server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
