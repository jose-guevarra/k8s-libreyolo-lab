# Two images from one file:
#   --target export    has PyTorch; runs once as a Job
#   --target detector  no PyTorch; this is what serves and scales
FROM python:3.12-slim AS export
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
# CPU-only torch first, so libreyolo does not pull in CUDA packages
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir "libreyolo[onnx]==1.8.0"
COPY export_model.py .
RUN useradd -u 10001 app
USER 10001
ENV HOME=/tmp
CMD ["python", "export_model.py"]

FROM python:3.12-slim AS detector
WORKDIR /app
# --no-deps leaves out PyTorch; the next line adds only what ONNX serving needs
RUN pip install --no-cache-dir --no-deps libreyolo==1.8.0 \
 && pip install --no-cache-dir onnxruntime numpy Pillow opencv-python-headless PyYAML \
    requests fastapi uvicorn python-multipart "psycopg[binary,pool]" prometheus-client
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY main.py worker.py split.py ./
RUN useradd -u 10001 app
USER 10001
# One shared memory arena: without this, memory grows with concurrent requests
ENV HOME=/tmp MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=65536
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
