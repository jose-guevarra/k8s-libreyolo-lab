import os, threading, uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from libreyolo.backends.onnx import OnnxBackend  # does not import PyTorch
from PIL import Image, UnidentifiedImageError
from prometheus_client import Histogram, make_asgi_app
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

MODEL_PATH = os.environ.get("MODEL_PATH", "/models/LibreYOLO9t.onnx")
IMAGE_DIR = Path(os.environ.get("IMAGE_DIR", "/data/images"))
CONF = float(os.environ.get("CONF_THRESHOLD", "0.25"))
POD = os.environ.get("POD_NAME", "local")
NODE = os.environ.get("NODE_NAME", "local")

LATENCY = Histogram("inference_seconds", "Model inference time")
SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
  id bigserial PRIMARY KEY, image_id uuid NOT NULL, label text NOT NULL,
  confidence real NOT NULL, x1 real, y1 real, x2 real, y2 real,
  pod text, created_at timestamptz NOT NULL DEFAULT now());
"""

# libpq reads PGHOST, PGUSER, PGPASSWORD and PGDATABASE from the environment.
pool = ConnectionPool("", min_size=1, max_size=2, open=False,
                      kwargs={"row_factory": dict_row, "connect_timeout": 3})
lock = threading.Lock()
model = None


@asynccontextmanager
async def lifespan(app):
    global model
    pool.open()
    pool.wait(timeout=30)
    with pool.connection() as c:
        # The lock stops several new replicas racing on CREATE TABLE.
        c.execute("SELECT pg_advisory_xact_lock(42)")
        c.execute(SCHEMA)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    model = OnnxBackend(MODEL_PATH)
    yield
    pool.close()


app = FastAPI(lifespan=lifespan)
app.mount("/metrics", make_asgi_app())


@app.get("/livez")
def livez():
    return {"ok": True}


@app.get("/readyz")
def readyz():
    try:
        with pool.connection(timeout=2) as c:
            c.execute("SELECT 1")
    except Exception:
        raise HTTPException(503, "database unavailable")
    return {"ok": True, "pod": POD}


@app.post("/detect")
def detect(file: UploadFile):
    image_id = uuid.uuid4()
    with lock:  # one photo in memory at a time keeps the pod small
        try:
            img = Image.open(file.file)
            img.draft("RGB", (1920, 1920))  # JPEGs decode straight to a smaller size
            img = img.convert("RGB")
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "not an image")
        img.thumbnail((1920, 1920))
        img.save(IMAGE_DIR / f"{image_id}.jpg")
    #    with LATENCY.time():
    #        r = model(img, conf=CONF)
    #rows = [(image_id, r.names[int(k)], float(s), *map(float, b), POD)
    #        for b, s, k in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.cls)]
    rows = [(image_id)]
    with pool.connection() as c, c.cursor() as cur:
        cur.executemany(
            "INSERT INTO jobs (image_id)"
            " VALUES (%s)", rows)
    return {
            "image_id": str(image_id), "pod": POD, "node": NODE,
            "jobs": [{"job_id": str(x)} for x in rows]
    }


@app.get("/detections")
def detections(limit: int = 20):
    with pool.connection() as c:
        return c.execute("SELECT * FROM detections ORDER BY id DESC LIMIT %s",
                         (min(limit, 200),)).fetchall()


@app.get("/jobs/{id}")
def jobs(
    id: str,
    limit: int = 2
    ):
    with pool.connection() as c:
        return c.execute("SELECT * FROM jobs WHERE id = %s ORDER BY id DESC LIMIT %s",
                         (id, min(limit, 200),)).fetchall()
