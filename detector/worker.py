"""Claims queued photos from Postgres, runs the model, stores the detections."""
import os, signal, time, traceback
from pathlib import Path

from libreyolo.backends.onnx import OnnxBackend  # does not import PyTorch
from PIL import Image
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

MODEL_PATH = os.environ.get("MODEL_PATH", "/models/LibreYOLO9t.onnx")
IMAGE_DIR = Path(os.environ.get("IMAGE_DIR", "/data/images"))
CONF = float(os.environ.get("CONF_THRESHOLD", "0.25"))
POD = os.environ.get("POD_NAME", "local")
MAX_ATTEMPTS = 3

CLAIM = """
UPDATE jobs SET status = 'running', locked_at = now(), attempts = attempts + 1
WHERE id = (
  SELECT id FROM jobs
  WHERE status = 'queued'
     OR (status = 'running' AND locked_at < now() - interval '5 minutes')
  ORDER BY id FOR UPDATE SKIP LOCKED LIMIT 1)
RETURNING id, image_id, attempts;
"""

running = True


def stop(*_):
    """Kubernetes sends SIGTERM: finish the current job, then exit."""
    global running
    running = False


def process(pool, model, job):
    image_id = job["image_id"]
    img = Image.open(IMAGE_DIR / f"{image_id}.jpg").convert("RGB")
    r = model(img, conf=CONF)
    rows = [(image_id, r.names[int(k)], float(s), *map(float, b), POD)
            for b, s, k in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.cls)]
    # Transaction 2: results and status are saved together, or not at all.
    with pool.connection() as c, c.cursor() as cur:
        cur.executemany(
            "INSERT INTO detections (image_id,label,confidence,x1,y1,x2,y2,pod)"
            " VALUES (%s,%s,%s,%s,%s,%s,%s,%s)", rows)
        cur.execute("UPDATE jobs SET status = 'done' WHERE id = %s", (job["id"],))
    return len(rows)


def main():
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    model = OnnxBackend(MODEL_PATH)
    # libpq reads PGHOST, PGUSER, PGPASSWORD and PGDATABASE from the environment.
    with ConnectionPool("", min_size=1, max_size=2, open=True,
                        check=ConnectionPool.check_connection,
                        kwargs={"row_factory": dict_row, "connect_timeout": 3}) as pool:
        pool.wait(timeout=30)
        print("worker ready", flush=True)
        while running:
            # Transaction 1: claim a job. Leaving the block commits it.
            with pool.connection() as c:
                job = c.execute(CLAIM).fetchone()
            if job is None:
                time.sleep(1)
                continue
            try:
                n = process(pool, model, job)
                print(f"job {job['id']} done, {n} detections", flush=True)
            except Exception:
                traceback.print_exc()
                # Try again later, but give up on a photo that keeps failing.
                status = "failed" if job["attempts"] >= MAX_ATTEMPTS else "queued"
                with pool.connection() as c:
                    c.execute("UPDATE jobs SET status = %s WHERE id = %s", (status, job["id"]))
                print(f"job {job['id']} {status} after attempt {job['attempts']}", flush=True)
                time.sleep(1)
    print("worker stopped", flush=True)


if __name__ == "__main__":
    main()
