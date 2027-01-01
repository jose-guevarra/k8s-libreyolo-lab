"""Claims queued photos and video batches from Postgres, runs the model, stores the detections."""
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
FPS = 2   # must match FPS in split.py

CLAIM = """
UPDATE jobs SET status = 'running', locked_at = now(), attempts = attempts + 1
WHERE id = (
  SELECT id FROM jobs
  WHERE status = 'queued'
     OR (status = 'running' AND locked_at < now() - interval '5 minutes')
  ORDER BY id FOR UPDATE SKIP LOCKED LIMIT 1)
RETURNING id, image_id, video_id, first_frame, last_frame, attempts;
"""

running = True


def stop(*_):
    """Kubernetes sends SIGTERM: finish the current job, then exit."""
    global running
    running = False


def detect(model, path):
    """Run the model on one picture. Returns (label, confidence, x1, y1, x2, y2) rows."""
    r = model(Image.open(path).convert("RGB"), conf=CONF)
    return [(r.names[int(k)], float(s), *map(float, b))
            for b, s, k in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.cls)]


def process_photo(pool, model, job):
    image_id = job["image_id"]
    rows = [(image_id, *d, POD) for d in detect(model, IMAGE_DIR / f"{image_id}.jpg")]
    # Results and status are saved together, or not at all.
    with pool.connection() as c, c.cursor() as cur:
        cur.executemany(
            "INSERT INTO detections (image_id,label,confidence,x1,y1,x2,y2,pod)"
            " VALUES (%s,%s,%s,%s,%s,%s,%s,%s)", rows)
        cur.execute("UPDATE jobs SET status = 'done' WHERE id = %s", (job["id"],))
    return len(rows)


def process_batch(pool, model, job):
    video_id, first, last = job["video_id"], job["first_frame"], job["last_frame"]
    folder = IMAGE_DIR / "frames" / str(video_id)
    rows = []
    for frame in range(first, last + 1):             # + 1 so the last frame is included
        seconds = (frame - 1) / FPS                  # frame 1 is at 0 seconds
        for d in detect(model, folder / f"{frame:06d}.jpg"):
            rows.append((video_id, frame, seconds, *d, POD))
    # One transaction: clear leftovers from an earlier try, save, mark done.
    with pool.connection() as c, c.cursor() as cur:
        cur.execute("DELETE FROM detections WHERE video_id = %s AND frame BETWEEN %s AND %s",
                    (video_id, first, last))
        cur.executemany(
            "INSERT INTO detections"
            " (video_id,frame,video_seconds,label,confidence,x1,y1,x2,y2,pod)"
            " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)", rows)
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
                process = process_batch if job["video_id"] else process_photo
                n = process(pool, model, job)
                print(f"job {job['id']} done, {n} detections", flush=True)
            except Exception:
                traceback.print_exc()
                # Try again later, but give up on a job that keeps failing.
                status = "failed" if job["attempts"] >= MAX_ATTEMPTS else "queued"
                with pool.connection() as c:
                    c.execute("UPDATE jobs SET status = %s WHERE id = %s", (status, job["id"]))
                print(f"job {job['id']} {status} after attempt {job['attempts']}", flush=True)
                time.sleep(1)
    print("worker stopped", flush=True)


if __name__ == "__main__":
    main()