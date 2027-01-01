"""Splits one video into frames, then queues one job per 20 frames."""
import os, subprocess, sys
from pathlib import Path

import psycopg

IMAGE_DIR = Path(os.environ.get("IMAGE_DIR", "/data/images"))
FPS = 2     # Frames to keep per second of video
BATCH = 20  # frames per job

video_id = sys.argv[1]
video = IMAGE_DIR / f"{video_id}.mp4"
frames = IMAGE_DIR / "frames" / video_id
frames.mkdir(parents=True, exist_ok=True)


# Step 1: video -> 000001.jpg, 000002.jpg, ...
# -y  overwrite frames left by an earlier attempt; check=True
# stops here if ffmpeg fails.
subprocess.run(
    ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-threads", "1",
     "-i", str(video), "-vf", f"fps={FPS},scale=-2:720", "-q:v", "3",
     str(frames / "%06d.jpg")],
    check=True
)

total = len(list(frames.glob("*.jpg")))
if total == 0:
    sys.exit("ffmpeg produced no frames")

# Step 2: job records, frames -> batches: 
# (video_id, first frame, last frame) -> 
# (video_id, 1, 20), (video_id, 21, 40), (video_id, 41, 60), ...
batches = [(video_id, first, min(first + BATCH - 1, total))
           for first in range(1, total + 1, BATCH)]

# Step 3: queue every batch in one transation
# libpq reads PGHOST, PGUSER, PGPASSWORD and PGDATABASE from the environment.
with psycopg.connection("") as c, c.cursor() as cur:
    cur.executemany(
        "INSERT INTO jobs (video_id, first_frame, last_frame) VALUES (%s, %s, %s)"
        " ON CONFLICT (video_id, first_frame) DO NOTHING", batches)
    cur.execute("UPDATE videos SET status = 'split' WHERE id = %s", (video_id,))

print(f"{total} frames, {len(batches)} jobs")
