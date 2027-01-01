"""Record the eight-second pretrained YOLO26 pose baseline."""

import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "runs/pose/predict/failed_attempt.mp4"
WINDOW = "Hand pose baseline"
SECONDS = 8
FPS = 30


def annotate(camera, model, device):
    ok, frame = camera.read()
    if not ok:
        raise RuntimeError("Could not read a webcam frame.")

    # Ultralytics accepts OpenCV frames in BGR order.
    results = model.predict(frame, imgsz=640, conf=0.25, device=device, verbose=False)

    return results[0].plot()


def preview(frame, message):
    display = cv2.resize(frame, (800, round(800 * frame.shape[0] / frame.shape[1])))
    cv2.rectangle(display, (0, 0), (800, 42), (0, 0, 0), -1)
    cv2.putText(display, message, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow(WINDOW, display)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
        raise SystemExit("Cancelled. No recording saved.")

    return key


def record(camera, model, device, path):
    while True:
        frame = annotate(camera, model, device)
        if preview(frame, "Show your hand. SPACE to record  |  Q to cancel") == 32:
            break

    height, width = frame.shape[:2]
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), codec, FPS, (width, height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not open the MP4 writer.")

    try:
        start = time.monotonic()
        written = 0
        while written < SECONDS * FPS:
            current = annotate(camera, model, device)
            elapsed = time.monotonic() - start

            # Hold the previous frame until the next prediction is available.
            due = min(SECONDS * FPS, round(elapsed * FPS))
            while written < due:
                writer.write(frame)
                written += 1

            frame = current
            remaining = max(0, SECONDS - elapsed)
            preview(frame, f"Recording   {remaining:.1f} s remaining  |  Q to cancel")
    finally:
        writer.release()


def verify_video(path):
    video = cv2.VideoCapture(str(path))
    try:
        rate = video.get(cv2.CAP_PROP_FPS)
        count = 0
        while video.grab():
            count += 1
        if count != SECONDS * FPS or abs(rate - FPS) > 0.01:
            raise RuntimeError(f"Expected {SECONDS * FPS} frames at {FPS} fps, got {count} at {rate}.")
    finally:
        video.release()


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Move the previous recording before retrying: {OUTPUT}")

    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"

    model = YOLO(str(ROOT / "yolo26n-pose.pt"))
    print(f"Pretrained model loaded on {device}. Focus the preview and press Space.", flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as folder:
        temporary = Path(folder) / "recording.mp4"
        camera = cv2.VideoCapture(0)
        try:
            if not camera.isOpened():
                raise RuntimeError("Check camera access for the application running Python.")
            record(camera, model, device, temporary)
        finally:
            camera.release()
            cv2.destroyAllWindows()

        verify_video(temporary)
        temporary.rename(OUTPUT)
    print(f"Verified {SECONDS} seconds of video at {OUTPUT}")


if __name__ == "__main__":
    main()
