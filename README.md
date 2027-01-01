# Hand pose estimation

This project uses YOLO26n-Pose to estimate 21 hand keypoints. The pretrained
COCO model predicts 17 body keypoints, including the wrist. The first recording
shows how this model handles a hand before fine-tuning.

## Record the pretrained baseline

From the project folder, run the following terminal commands with uv installed.

```bash
uv sync --locked
uv run python detect.py
```

The model weights download on first use. Show your hand in the webcam preview,
then press Space to record 8 seconds. Press Q to cancel. The video has no audio.
The script uses image size 640 and a confidence threshold of 0.25.

[View the 8-second pretrained baseline recording](runs/pose/predict/failed_attempt.mp4)
