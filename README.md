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

### Why the baseline failed

The goal was to detect 21 hand keypoints. At 0:04 in `failed_attempt.mp4`, the model marked the wrist but missed the finger joints and fingertips, even though all five fingers were visible. The pretrained model predicts 17 body keypoints, which include the wrists but no finger landmarks.

## Baseline data

The 50-epoch baseline uses the original `hand-keypoints.yaml` split, image
size 640 and batch size 16. Each image has one hand with 21 landmarks.
Ultralytics 8.4.78 coordinate checks exclude 384 of 18776 training labels
and 145 of 7992 validation labels.

Among the remaining images, 38 validation examples match 27 distinct training
images byte for byte. This overlap may inflate validation scores. We kept
the course split for comparison and made no manual exclusions.
