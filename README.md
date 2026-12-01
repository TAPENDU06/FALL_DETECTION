
# Fall Detection System

A computer vision-based fall detection system using YOLO pose estimation and rule-based temporal analysis.

## Features

- Human pose estimation using YOLO.
- Extraction of body keypoints.
- Torso angle and hip movement analysis.
- Temporal fall detection.
- Real-time webcam detection.
- Video-based evaluation.
- Confusion matrix and performance metrics.

## Technologies Used

- Python
- OpenCV
- NumPy
- PyTorch
- Ultralytics YOLO
- Pandas
- Matplotlib
- Scikit-learn

## Project Structure

```text
FALL_DETECTION/
│
├── data/
│   ├── annotations/
│   └── splits/
│
├── scripts/
│   ├── auto_annotate.py
│   ├── adl_annotat.py
│   ├── check_video.py
│   └── check_rgb_crop.py
│
├── src/
│   ├── fall_detector.py
│   ├── features.py
│   ├── pose_estimation.py
│   ├── video_test.py
│   └── evaluate.py
│
├── results/
├── README.md
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

Download the required YOLO pose model and place it in the project root.

## Running the Project

For webcam pose estimation:

```bash
python src/pose_estimation.py
```

For fall detection on a video:

```bash
python src/video_test.py --source path/to/video.mp4
```

For dataset evaluation:

```bash
python src/evaluate.py
```

## Detection Method

The system uses body keypoints to calculate posture-related features.

These features are passed to a temporal rule-based detector that identifies possible falls and confirms them using time-based conditions.

## Disclaimer

This project is intended for educational and experimental purposes. It is not a certified medical or emergency monitoring system for now.
