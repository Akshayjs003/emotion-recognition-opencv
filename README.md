# Facial emotion recognition with OpenCV and Keras

Detects faces in a live webcam feed and classifies each face into 5 emotions in real time.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?logo=tensorflow&logoColor=white)

<!-- Add a 5-10 second demo GIF here once recorded:
![Demo](docs/demo.gif)
-->

## Overview

- **Task:** recognise facial expressions from a camera in real time
- **Classes:** Angry, Happy, Neutral, Sad, Surprise
- **Approach:** OpenCV Haar cascade finds faces, each face is cropped to 48×48 grayscale and classified by a pre-trained convolutional neural network (CNN)

## Architecture

```mermaid
flowchart LR
    A[Webcam frame] --> B[Face detection<br/>Haar cascade]
    B --> C[Crop and resize<br/>48x48 grayscale]
    C --> D[CNN classifier<br/>5 emotions]
    D --> E[Label drawn<br/>on the video]
```

## Tech stack

| Part | Technology |
| --- | --- |
| Language | Python 3.10 |
| Computer vision | OpenCV (Haar cascade face detection, video capture) |
| Deep learning | TensorFlow / Keras (CNN inference) |
| Tested on | Windows 11 |

## Repository structure

```
emotion-recognition-opencv/
├── models/
│   ├── emotion_detection.h5                 # pre-trained Keras CNN
│   └── haarcascade_frontalface_default.xml  # OpenCV face detector
├── src/
│   └── detect_emotion.py                    # webcam demo
├── requirements.txt
└── README.md
```

## Installation

Requires Python 3.9, 3.10 or 3.11 (TensorFlow 2.15 does not support newer versions).

```bash
git clone https://github.com/Akshayjs003/emotion-recognition-opencv.git
cd emotion-recognition-opencv
py -3.10 -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python src/detect_emotion.py            # default camera
python src/detect_emotion.py --camera 1 # another camera
```

A window opens with a blue box around each face and the predicted emotion above it. Press `q` to quit.

## Limitations

- The Haar cascade works best on frontal faces in good light.
- The training code and dataset are not included in this repository, so the model's accuracy is not reported here.

## Future improvements

- [ ] Replace the Haar cascade with OpenCV's DNN face detector
- [ ] Train my own model and report its accuracy on a test set
- [ ] Wrap the detector as a ROS 2 node that publishes the detected emotion

## Credits

Based on the "Emotion Detection Using AI" tutorial by PyPower Projects. My changes: project structure, command-line camera option, error handling, dependency file and documentation.
