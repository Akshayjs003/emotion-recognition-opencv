"""
Real-time facial emotion recognition from a webcam.

Detects faces with an OpenCV Haar cascade and classifies each face into
5 emotions (Angry, Happy, Neutral, Sad, Surprise) with a pre-trained Keras CNN.

Based on the "Emotion Detection Using AI" tutorial by PyPower Projects.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.models import load_model

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "emotion_detection.h5"
CASCADE_PATH = ROOT / "models" / "haarcascade_frontalface_default.xml"
CLASS_LABELS = ["Angry", "Happy", "Neutral", "Sad", "Surprise"]


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time facial emotion recognition")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    return parser.parse_args()


def main():
    args = parse_args()

    face_classifier = cv2.CascadeClassifier(str(CASCADE_PATH))
    if face_classifier.empty():
        raise FileNotFoundError(f"Could not load face cascade: {CASCADE_PATH}")
    classifier = load_model(str(MODEL_PATH))

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}")

    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("No frame received from camera, stopping.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_classifier.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            roi = cv2.resize(gray[y:y + h, x:x + w], (48, 48), interpolation=cv2.INTER_AREA)
            roi = roi.astype("float32") / 255.0
            roi = roi.reshape(1, 48, 48, 1)

            preds = classifier.predict(roi, verbose=0)[0]
            label = CLASS_LABELS[int(np.argmax(preds))]
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

        cv2.imshow("Emotion Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
