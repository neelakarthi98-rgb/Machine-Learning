import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np
import time
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("mask_detector.keras")

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Auto close timer
start_time = time.time()
duration = 10   # seconds

# Start webcam
cap = cv2.VideoCapture(0)

previous_label = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:

        # Extract face
        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, (100, 100))   # Must match training size
        face = face / 255.0
        face = np.reshape(face, (1, 100, 100, 3))

        # Predict
        prediction = model.predict(face, verbose=0)
        mask, no_mask = prediction[0]

        # Decide label + color
        if mask > no_mask:
            text = f"Mask: {mask*100:.2f}%"
            color = (0, 255, 0)   # Green
        else:
            text = f"No Mask: {no_mask*100:.2f}%"
            color = (0, 0, 255)   # Red

        # Print only when changed (clean terminal)
        if text != previous_label:
            print(text)
            previous_label = text

        # Draw rectangle & text
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    color, 2)

    cv2.imshow("Face Mask Detection", frame)

    # Auto close after duration
    if time.time() - start_time > duration:
        print("Auto closing...")
        break

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()