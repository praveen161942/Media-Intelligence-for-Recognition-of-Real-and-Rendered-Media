import numpy as np
import cv2
import mss
import tensorflow as tf
import time
import os
import tkinter as tk
from plyer import notification
from ultralytics import YOLO

# ----------------------------
# Create folders
# ----------------------------
os.makedirs("dataset/ai", exist_ok=True)
os.makedirs("dataset/real", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# ----------------------------
# Load YOLO
# ----------------------------
print("Loading YOLO...")
yolo_model = YOLO("yolov8n.pt")

# ----------------------------
# Load AI model
# ----------------------------
print("Loading AI model...")
interpreter = tf.lite.Interpreter(model_path="ai_detector.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_h = input_details[0]['shape'][1]
input_w = input_details[0]['shape'][2]

print("Models ready")

# ----------------------------
# Screen capture
# ----------------------------
sct = mss.mss()
monitor = sct.monitors[1]

last_roi = None

# ----------------------------
# Capture screen
# ----------------------------
def capture_screen():

    screenshot = sct.grab(monitor)
    frame = np.array(screenshot)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    return frame

# ----------------------------
# Detect media region using YOLO
# ----------------------------
def detect_media_region(frame):

    results = yolo_model(frame)
    boxes = results[0].boxes.xyxy

    if len(boxes) == 0:
        return frame

    largest_area = 0
    roi = frame

    for box in boxes:

        x1, y1, x2, y2 = map(int, box)

        area = (x2 - x1) * (y2 - y1)

        if area > largest_area:
            largest_area = area
            roi = frame[y1:y2, x1:x2]

    return roi

# ----------------------------
# Frequency artifact detection
# ----------------------------
def frequency_score(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)

    magnitude = 20 * np.log(np.abs(fshift) + 1)

    return np.mean(magnitude)

# ----------------------------
# AI model prediction
# ----------------------------
def detect_ai(image):

    resized = cv2.resize(image, (input_w, input_h))

    input_data = np.expand_dims(resized, axis=0)
    input_data = input_data.astype(np.float32) / 255.0

    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]['index'])

    score = float(np.max(output))

    return score

# ----------------------------
# Popup notification
# ----------------------------
def show_result(result, confidence):

    notification.notify(
        title="Media Intelligence Detector",
        message=f"{result}\nConfidence: {confidence}%",
        timeout=3
    )

# ----------------------------
# Save AI screenshot
# ----------------------------
def save_ai_screenshot(image):

    filename = f"logs/ai_detected_{int(time.time())}.png"

    cv2.imwrite(filename, image)

# ----------------------------
# Prediction function
# ----------------------------
def predict():

    global last_roi

    scores = []

    frames_to_check = 15

    for i in range(frames_to_check):

        frame = capture_screen()

        roi = detect_media_region(frame)

        last_roi = roi

        ai_score = detect_ai(roi)

        freq = frequency_score(roi)

        final_score = (ai_score + (freq / 200)) / 2

        scores.append(final_score)

        time.sleep(0.2)

    avg_score = np.median(scores)

    confidence = int(avg_score * 100)

    # ----------------------------
    # NEW DECISION RULE
    # If REAL confidence < 50 → AI
    # ----------------------------
    if confidence < 50:

        result = "AI GENERATED"

        save_ai_screenshot(last_roi)

    else:

        result = "REAL CONTENT"

    print(result, confidence, "%")

    show_result(result, confidence)

# ----------------------------
# Feedback buttons
# ----------------------------
def mark_ai():

    if last_roi is None:
        return

    filename = f"dataset/ai/ai_{int(time.time())}.png"

    cv2.imwrite(filename, last_roi)

    print("Saved AI feedback")

def mark_real():

    if last_roi is None:
        return

    filename = f"dataset/real/real_{int(time.time())}.png"

    cv2.imwrite(filename, last_roi)

    print("Saved REAL feedback")

# ----------------------------
# GUI
# ----------------------------
root = tk.Tk()

root.title("Media Intelligence")

screen_width = root.winfo_screenwidth()

root.geometry(f"220x150+{screen_width-240}+50")

predict_btn = tk.Button(root, text="Predict", command=predict)
predict_btn.pack(fill="both", expand=True)

ai_btn = tk.Button(root, text="Mark as AI", command=mark_ai)
ai_btn.pack(fill="both", expand=True)

real_btn = tk.Button(root, text="Mark as Real", command=mark_real)
real_btn.pack(fill="both", expand=True)

root.mainloop()