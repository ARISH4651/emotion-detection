import cv2
import numpy as np
import tensorflow as tf
import tkinter as tk
from tkinter import Label
from PIL import Image, ImageTk

# ---------------- Load Trained Model ----------------
model = tf.keras.models.load_model("final_model.h5")  # Your trained DL model

# Emotion classes (update if different in your model)
emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

# ---------------- Setup Face Detector ----------------
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ---------------- Tkinter UI ----------------
window = tk.Tk()
window.title("Emotion Recognition")
window.geometry("900x600")

# Video frame
video_label = Label(window)
video_label.pack()

# Emotion label
emotion_label = Label(window, text="", font=("Arial", 24), bg="black", fg="white")
emotion_label.pack(pady=20)

# ---------------- Function to Detect Emotions ----------------
cap = cv2.VideoCapture(0)

def detect_emotion():
    ret, frame = cap.read()
    if not ret:
        return
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))  # Resize for model

        # Convert grayscale ROI to RGB to match model input shape (48, 48, 3)
        roi_rgb = cv2.cvtColor(roi_gray, cv2.COLOR_GRAY2RGB)
        roi_rgb = roi_rgb.astype("float") / 255.0  # Normalize
        roi_rgb = np.expand_dims(roi_rgb, axis=0)  # Batch dim

        # Prediction
        preds = model.predict(roi_rgb)[0]
        emotion_idx = np.argmax(preds)
        emotion = emotion_labels[emotion_idx]
        confidence = int(preds[emotion_idx] * 100)

        # Draw rectangle + text
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"{emotion} ({confidence}%)", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

        # Update UI label
        emotion_label.config(text=f"Emotion: {emotion} ({confidence}%)")

    # Convert frame to display in Tkinter
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame)
    imgtk = ImageTk.PhotoImage(image=img)
    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)

    window.after(10, detect_emotion)

# ---------------- Run Loop ----------------
detect_emotion()
window.mainloop()

# Release webcam when window closed
cap.release()
cv2.destroyAllWindows()
