import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --- 1. CONFIGURATION ---
MODEL_PATH = "eye_model.h5"
IMG_SIZE = (96, 96)

def main():
    # Load the trained model
    print(f"--- Loading Model: {MODEL_PATH} ---")
    if not os.path.exists(MODEL_PATH):
        print(f"Error: {MODEL_PATH} not found! Please run Stage 2 first.")
        return
        
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully.")

    # Initialize Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("\n--- Starting Sanity Test ---")
    print("1. Position your eye close to the camera (so it fills most of the frame).")
    print("2. Blink or close your eye to see the label change.")
    print("3. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # --- PREPROCESSING ---
        # 1. Convert BGR (OpenCV) to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 2. Resize to 96x96
        resized_frame = cv2.resize(rgb_frame, IMG_SIZE)
        
        # 3. Model Preprocessing
        # preprocess_input expects a float array in [0, 255]
        input_data = np.expand_dims(resized_frame, axis=0).astype(np.float32)
        input_data = preprocess_input(input_data)

        # --- PREDICTION ---
        prediction = model.predict(input_data, verbose=0)[0][0]
        
        # Threshold logic
        label = "Open" if prediction > 0.5 else "Closed"
        color = (0, 255, 0) if label == "Open" else (0, 0, 255) # Green vs Red
        confidence = prediction if label == "Open" else 1.0 - prediction

        # --- DISPLAY ---
        # Draw Label and Score
        cv2.putText(frame, f"State: {label}", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, f"Conf: {confidence:.2f}", (20, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, f"Raw: {prediction:.4f}", (20, 130), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # Show a small preview of what the model sees (resized input)
        # Convert resized RGB back to BGR for display
        preview = cv2.cvtColor(resized_frame, cv2.COLOR_RGB2BGR)
        frame[0:96, frame.shape[1]-96:frame.shape[1]] = preview
        cv2.rectangle(frame, (frame.shape[1]-96, 0), (frame.shape[1], 96), (255, 255, 255), 1)

        cv2.imshow("Eye State Sanity Test", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Test finished.")

if __name__ == "__main__":
    import os
    main()
