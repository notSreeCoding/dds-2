import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from collections import deque
import os

# --- CONFIG ---
MODEL_PATH = "eye_model.h5"
TASK_FILE = "face_landmarker.task"
IMG_SIZE = (96, 96)

# LEFT + RIGHT eye landmark indices
LEFT_EYE_INDICES  = [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398]
RIGHT_EYE_INDICES = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246]

# Temporal smoothing buffer
pred_buffer = deque(maxlen=5)

# --------- Eye Crop Function ----------
def get_eye_crop(frame, landmarks, eye_indices, padding=0.2):
    h, w, _ = frame.shape
    coords = []

    for idx in eye_indices:
        lm = landmarks[idx]
        coords.append((int(lm.x * w), int(lm.y * h)))

    coords = np.array(coords)
    min_x, min_y = np.min(coords, axis=0)
    max_x, max_y = np.max(coords, axis=0)

    ew = max_x - min_x
    eh = max_y - min_y

    min_x = max(0, int(min_x - padding * ew))
    min_y = max(0, int(min_y - padding * eh))
    max_x = min(w, int(max_x + padding * ew))
    max_y = min(h, int(max_y + padding * eh))

    crop = frame[min_y:max_y, min_x:max_x]
    return crop, (min_x, min_y, max_x, max_y)


# --------- Normalize Crop ----------
def normalize_eye_crop(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    resized = cv2.resize(rgb, IMG_SIZE)
    input_data = np.expand_dims(resized, axis=0).astype(np.float32)
    input_data = preprocess_input(input_data)
    return input_data


def main():
    # Load CNN model
    if not os.path.exists(MODEL_PATH):
        print("Model not found!")
        return
    model = tf.keras.models.load_model(MODEL_PATH)

    # Mediapipe Face Landmarker
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=TASK_FILE),
        running_mode=VisionRunningMode.VIDEO,
        num_faces=1
    )
    landmarker = FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam error")
        return

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )
        timestamp_ms = int(frame_count * 33)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.face_landmarks:
            landmarks = result.face_landmarks[0]

            left_crop, (lx1, ly1, lx2, ly2) = get_eye_crop(frame, landmarks, LEFT_EYE_INDICES)
            right_crop, (rx1, ry1, rx2, ry2) = get_eye_crop(frame, landmarks, RIGHT_EYE_INDICES)

            if left_crop.size > 0 and right_crop.size > 0:
                left_input  = normalize_eye_crop(left_crop)
                right_input = normalize_eye_crop(right_crop)

                pred_left  = model.predict(left_input, verbose=0)[0][0]
                pred_right = model.predict(right_input, verbose=0)[0][0]

                final_pred = (pred_left + pred_right) / 2.0

                pred_buffer.append(final_pred)
                smooth_pred = sum(pred_buffer) / len(pred_buffer)

                # -------- Threshold adjusted --------
                label = "Open" if smooth_pred > 0.35 else "Closed"
                confidence = smooth_pred if label == "Open" else 1.0 - smooth_pred
                color = (0,255,0) if label == "Open" else (0,0,255)

                # Draw boxes
                cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), color, 2)
                cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), color, 2)

                cv2.putText(frame, f"{label} ({confidence:.2f})", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

                # -------- RAW value display --------
                cv2.putText(frame, f"Raw: {smooth_pred:.3f}", (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

                # -------- Move previews to TOP RIGHT --------
                left_preview = cv2.resize(left_crop, (80, 80))
                frame[0:80, frame.shape[1]-170:frame.shape[1]-90] = left_preview
                cv2.putText(frame, "L", (frame.shape[1]-165, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

                right_preview = cv2.resize(right_crop, (80, 80))
                frame[0:80, frame.shape[1]-80:frame.shape[1]] = right_preview
                cv2.putText(frame, "R", (frame.shape[1]-75, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        else:
            cv2.putText(frame, "No Face", (20,40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

        cv2.imshow("Eye Detection (Stable)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()
