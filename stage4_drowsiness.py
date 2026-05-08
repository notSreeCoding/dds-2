import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from collections import deque
import os
import time
import winsound
import threading

# ============================================================
# STAGE 4 — Hybrid Drowsiness Detection (EAR + CNN + Alert)
# Builds on Stage 3b pipeline (Face → Eye → CNN)
# ============================================================

# --- CONFIG ---
MODEL_PATH = "eye_model.h5"
TASK_FILE  = "face_landmarker.task"
IMG_SIZE   = (96, 96)

CALIBRATION_DURATION = 3.0   # seconds
BLINK_MIN            = 0.08  # seconds — ignore closures shorter than this (noise)
BLINK_MAX            = 0.40  # seconds — closures < this counted as blink, no alert
DROWSY_THRESHOLD     = 2.5   # seconds — alert after this duration
BEEP_INTERVAL        = 0.35  # seconds — minimum gap between beeps
CNN_CLOSED_THRESHOLD = 0.45  # smooth_pred < this → CNN says "Closed"
CALIB_MIN_EAR        = 0.15  # ignore EAR samples below this during calibration

# --- EYE LANDMARK INDICES (for crop) ---
LEFT_EYE_INDICES  = [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398]
RIGHT_EYE_INDICES = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246]

# --- EAR SPECIFIC INDICES (P1–P6 per eye) ---
# Left eye  : P1=362, P2=385, P3=387, P4=263, P5=373, P6=380
# Right eye : P1=33,  P2=160, P3=158, P4=133, P5=153, P6=144
LEFT_EAR_INDICES  = [362, 385, 387, 263, 373, 380]
RIGHT_EAR_INDICES = [33,  160, 158, 133, 153, 144]

# --- Smoothing Buffers ---
pred_buffer = deque(maxlen=5)   # CNN predictions
ear_buffer  = deque(maxlen=3)   # EAR values


# ============================================================
#  EAR Computation
#  Formula: EAR = (|P2-P6| + |P3-P5|) / (2 * |P1-P4|)
# ============================================================
def calculate_ear(landmarks, indices):
    p = [np.array([landmarks[i].x, landmarks[i].y]) for i in indices]
    v1  = np.linalg.norm(p[1] - p[5])
    v2  = np.linalg.norm(p[2] - p[4])
    h   = np.linalg.norm(p[0] - p[3])
    if h < 1e-6:
        return 0.0
    ear = (v1 + v2) / (2.0 * h)
    return max(ear, 0.05)   # clamp — prevents EAR going to 0 from noise


# ============================================================
#  Eye Crop from Frame
# ============================================================
def get_eye_crop(frame, landmarks, eye_indices, padding=0.2):
    h, w, _ = frame.shape
    coords = [(int(landmarks[i].x * w), int(landmarks[i].y * h))
              for i in eye_indices]
    coords  = np.array(coords)
    min_x, min_y = np.min(coords, axis=0)
    max_x, max_y = np.max(coords, axis=0)
    ew, eh = max_x - min_x, max_y - min_y
    min_x = max(0, int(min_x - padding * ew))
    min_y = max(0, int(min_y - padding * eh))
    max_x = min(w, int(max_x + padding * ew))
    max_y = min(h, int(max_y + padding * eh))
    crop  = frame[min_y:max_y, min_x:max_x]
    return crop, (min_x, min_y, max_x, max_y)


# ============================================================
#  Normalize Eye Crop for CNN
# ============================================================
def normalize_eye_crop(crop):
    gray  = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray  = cv2.equalizeHist(gray)
    gray  = cv2.GaussianBlur(gray, (3, 3), 0)
    rgb   = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    resized = cv2.resize(rgb, IMG_SIZE)
    data  = np.expand_dims(resized, axis=0).astype(np.float32)
    data  = preprocess_input(data)
    return data


# ============================================================
#  Non-blocking Beep (runs in background thread)
# ============================================================
def beep_async(freq=1000, duration_ms=200):
    t = threading.Thread(target=winsound.Beep, args=(freq, duration_ms), daemon=True)
    t.start()


# ============================================================
#  Main Loop
# ============================================================
def main():
    # --- Load CNN Model ---
    cnn_available = os.path.exists(MODEL_PATH)
    model = None
    if cnn_available:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("CNN model loaded.")
    else:
        print("WARNING: eye_model.h5 not found. Running in EAR-only mode.")

    # --- MediaPipe Face Landmarker ---
    BaseOptions         = mp.tasks.BaseOptions
    FaceLandmarker      = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode   = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=TASK_FILE),
        running_mode=VisionRunningMode.VIDEO,
        num_faces=1
    )
    landmarker = FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam error — cannot open camera.")
        return

    # --- State Variables ---
    calibration_start = time.time()
    calibration_samples: list = []
    ear_threshold  = 0.20        # updated after calibration
    is_calibrated  = False

    blink_count        = 0
    closure_start_time = None    # when did current closure start?
    is_drowsy          = False
    last_beep_time     = 0.0

    frame_count = 0
    print("Starting Stage 4 — Drowsiness Detection. Keep eyes OPEN for first 3 seconds to calibrate.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        curr_time    = time.time()

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )
        timestamp_ms = int(frame_count * 33)

        try:
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
        except Exception:
            result = None

        # ---- Default overlay values ----
        smooth_ear     = 0.0
        smooth_pred    = 1.0   # assume open if no CNN
        closure_duration = 0.0

        if result and result.face_landmarks:
            landmarks = result.face_landmarks[0]

            # ---- EAR Computation (Primary Signal) ----
            try:
                ear_l = calculate_ear(landmarks, LEFT_EAR_INDICES)
                ear_r = calculate_ear(landmarks, RIGHT_EAR_INDICES)
                avg_ear = (ear_l + ear_r) / 2.0
                ear_buffer.append(avg_ear)
                smooth_ear = sum(ear_buffer) / len(ear_buffer)
            except (IndexError, ZeroDivisionError):
                smooth_ear = 0.20   # safe fallback

            # ---- CNN Prediction (Secondary Signal) ----
            eye_state_cnn = "Open"   # default if CNN unavailable
            if cnn_available and model is not None:
                try:
                    l_crop, (lx1, ly1, lx2, ly2) = get_eye_crop(frame, landmarks, LEFT_EYE_INDICES)
                    r_crop, (rx1, ry1, rx2, ry2)  = get_eye_crop(frame, landmarks, RIGHT_EYE_INDICES)
                    if l_crop.size > 0 and r_crop.size > 0:
                        l_input = normalize_eye_crop(l_crop)
                        r_input = normalize_eye_crop(r_crop)
                        pred_l  = model.predict(l_input, verbose=0)[0][0]
                        pred_r  = model.predict(r_input, verbose=0)[0][0]
                        final_pred = (pred_l + pred_r) / 2.0
                        pred_buffer.append(final_pred)
                        smooth_pred = sum(pred_buffer) / len(pred_buffer)
                        # CNN tolerance: closed if smooth_pred < 0.45
                        eye_state_cnn = "Open" if smooth_pred >= CNN_CLOSED_THRESHOLD else "Closed"

                        # Draw eye crop previews (top-right)
                        lp = cv2.resize(l_crop, (80, 80))
                        rp = cv2.resize(r_crop, (80, 80))
                        frame[0:80, frame.shape[1]-170:frame.shape[1]-90] = lp
                        frame[0:80, frame.shape[1]-80:frame.shape[1]]     = rp
                        cv2.putText(frame, "L", (frame.shape[1]-165, 75),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                        cv2.putText(frame, "R", (frame.shape[1]-75, 75),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

                        # Draw eye bounding boxes
                        color_box = (0,255,0) if eye_state_cnn == "Open" else (0,0,255)
                        cv2.rectangle(frame, (lx1,ly1), (lx2,ly2), color_box, 2)
                        cv2.rectangle(frame, (rx1,ry1), (rx2,ry2), color_box, 2)
                except Exception:
                    pass

            # ---- CALIBRATION PHASE ----
            if not is_calibrated:
                elapsed = curr_time - calibration_start
                if elapsed < CALIBRATION_DURATION:
                    calibration_samples.append(smooth_ear)
                    cv2.putText(frame, "Calibrating...", (int(frame.shape[1]/2) - 150, int(frame.shape[0]/2)),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
                    remaining = int(CALIBRATION_DURATION - elapsed) + 1
                    cv2.putText(frame, f"Keep eyes OPEN  ({remaining}s)", (int(frame.shape[1]/2) - 170, int(frame.shape[0]/2) + 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                else:
                    # Filter out closed-eye samples (EAR < CALIB_MIN_EAR)
                    valid = [s for s in calibration_samples if s >= CALIB_MIN_EAR]
                    if len(valid) > 0:
                        ear_open_avg  = sum(valid) / len(valid)
                        ear_threshold = ear_open_avg * 0.75
                        print(f"Calibration complete → EAR_open_avg={ear_open_avg:.3f}  EAR_THRESHOLD={ear_threshold:.3f}")
                    else:
                        print("Calibration warning: no valid samples collected. Using default threshold 0.20.")
                    is_calibrated = True

            # ---- DROWSINESS / BLINK STATE MACHINE ----
            # BLINK:  EAR-only  — closure_start_time set/cleared purely by EAR vs threshold
            # DROWSY: EAR gates the timer; CNN used ONLY to confirm long-closure alert
            if is_calibrated:
                ear_is_low = smooth_ear < ear_threshold   # PRIMARY signal

                if ear_is_low:
                    # Start closure timer on first low-EAR frame
                    if closure_start_time is None:
                        closure_start_time = curr_time
                    closure_duration = curr_time - closure_start_time

                    # --- Long closure: CNN secondary confirmation for drowsy alert ---
                    if closure_duration >= DROWSY_THRESHOLD:
                        if eye_state_cnn == "Closed":   # CNN confirms
                            is_drowsy = True
                            if curr_time - last_beep_time >= BEEP_INTERVAL:
                                beep_async(1000, 200)
                                last_beep_time = curr_time
                        else:
                            # EAR says closed, CNN disagrees — stay non-drowsy
                            is_drowsy = False
                    # else: still accumulating, do nothing

                else:
                    # EAR back above threshold — eyes reopened
                    if closure_start_time is not None:
                        closed_for = curr_time - closure_start_time
                        # BLINK counted purely on EAR duration — no CNN involved
                        if BLINK_MIN < closed_for < BLINK_MAX:
                            blink_count += 1
                            print(f"Blink #{blink_count}  (EAR duration: {closed_for:.3f}s)")
                    closure_start_time = None
                    is_drowsy          = False
                    closure_duration   = 0.0

        else:
            # Face lost — reset timer for safety
            closure_start_time = None
            is_drowsy = False
            closure_duration = 0.0
            cv2.putText(frame, "No Face Detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        # ============================================================
        #  ON-SCREEN DISPLAY
        # ============================================================
        # Status banner
        if not is_calibrated:
            status_text  = "CALIBRATING"
            status_color = (0, 255, 255)
        elif is_drowsy:
            status_text  = "DROWSY!"
            status_color = (0, 0, 255)
        else:
            status_text  = "AWAKE"
            status_color = (0, 255, 0)

        # Drowsy alert overlay
        if is_drowsy:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 120), -1)
            frame = cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)
            cv2.putText(frame, "DROWSINESS ALERT!", (int(frame.shape[1]/2) - 180, int(frame.shape[0]/2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        # Info panel (top-left)
        eye_label = "Open" if smooth_ear >= ear_threshold else "Closed"
        lines = [
            (f"State : {eye_label}",                             (20, 40),  status_color if is_drowsy else (0,255,0) if eye_label=="Open" else (0,0,255)),
            (f"EAR   : {smooth_ear:.3f}  Thresh: {ear_threshold:.3f}", (20, 80),  (255,255,255)),
            (f"Timer : {closure_duration:.1f}s",                 (20, 120), (0,140,255) if closure_duration > 1.0 else (255,255,255)),
            (f"Blinks: {blink_count}",                           (20, 160), (255,255,255)),
            (f"CNN   : {smooth_pred:.3f}",                       (20, 200), (200,200,200)),
        ]
        for text, pos, col in lines:
            cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2)

        # Status badge (top-right)
        cv2.putText(frame, status_text, (frame.shape[1] - 220, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 3)

        cv2.imshow("Stage 4 — Drowsiness Detection (EAR + CNN)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    print("Stage 4 closed.")


if __name__ == "__main__":
    main()
