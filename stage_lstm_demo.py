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
import requests

BACKEND_URL = "http://localhost:5000/api/detection/mock-update"

BACKEND_ROOT = "http://localhost:5000"
SNAPSHOT_DIR = os.path.join("DDDS1", "backend", "static")
SNAPSHOT_NAME = "drowsy_latest.jpg"
SNAPSHOT_PATH = os.path.join(SNAPSHOT_DIR, SNAPSHOT_NAME)

# ============================================================
# STAGE 5 — Hybrid Drowsiness + Yawn Detection + LSTM
# Extends Stage 4 (EAR + CNN) with MAR-based yawning
# Adds LSTM temporal fatigue analysis as a third signal
# ============================================================

# ---- Stage 4 CONFIG (unchanged) ----
MODEL_PATH           = "eye_model_finetuned.h5"
LSTM_MODEL_PATH      = "lstm_drowsiness_model.h5"
SEQUENCE_LENGTH      = 30
LSTM_THRESHOLD       = 0.78
TASK_FILE            = "face_landmarker.task"
IMG_SIZE             = (96, 96)

CALIBRATION_DURATION = 3.0    # seconds — EAR calibration
BLINK_MIN            = 0.08   # seconds — noise floor
BLINK_MAX            = 0.40   # seconds — blink window
DROWSY_THRESHOLD     = 2.5    # seconds — eye closure alert
BEEP_INTERVAL        = 0.35   # seconds — min gap between eye-alert beeps
CNN_CLOSED_THRESHOLD = 0.45   # smooth_pred < this → CNN says "Closed"
CALIB_MIN_EAR        = 0.15   # ignore EAR samples below this during calibration

# ---- Stage 5 CONFIG (MAR additions) ----
MAR_CALIB_DURATION   = 2.0    # seconds — MAR calibration after EAR calib finishes
MAR_CALIB_MAX        = 0.65   # ignore MAR samples above this during calibration (extreme open)
MAR_CALIB_MIN        = 0.01    # ignore near-zero samples (face not ready)
YAWN_MIN_DURATION    = 2.2     # seconds of MAR > threshold = confirmed yawn
YAWN_COOLDOWN        = 2.0     # seconds — min gap between yawn counts
YAWN_DROWSY_COUNT    = 3      # yawns within window triggers drowsy
YAWN_DROWSY_WINDOW   = 10.0    # seconds — rolling window for yawn-based drowsy
YAWN_BEEP_FREQ       = 600    # Hz — distinct from eye alert (1000 Hz)
MAR_MIN_H_DIST       = 0.02   # min normalised horizontal mouth width; skip frame if smaller

# ---- Eye Landmark Indices (unchanged from Stage 4) ----
LEFT_EYE_INDICES  = [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398]
RIGHT_EYE_INDICES = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246]

LEFT_EAR_INDICES  = [362, 385, 387, 263, 373, 380]
RIGHT_EAR_INDICES = [33,  160, 158, 133, 153, 144]

# ---- Mouth Landmark Indices (Stage 5 additions) ----
MOUTH_TOP1    = 13
MOUTH_BOT1    = 14
MOUTH_TOP2    = 312
MOUTH_BOT2    = 317
MOUTH_LEFT    = 61
MOUTH_RIGHT   = 291

MOUTH_OUTLINE = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
                 375, 321, 405, 314, 17, 84, 181, 91, 146]

# ---- Smoothing Buffers ----
pred_buffer = deque(maxlen=5)   # CNN predictions
ear_buffer  = deque(maxlen=3)   # EAR values
mar_buffer  = deque(maxlen=3)   # MAR values
ear_sequence = deque(maxlen=SEQUENCE_LENGTH)  # LSTM input sequence


# ============================================================
#  EAR Computation
# ============================================================
def calculate_ear(landmarks, indices):
    p = [np.array([landmarks[i].x, landmarks[i].y]) for i in indices]
    v1 = np.linalg.norm(p[1] - p[5])
    v2 = np.linalg.norm(p[2] - p[4])
    h  = np.linalg.norm(p[0] - p[3])
    if h < 1e-6:
        return 0.0
    return max((v1 + v2) / (2.0 * h), 0.05)


# ============================================================
#  MAR Computation
# ============================================================
def calculate_mar(landmarks):
    top1  = np.array([landmarks[MOUTH_TOP1].x,  landmarks[MOUTH_TOP1].y])
    bot1  = np.array([landmarks[MOUTH_BOT1].x,  landmarks[MOUTH_BOT1].y])
    top2  = np.array([landmarks[MOUTH_TOP2].x,  landmarks[MOUTH_TOP2].y])
    bot2  = np.array([landmarks[MOUTH_BOT2].x,  landmarks[MOUTH_BOT2].y])
    left  = np.array([landmarks[MOUTH_LEFT].x,  landmarks[MOUTH_LEFT].y])
    right = np.array([landmarks[MOUTH_RIGHT].x, landmarks[MOUTH_RIGHT].y])

    h_dist = np.linalg.norm(left - right)

    if h_dist < MAR_MIN_H_DIST:
        return 0.0, False

    v1  = np.linalg.norm(top1 - bot1)
    v2  = np.linalg.norm(top2 - bot2)
    mar = (v1 + v2) / (2.0 * h_dist)
    mar = max(mar, 0.02)
    return mar, True


# ============================================================
#  Eye Crop from Frame
# ============================================================
def get_eye_crop(frame, landmarks, eye_indices, padding=0.2):
    fh, fw, _ = frame.shape
    coords = [(int(landmarks[i].x * fw), int(landmarks[i].y * fh))
              for i in eye_indices]
    coords = np.array(coords)
    min_x, min_y = np.min(coords, axis=0)
    max_x, max_y = np.max(coords, axis=0)
    ew, eh = max_x - min_x, max_y - min_y
    min_x = max(0, int(min_x - padding * ew))
    min_y = max(0, int(min_y - padding * eh))
    max_x = min(fw, int(max_x + padding * ew))
    max_y = min(fh, int(max_y + padding * eh))
    return frame[min_y:max_y, min_x:max_x], (min_x, min_y, max_x, max_y)


# ============================================================
#  Normalize Eye Crop for CNN
# ============================================================
def normalize_eye_crop(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    rgb  = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    data = np.expand_dims(cv2.resize(rgb, IMG_SIZE), axis=0).astype(np.float32)
    return preprocess_input(data)


# ============================================================
#  Non-blocking Beep
# ============================================================
def beep_async(freq=1000, duration_ms=200):
    threading.Thread(target=winsound.Beep, args=(freq, duration_ms), daemon=True).start()


# ============================================================
#  Mouth Bounding Box Draw
# ============================================================
def draw_mouth_box(frame, landmarks, color=(255, 165, 0)):
    fh, fw, _ = frame.shape
    coords = [(int(landmarks[i].x * fw), int(landmarks[i].y * fh))
              for i in MOUTH_OUTLINE]
    coords = np.array(coords)
    mx1, my1 = np.min(coords, axis=0)
    mx2, my2 = np.max(coords, axis=0)
    pad = 6
    mx1, my1 = max(0, mx1 - pad), max(0, my1 - pad)
    mx2, my2 = min(fw, mx2 + pad), min(fh, my2 + pad)
    cv2.rectangle(frame, (mx1, my1), (mx2, my2), color, 2)
    return mx1, my1


def save_drowsy_snapshot(frame):
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    cv2.imwrite(SNAPSHOT_PATH, frame)
    return f"{BACKEND_ROOT}/static/{SNAPSHOT_NAME}?ts={int(time.time() * 1000)}"


# ============================================================
#  Main Loop
# ============================================================
def main():
    # --- CNN Model ---
    cnn_available = os.path.exists(MODEL_PATH)
    model = None
    lstm_model = None

    if cnn_available:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("CNN model loaded.")
    else:
        print("WARNING: eye_model_finetuned.h5 not found. Running in EAR-only mode.")

    if os.path.exists(LSTM_MODEL_PATH):
        lstm_model = tf.keras.models.load_model(LSTM_MODEL_PATH)
        print("LSTM model loaded.")
    else:
        print("WARNING: LSTM model not found.")

    # --- MediaPipe ---
    BaseOptions           = mp.tasks.BaseOptions
    FaceLandmarker        = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode     = mp.tasks.vision.RunningMode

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

    # Reduce capture overhead without changing logic
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # ============================================================
    #  Stage 4 State Variables
    # ============================================================
    calibration_start   = time.time()
    calibration_samples = []
    ear_threshold       = 0.20
    is_calibrated       = False

    blink_count        = 0
    closure_start_time = None
    is_eye_drowsy      = False
    last_beep_time     = 0.0

    # ============================================================
    #  Stage 5 State Variables
    # ============================================================
    mar_calib_start     = None
    mar_calib_samples   = []
    mar_threshold       = 0.55
    mar_calib_done      = False

    smooth_mar          = 0.0
    yawn_start_time     = None
    is_yawning          = False
    yawn_count          = 0
    last_yawn_time      = 0.0
    recent_yawn_times   = []

    # ============================================================
    #  LSTM State Variables
    # ============================================================
    lstm_prediction     = 0.0
    lstm_state          = "Awake"

    frame_count = 0
    print("Stage 5 — Keep eyes OPEN for 3s (EAR calib), then mouth CLOSED for 2s (MAR calib).")

    last_api_update = 0
    last_logged_event = None
    last_logged_time = 0

    backend_update_lock = threading.Lock()
    backend_update_in_flight = False

    last_cnn_time = 0.0
    last_lstm_time = 0.0
    current_snapshot_url = None

    def post_backend_update(payload):
        nonlocal backend_update_in_flight
        try:
            requests.post(BACKEND_URL, json=payload, timeout=1)
        except Exception as e:
            print("Backend API error:", e)
        finally:
            with backend_update_lock:
                backend_update_in_flight = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        now = time.time()

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )

        try:
            result = landmarker.detect_for_video(mp_image, int(frame_count * 33))
        except Exception:
            result = None

        # ---- Per-frame defaults ----
        smooth_ear       = 0.0
        smooth_pred      = 1.0
        eye_state_cnn    = "Open"
        closure_duration = 0.0
        mar_valid        = False

        if result and result.face_landmarks:
            lm = result.face_landmarks[0]

            # ==================================================
            #  EAR Computation
            # ==================================================
            try:
                ear_l = calculate_ear(lm, LEFT_EAR_INDICES)
                ear_r = calculate_ear(lm, RIGHT_EAR_INDICES)
                ear_buffer.append((ear_l + ear_r) / 2.0)
                smooth_ear = sum(ear_buffer) / len(ear_buffer)
                ear_sequence.append(smooth_ear)
            except Exception:
                smooth_ear = 0.20

            # ==================================================
            #  LSTM Temporal Prediction
            # ==================================================
            if (
                lstm_model is not None
                and len(ear_sequence) == SEQUENCE_LENGTH
                and (now - last_lstm_time) > 0.5
            ):
                try:
                    seq = np.array(ear_sequence, dtype=np.float32).reshape(1, SEQUENCE_LENGTH, 1)
                    lstm_prediction = float(lstm_model.predict(seq, verbose=0)[0][0])
                    lstm_state = "Drowsy" if lstm_prediction > LSTM_THRESHOLD else "Awake"
                    last_lstm_time = now
                except Exception as e:
                    print("LSTM error:", e)

            # ==================================================
            #  CNN Prediction
            # ==================================================
            if (
                cnn_available
                and model is not None
                and (now - last_cnn_time) > 0.15
            ):
                try:
                    l_crop, (lx1, ly1, lx2, ly2) = get_eye_crop(frame, lm, LEFT_EYE_INDICES)
                    r_crop, (rx1, ry1, rx2, ry2)  = get_eye_crop(frame, lm, RIGHT_EYE_INDICES)

                    if l_crop.size > 0 and r_crop.size > 0:
                        pred_l = model.predict(normalize_eye_crop(l_crop), verbose=0)[0][0]
                        pred_r = model.predict(normalize_eye_crop(r_crop), verbose=0)[0][0]
                        pred_buffer.append((pred_l + pred_r) / 2.0)
                        smooth_pred = sum(pred_buffer) / len(pred_buffer)
                        eye_state_cnn = "Open" if smooth_pred >= CNN_CLOSED_THRESHOLD else "Closed"

                        box_col = (0, 255, 0) if eye_state_cnn == "Open" else (0, 0, 255)
                        cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), box_col, 2)
                        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), box_col, 2)

                        lp = cv2.resize(l_crop, (80, 80))
                        rp = cv2.resize(r_crop, (80, 80))
                        frame[0:80, frame.shape[1]-170:frame.shape[1]-90] = lp
                        frame[0:80, frame.shape[1]-80:frame.shape[1]]     = rp
                        cv2.putText(frame, "L", (frame.shape[1]-165, 75),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                        cv2.putText(frame, "R", (frame.shape[1]-75, 75),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

                        last_cnn_time = now
                except Exception:
                    pass

            # ==================================================
            #  MAR Computation
            # ==================================================
            try:
                raw_mar, mar_valid = calculate_mar(lm)
                if mar_valid:
                    mar_buffer.append(raw_mar)
                    smooth_mar = sum(mar_buffer) / len(mar_buffer)
            except Exception:
                mar_valid = False

            # ==================================================
            #  EAR Calibration Phase
            # ==================================================
            if not is_calibrated:
                elapsed = now - calibration_start
                if elapsed < CALIBRATION_DURATION:
                    if smooth_ear >= CALIB_MIN_EAR:
                        calibration_samples.append(smooth_ear)
                    cv2.putText(frame, "Phase 1: EAR Calibration...",
                                (int(frame.shape[1]/2) - 200, int(frame.shape[0]/2) - 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                    cv2.putText(frame, f"Keep eyes OPEN  ({int(CALIBRATION_DURATION - elapsed)+1}s)",
                                (int(frame.shape[1]/2) - 190, int(frame.shape[0]/2) + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
                else:
                    valid = [s for s in calibration_samples if s >= CALIB_MIN_EAR]
                    if valid:
                        ear_open_avg = sum(valid) / len(valid)
                        ear_threshold = ear_open_avg * 0.75
                        print(f"EAR calib → open_avg={ear_open_avg:.3f}  threshold={ear_threshold:.3f}")
                    else:
                        print("EAR calib warning: no valid samples. Using default 0.20.")
                    is_calibrated = True
                    mar_calib_start = now

            # ==================================================
            #  MAR Calibration Phase
            # ==================================================
            elif not mar_calib_done:
                elapsed_mar = now - mar_calib_start
                if elapsed_mar < MAR_CALIB_DURATION:
                    if mar_valid and MAR_CALIB_MIN <= smooth_mar <= MAR_CALIB_MAX:
                        mar_calib_samples.append(smooth_mar)
                    cv2.putText(frame, "Phase 2: MAR Calibration...",
                                (int(frame.shape[1]/2) - 200, int(frame.shape[0]/2) - 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                    cv2.putText(frame, f"Keep mouth CLOSED  ({int(MAR_CALIB_DURATION - elapsed_mar)+1}s)",
                                (int(frame.shape[1]/2) - 190, int(frame.shape[0]/2) + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
                else:
                    if mar_calib_samples:
                        mar_closed_avg = sum(mar_calib_samples) / len(mar_calib_samples)
                        mar_threshold  = mar_closed_avg * 40.0
                        print(f"MAR calib → closed_avg={mar_closed_avg:.3f}  threshold={mar_threshold:.3f}")
                    else:
                        print("MAR calib warning: no valid samples. Using default 0.55.")
                    mar_calib_done = True

            # ==================================================
            #  EAR Blink + Drowsy State Machine
            # ==================================================
            if is_calibrated:
                ear_is_low = smooth_ear < ear_threshold

                if ear_is_low:
                    if closure_start_time is None:
                        closure_start_time = now
                    closure_duration = now - closure_start_time

                    if closure_duration >= DROWSY_THRESHOLD:
                        if eye_state_cnn == "Closed":
                            is_eye_drowsy = True
                            if now - last_beep_time >= BEEP_INTERVAL:
                                beep_async(1000, 200)
                                last_beep_time = now
                        else:
                            is_eye_drowsy = False
                else:
                    if closure_start_time is not None:
                        closed_for = now - closure_start_time
                        if BLINK_MIN < closed_for < BLINK_MAX:
                            blink_count += 1
                            print(f"Blink #{blink_count}  (EAR duration: {closed_for:.3f}s)")
                    closure_start_time = None
                    is_eye_drowsy = False
                    closure_duration = 0.0

            # ==================================================
            #  MAR Yawn State Machine
            # ==================================================
            if mar_calib_done and mar_valid:
                mar_is_high = smooth_mar > (mar_threshold * 1.15)

                if mar_is_high:
                    if yawn_start_time is None:
                        yawn_start_time = now
                    yawn_duration = now - yawn_start_time

                    if yawn_duration >= YAWN_MIN_DURATION:
                        is_yawning = True
                        if now - last_yawn_time >= YAWN_COOLDOWN:
                            yawn_count += 1
                            recent_yawn_times.append(now)
                            beep_async(YAWN_BEEP_FREQ, 150)
                            last_yawn_time = now
                            print(f"Yawn #{yawn_count}")
                else:
                    yawn_start_time = None
                    is_yawning = False

            # Mouth bounding box (Stage 5)
            if mar_calib_done:
                mouth_color = (0, 100, 255) if is_yawning else (255, 165, 0)
                try:
                    draw_mouth_box(frame, lm, color=mouth_color)
                except Exception:
                    pass

        else:
            # Face lost — reset EAR timer (Stage 4 behaviour unchanged)
            closure_start_time = None
            is_eye_drowsy      = False
            closure_duration   = 0.0
            yawn_start_time    = None
            is_yawning         = False
            cv2.putText(frame, "No Face Detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        # ==================================================
        #  Yawn-based drowsy check
        # ==================================================
        recent_yawn_times = [t for t in recent_yawn_times if now - t <= YAWN_DROWSY_WINDOW]
        yawn_triggered_drowsy = len(recent_yawn_times) >= YAWN_DROWSY_COUNT

        # Final composite drowsy flag
        is_drowsy = (
            is_eye_drowsy
            or yawn_triggered_drowsy
            or lstm_prediction > LSTM_THRESHOLD
        )

        if is_drowsy:
            if current_snapshot_url is None:
                current_snapshot_url = save_drowsy_snapshot(frame.copy())
        else:
            current_snapshot_url = None

        # ==================================================
        #  BACKEND API UPDATE
        # ==================================================
        payload = {
            "driverState": (
                "Drowsy"
                if is_drowsy
                else "Yawning"
                if is_yawning
                else "Awake"
            ),
            "ear": float(smooth_ear),
            "mar": float(smooth_mar),
            "blinkCount": int(blink_count),
            "yawnCount": int(yawn_count),
            "alertStatus": "Active" if is_drowsy else "Normal",
            "fatigueScore": round(float(lstm_prediction * 100), 1),
        }

        if current_snapshot_url is not None:
            payload["cameraFrameUrl"] = current_snapshot_url

        event_type = None
        if is_eye_drowsy:
            event_type = "drowsy"
        elif is_yawning:
            event_type = "yawn"

        if (
            event_type is not None
            and (
                event_type != last_logged_event
                or now - last_logged_time > 10
            )
        ):
            payload["eventType"] = event_type
            last_logged_event = event_type
            last_logged_time = now

        if now - last_api_update > 2:
            with backend_update_lock:
                if not backend_update_in_flight:
                    backend_update_in_flight = True
                    last_api_update = now
                    threading.Thread(
                        target=post_backend_update,
                        args=(payload.copy(),),
                        daemon=True
                    ).start()

        # ==================================================
        #  ON-SCREEN DISPLAY
        # ==================================================
        if not is_calibrated:
            status_text  = "CALIBRATING"
            status_color = (0, 255, 255)
        elif is_drowsy:
            status_text  = "DROWSY!"
            status_color = (0, 0, 255)
        else:
            status_text  = "AWAKE"
            status_color = (0, 255, 0)

        if is_drowsy:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 100), -1)
            frame = cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)
            cv2.putText(frame, "DROWSINESS ALERT!",
                        (int(frame.shape[1]/2) - 190, int(frame.shape[0]/2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        if is_yawning:
            cv2.putText(frame, "YAWNING!",
                        (int(frame.shape[1]/2) - 100, int(frame.shape[0]/2) + 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 140, 255), 3)

        eye_label = "Open" if smooth_ear >= ear_threshold else "Closed"
        info_lines = [
            (f"State : {eye_label}",
             (20, 40),
             (0,255,0) if eye_label=="Open" else (0,0,255)),
            (f"EAR   : {smooth_ear:.3f}  Th:{ear_threshold:.3f}",
             (20, 80),
             (255,255,255)),
            (f"Timer : {closure_duration:.1f}s",
             (20, 120),
             (0,140,255) if closure_duration > 1.0 else (255,255,255)),
            (f"Blinks: {blink_count}",
             (20, 160),
             (255,255,255)),
            (f"CNN   : {smooth_pred:.3f}",
             (20, 200),
             (200,200,200)),
            (f"LSTM  : {lstm_prediction:.3f}  {lstm_state}",
             (20, 240),
             (0,255,255) if lstm_state == "Drowsy" else (180,180,180)),
            (f"MAR   : {smooth_mar:.3f}  Th:{mar_threshold:.3f}",
             (20, 280),
             (0,200,255) if is_yawning else (255,255,255)),
            (f"Yawns : {yawn_count}  (60s: {len(recent_yawn_times)})",
             (20, 320),
             (0,140,255) if yawn_triggered_drowsy else (255,255,255)),
        ]
        for text, pos, col in info_lines:
            cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.72, col, 2)

        cv2.putText(frame, status_text, (frame.shape[1] - 220, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 3)

        cv2.imshow("Stage 5 — Drowsiness + Yawn Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()
    print("Stage 5 closed.")


if __name__ == "__main__":
    main()
