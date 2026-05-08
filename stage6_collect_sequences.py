import cv2
import mediapipe as mp
import numpy as np
import os
from collections import deque

# =============================
# CONFIG
# =============================

SEQUENCE_LENGTH = 30

LEFT_EAR_INDICES  = [362, 385, 387, 263, 373, 380]
RIGHT_EAR_INDICES = [33, 160, 158, 133, 153, 144]

SAVE_DIR_AWAKE  = "sequences/awake"
SAVE_DIR_DROWSY = "sequences/drowsy"

os.makedirs(SAVE_DIR_AWAKE, exist_ok=True)
os.makedirs(SAVE_DIR_DROWSY, exist_ok=True)

# =============================
# EAR CALCULATION
# =============================

def calculate_ear(landmarks, indices):
    p = [np.array([landmarks[i].x, landmarks[i].y]) for i in indices]

    v1 = np.linalg.norm(p[1] - p[5])
    v2 = np.linalg.norm(p[2] - p[4])
    h  = np.linalg.norm(p[0] - p[3])

    if h < 1e-6:
        return 0

    return (v1 + v2) / (2.0 * h)


# =============================
# FILE COUNTER
# =============================

def next_index(folder):
    files = os.listdir(folder)
    return len(files) + 1


# =============================
# MEDIAPIPE
# =============================

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1
)

landmarker = FaceLandmarker.create_from_options(options)

# =============================
# WEBCAM
# =============================

cap = cv2.VideoCapture(0)

sequence_buffer = deque(maxlen=SEQUENCE_LENGTH)

frame_id = 0

print("Press A = Awake sequence")
print("Press D = Drowsy sequence")
print("Press Q = Quit")

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )

    result = landmarker.detect_for_video(mp_image, frame_id * 33)

    if result.face_landmarks:

        lm = result.face_landmarks[0]

        ear_left = calculate_ear(lm, LEFT_EAR_INDICES)
        ear_right = calculate_ear(lm, RIGHT_EAR_INDICES)

        ear = (ear_left + ear_right) / 2.0

        sequence_buffer.append(ear)

        cv2.putText(frame, f"EAR: {ear:.3f}", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)

    cv2.imshow("LSTM Sequence Collector", frame)

    key = cv2.waitKey(1) & 0xFF

    # =============================
    # SAVE AWAKE
    # =============================

    if key == ord('a') and len(sequence_buffer) == SEQUENCE_LENGTH:

        idx = next_index(SAVE_DIR_AWAKE)

        file_path = os.path.join(SAVE_DIR_AWAKE, f"seq_{idx}.npy")

        np.save(file_path, np.array(sequence_buffer))

        print("Saved awake:", file_path)

    # =============================
    # SAVE DROWSY
    # =============================

    if key == ord('d') and len(sequence_buffer) == SEQUENCE_LENGTH:

        idx = next_index(SAVE_DIR_DROWSY)

        file_path = os.path.join(SAVE_DIR_DROWSY, f"seq_{idx}.npy")

        np.save(file_path, np.array(sequence_buffer))

        print("Saved drowsy:", file_path)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
landmarker.close()