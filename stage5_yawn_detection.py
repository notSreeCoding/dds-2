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
# CONFIG
# ============================================================

MODEL_PATH = "eye_model_finetuned.h5"
TASK_FILE = "face_landmarker.task"
LSTM_MODEL_PATH = "lstm_drowsiness_model.h5"

IMG_SIZE = (96, 96)

CALIBRATION_DURATION = 3.0
BLINK_MIN = 0.08
BLINK_MAX = 0.40
DROWSY_THRESHOLD = 2.5
BEEP_INTERVAL = 0.35
CNN_CLOSED_THRESHOLD = 0.45
CALIB_MIN_EAR = 0.15

MAR_CALIB_DURATION = 2.0
MAR_CALIB_MAX = 0.65
MAR_CALIB_MIN = 0.01
YAWN_MIN_DURATION = 2.2
YAWN_COOLDOWN = 2.0
YAWN_DROWSY_COUNT = 3
YAWN_DROWSY_WINDOW = 10.0
YAWN_BEEP_FREQ = 600
MAR_MIN_H_DIST = 0.02

# ============================================================
# LANDMARK INDICES
# ============================================================

LEFT_EAR_INDICES = [362,385,387,263,373,380]
RIGHT_EAR_INDICES = [33,160,158,133,153,144]

LEFT_EYE_INDICES  = [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398]
RIGHT_EYE_INDICES = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246]

MOUTH_TOP1 = 13
MOUTH_BOT1 = 14
MOUTH_TOP2 = 312
MOUTH_BOT2 = 317
MOUTH_LEFT = 61
MOUTH_RIGHT = 291

MOUTH_OUTLINE = [61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146]

# ============================================================
# BUFFERS
# ============================================================

pred_buffer = deque(maxlen=5)
ear_buffer = deque(maxlen=3)
mar_buffer = deque(maxlen=3)
ear_sequence = deque(maxlen=30)

# ============================================================
# EAR
# ============================================================

def calculate_ear(landmarks, indices):

    p = [np.array([landmarks[i].x, landmarks[i].y]) for i in indices]

    v1 = np.linalg.norm(p[1]-p[5])
    v2 = np.linalg.norm(p[2]-p[4])
    h  = np.linalg.norm(p[0]-p[3])

    if h < 1e-6:
        return 0.0

    return max((v1+v2)/(2*h),0.05)

# ============================================================
# MAR
# ============================================================

def calculate_mar(landmarks):

    top1=np.array([landmarks[MOUTH_TOP1].x,landmarks[MOUTH_TOP1].y])
    bot1=np.array([landmarks[MOUTH_BOT1].x,landmarks[MOUTH_BOT1].y])

    top2=np.array([landmarks[MOUTH_TOP2].x,landmarks[MOUTH_TOP2].y])
    bot2=np.array([landmarks[MOUTH_BOT2].x,landmarks[MOUTH_BOT2].y])

    left=np.array([landmarks[MOUTH_LEFT].x,landmarks[MOUTH_LEFT].y])
    right=np.array([landmarks[MOUTH_RIGHT].x,landmarks[MOUTH_RIGHT].y])

    h=np.linalg.norm(left-right)

    if h < MAR_MIN_H_DIST:
        return 0.0, False

    v1=np.linalg.norm(top1-bot1)
    v2=np.linalg.norm(top2-bot2)

    mar=(v1+v2)/(2*h)

    return max(mar,0.02), True

# ============================================================
# EYE CROP
# ============================================================

def get_eye_crop(frame,landmarks,indices,padding=0.2):

    h,w,_=frame.shape

    coords=[(int(landmarks[i].x*w),int(landmarks[i].y*h)) for i in indices]

    coords=np.array(coords)

    minx,miny=np.min(coords,axis=0)
    maxx,maxy=np.max(coords,axis=0)

    ew=maxx-minx
    eh=maxy-miny

    minx=max(0,int(minx-padding*ew))
    miny=max(0,int(miny-padding*eh))

    maxx=min(w,int(maxx+padding*ew))
    maxy=min(h,int(maxy+padding*eh))

    return frame[miny:maxy,minx:maxx],(minx,miny,maxx,maxy)

# ============================================================
# NORMALIZE
# ============================================================

def normalize_eye_crop(crop):

    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    gray=cv2.equalizeHist(gray)
    gray=cv2.GaussianBlur(gray,(3,3),0)

    rgb=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)

    data=np.expand_dims(cv2.resize(rgb,IMG_SIZE),axis=0).astype(np.float32)

    return preprocess_input(data)

# ============================================================
# BEEP
# ============================================================

def beep_async(freq=1000,duration_ms=200):

    threading.Thread(
        target=winsound.Beep,
        args=(freq,duration_ms),
        daemon=True
    ).start()

# ============================================================
# MAIN
# ============================================================

def main():

    cnn_available=os.path.exists(MODEL_PATH)

    model=None

    if cnn_available:
        model=tf.keras.models.load_model(MODEL_PATH)
        print("CNN loaded")

    lstm_model=tf.keras.models.load_model(LSTM_MODEL_PATH)

    BaseOptions=mp.tasks.BaseOptions
    FaceLandmarker=mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions=mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode=mp.tasks.vision.RunningMode

    options=FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=TASK_FILE),
        running_mode=VisionRunningMode.VIDEO,
        num_faces=1
    )

    landmarker=FaceLandmarker.create_from_options(options)

    cap=cv2.VideoCapture(0)

    calibration_start=time.time()
    calibration_samples=[]

    ear_threshold=0.20
    is_calibrated=False

    blink_count=0
    closure_start_time=None
    is_eye_drowsy=False

    mar_calib_start=None
    mar_calib_samples=[]
    mar_threshold=0.55
    mar_calib_done=False

    yawn_start_time=None
    is_yawning=False
    yawn_count=0
    last_yawn_time=0
    recent_yawn_times=[]

    last_beep_time=0

    frame_count=0

    while True:

        ret,frame=cap.read()
        if not ret:
            break

        frame_count+=1
        now=time.time()

        mp_image=mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        )

        result=landmarker.detect_for_video(mp_image,int(frame_count*33))

        smooth_ear=0
        smooth_pred=1
        eye_state_cnn="Open"
        closure_duration=0

        smooth_mar=0
        mar_valid=False

        lstm_pred=0
        is_lstm_drowsy=False

        if result and result.face_landmarks:

            lm=result.face_landmarks[0]

            ear_l=calculate_ear(lm,LEFT_EAR_INDICES)
            ear_r=calculate_ear(lm,RIGHT_EAR_INDICES)

            ear_buffer.append((ear_l+ear_r)/2)

            smooth_ear=sum(ear_buffer)/len(ear_buffer)

            ear_sequence.append(smooth_ear)

            # ============================
            # LSTM
            # ============================

            if len(ear_sequence)==30:

                seq=np.array(ear_sequence).reshape(1,30,1)

                lstm_pred=lstm_model.predict(seq,verbose=0)[0][0]

                if lstm_pred>0.7:
                    is_lstm_drowsy=True

            # ============================
            # CNN
            # ============================

            if cnn_available:

                l_crop,(lx1,ly1,lx2,ly2)=get_eye_crop(frame,lm,LEFT_EYE_INDICES)
                r_crop,(rx1,ry1,rx2,ry2)=get_eye_crop(frame,lm,RIGHT_EYE_INDICES)

                if l_crop.size>0 and r_crop.size>0:

                    pred_l=model.predict(normalize_eye_crop(l_crop),verbose=0)[0][0]
                    pred_r=model.predict(normalize_eye_crop(r_crop),verbose=0)[0][0]

                    pred_buffer.append((pred_l+pred_r)/2)

                    smooth_pred=sum(pred_buffer)/len(pred_buffer)

                    eye_state_cnn="Open" if smooth_pred>=CNN_CLOSED_THRESHOLD else "Closed"

                    col=(0,255,0) if eye_state_cnn=="Open" else (0,0,255)

                    cv2.rectangle(frame,(lx1,ly1),(lx2,ly2),col,2)
                    cv2.rectangle(frame,(rx1,ry1),(rx2,ry2),col,2)

            # ============================
            # MAR
            # ============================

            raw_mar,mar_valid=calculate_mar(lm)

            if mar_valid:

                mar_buffer.append(raw_mar)
                smooth_mar=sum(mar_buffer)/len(mar_buffer)

        # ======================================================
        # FINAL DROWSY
        # ======================================================

        recent_yawn_times=[t for t in recent_yawn_times if now-t<=YAWN_DROWSY_WINDOW]

        yawn_triggered_drowsy=len(recent_yawn_times)>=YAWN_DROWSY_COUNT

        is_drowsy=is_eye_drowsy or yawn_triggered_drowsy or is_lstm_drowsy

        # ======================================================
        # UI
        # ======================================================

        eye_label="Open" if smooth_ear>=ear_threshold else "Closed"

        cv2.putText(frame,f"EAR {smooth_ear:.3f}",(20,40),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
        cv2.putText(frame,f"Blink {blink_count}",(20,80),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
        cv2.putText(frame,f"MAR {smooth_mar:.3f}",(20,120),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
        cv2.putText(frame,f"LSTM {lstm_pred:.3f}",(20,160),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

        if is_drowsy:

            overlay=frame.copy()
            cv2.rectangle(overlay,(0,0),(frame.shape[1],frame.shape[0]),(0,0,100),-1)

            frame=cv2.addWeighted(overlay,0.25,frame,0.75,0)

            cv2.putText(frame,"DROWSINESS ALERT",(350,300),
                        cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,0,255),3)

        cv2.imshow("Driver Monitor",frame)

        if cv2.waitKey(1)&0xFF==ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()

if __name__=="__main__":
    main()