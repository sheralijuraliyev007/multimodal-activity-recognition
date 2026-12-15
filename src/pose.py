import cv2
import numpy as np
import mediapipe as mp

def extract_pose(video_path, stride=6):
    pose = mp.solutions.pose.Pose(static_image_mode =False,model_complexity = 1)
    cap = cv2.VideoCapture(video_path)

    out , i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i  % stride  == 0:
            res= pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks:
                out.append([[l.x, l.y, l.z, l.visibility] for l in res.pose_landmarks.landmark])
            else:
                out.append(np.full((33,4), np.nan))

        i += 1
    cap.release()
    pose.close()
    return np.array(out, dtype=np.float32)