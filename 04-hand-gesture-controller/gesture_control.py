import os, time, urllib.request
import cv2
import mediapipe as mp
import pyautogui

MODEL = "hand_landmarker.task"
if not os.path.exists(MODEL):
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/latest/hand_landmarker.task", MODEL)

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=MODEL),
    running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=1)

cap = cv2.VideoCapture(0)
ready = True
with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = detector.detect_for_video(image, int(time.monotonic() * 1000))

        text = "No hand"
        if result.hand_landmarks:
            p = result.hand_landmarks[0]
            # a finger is up if its tip is above its middle joint
            up = [p[tip].y < p[tip - 2].y for tip in (8, 12, 16, 20)]
            dist = lambda a, b: ((p[a].x - p[b].x) ** 2 + (p[a].y - p[b].y) ** 2) ** 0.5
            thumb = dist(4, 17) > dist(3, 17)
            text = f"Fingers: {sum(up) + thumb}"
            if ready and up == [True, False, False, False]:
                pyautogui.press("right"); ready = False
            elif ready and up == [True, True, False, False]:
                pyautogui.press("left"); ready = False
            elif sum(up) == 0:
                ready = True      # make a fist to reset

        cv2.putText(frame, text, (20, 40), 0, 1, (0, 255, 0), 2)
        cv2.imshow("Gesture control (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()