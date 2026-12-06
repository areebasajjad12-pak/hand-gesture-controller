from collections import deque
import os
import sys
import time
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui

# Remove pyautogui's default 0.1s delay after every keypress
pyautogui.PAUSE = 0

# Run without any visible window when "--silent" is passed
SILENT_MODE = "--silent" in sys.argv

# Automatically download the official hand landmark model on first run
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

if not os.path.exists(MODEL_PATH):
    if not SILENT_MODE:
        print("Downloading hand tracking model (first run only)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

# Initialize MediaPipe HandLandmarker
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6,
)
detector = vision.HandLandmarker.create_from_options(options)

# Landmark IDs for fingertips: [Thumb, Index, Middle, Ring, Pinky]
TIP_IDS = [4, 8, 12, 16, 20]

# Connections between the 21 hand landmarks for drawing
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (5, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky & Palm
]

# Cooldowns (in seconds)
last_action_time = 0.0
VOLUME_COOLDOWN = 0.15
TAB_COOLDOWN = 0.65
HOLD_PLAY_PAUSE_DELAY = 0.55

# Require 3 consistent frames before confirming a pose (eliminates jitter)
gesture_history = deque(maxlen=3)


def open_camera():
    """Opens the webcam reliably using DirectShow first, with retries and clean fallback."""
    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        for _ in range(3):
            cap = cv2.VideoCapture(0, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                return cap
            cap.release()
            time.sleep(0.3)
    return None


def get_fingers_up(hand_landmarks, handedness_label):
    """Returns a 5-item list [Thumb, Index, Middle, Ring, Pinky] where 1 = up, 0 = down."""
    fingers = []

    hand_scale = max(abs(hand_landmarks[0].y - hand_landmarks[9].y), 0.05)
    raise_margin = 0.18 * hand_scale

    # Thumb: compare horizontal (x) position based on Left vs Right hand
    if handedness_label == "Right":
        fingers.append(1 if hand_landmarks[TIP_IDS[0]].x < hand_landmarks[TIP_IDS[0] - 1].x else 0)
    else:
        fingers.append(1 if hand_landmarks[TIP_IDS[0]].x > hand_landmarks[TIP_IDS[0] - 1].x else 0)

    # Index, Middle, Ring, Pinky: tip must be clearly above the middle joint (PIP)
    for idx in range(1, 5):
        tip_y = hand_landmarks[TIP_IDS[idx]].y
        pip_y = hand_landmarks[TIP_IDS[idx] - 2].y
        fingers.append(1 if tip_y < (pip_y - raise_margin) else 0)

    # Prevent a relaxed middle finger from blocking a 1-finger Volume Up gesture
    index_tip_y = hand_landmarks[8].y
    middle_tip_y = hand_landmarks[12].y
    if fingers[1] == 1 and fingers[3] == 0 and fingers[4] == 0:
        if middle_tip_y > index_tip_y + (0.35 * hand_scale):
            fingers[2] = 0

    return fingers


def classify_gesture(fingers):
    """Maps finger states into clean named gestures."""
    four_fingers = fingers[1:]
    if four_fingers == [1, 1, 1, 1]:
        return "OPEN_PALM"
    if four_fingers == [1, 0, 0, 0]:
        return "ONE_FINGER"
    if four_fingers == [1, 1, 0, 0]:
        return "TWO_FINGERS"
    if four_fingers == [0, 0, 0, 0]:
        return "FIST"
    return "OTHER"


def draw_hand(frame, hand_landmarks):
    """Draws hand landmarks and skeleton lines on the preview frame."""
    h, w, _ = frame.shape
    points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, points[start_idx], points[end_idx], (0, 255, 120), 2)

    for pt in points:
        cv2.circle(frame, pt, 4, (255, 255, 255), -1)


def main():
    global last_action_time

    cap = open_camera()
    if cap is None:
        print("Error: Could not access the webcam (close any other app or pythonw.exe using it).")
        return

    failed_reads = 0
    palm_start_x = None
    palm_start_time = None
    palm_swiped = False
    palm_paused = False

    # Keep triggered action labels visible briefly in preview mode
    banner_text = "No hand detected"
    banner_until = 0.0

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                failed_reads += 1
                if failed_reads == 15:
                    cap.release()
                    time.sleep(0.4)
                    cap = open_camera() or cv2.VideoCapture(0, cv2.CAP_DSHOW)
                elif failed_reads > 30:
                    print("Error: Webcam stopped sending frames (check if another app is using it).")
                    break
                time.sleep(0.05)
                continue

            failed_reads = 0

            # Flip horizontally so movement feels like a natural mirror
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            results = detector.detect(mp_image)

            current_time = time.time()
            status_text = "No hand detected"

            if results.hand_landmarks and results.handedness:
                hand_landmarks = results.hand_landmarks[0]
                handedness = results.handedness[0][0].category_name

                if not SILENT_MODE:
                    draw_hand(frame, hand_landmarks)

                fingers = get_fingers_up(hand_landmarks, handedness)
                raw_gesture = classify_gesture(fingers)
                gesture_history.append(raw_gesture)

                # Confirm gesture once steady for 3 frames
                confirmed_gesture = (
                    raw_gesture if gesture_history.count(raw_gesture) == 3 else None
                )

                if confirmed_gesture == "OPEN_PALM":
                    # Use palm center (wrist + middle knuckle average) for smooth swipe tracking
                    palm_x = (hand_landmarks[0].x + hand_landmarks[9].x) / 2.0
                    hand_scale = max(abs(hand_landmarks[0].y - hand_landmarks[9].y), 0.05)
                    swipe_threshold = max(0.08, 0.55 * hand_scale)

                    if palm_start_x is None:
                        palm_start_x = palm_x
                        palm_start_time = current_time

                    dx = palm_x - palm_start_x
                    status_text = "Open Palm -> Swipe L/R or Hold"

                    if current_time - last_action_time > TAB_COOLDOWN:
                        if dx > swipe_threshold:
                            pyautogui.hotkey("ctrl", "tab")
                            last_action_time = current_time
                            palm_start_x = palm_x
                            palm_swiped = True
                            banner_text = "Palm Swipe Right -> Next Tab"
                            banner_until = current_time + 0.8

                        elif dx < -swipe_threshold:
                            pyautogui.hotkey("ctrl", "shift", "tab")
                            last_action_time = current_time
                            palm_start_x = palm_x
                            palm_swiped = True
                            banner_text = "Palm Swipe Left -> Prev Tab"
                            banner_until = current_time + 0.8

                        elif (
                            not palm_swiped
                            and not palm_paused
                            and (current_time - palm_start_time > HOLD_PLAY_PAUSE_DELAY)
                            and abs(dx) < 0.04
                        ):
                            pyautogui.press("playpause")
                            last_action_time = current_time
                            palm_paused = True
                            banner_text = "Open Palm Hold -> Play / Pause"
                            banner_until = current_time + 0.8

                elif confirmed_gesture == "ONE_FINGER":
                    status_text = "1 Finger -> Volume Up"
                    if current_time - last_action_time > VOLUME_COOLDOWN:
                        pyautogui.press("volumeup")
                        last_action_time = current_time

                elif confirmed_gesture == "TWO_FINGERS":
                    status_text = "2 Fingers -> Volume Down"
                    if current_time - last_action_time > VOLUME_COOLDOWN:
                        pyautogui.press("volumedown")
                        last_action_time = current_time

                elif confirmed_gesture == "FIST":
                    status_text = "Fist -> Idle (Ready)"

                else:
                    status_text = "Hand detected"

                if confirmed_gesture != "OPEN_PALM":
                    palm_start_x = None
                    palm_start_time = None
                    palm_swiped = False
                    palm_paused = False
            else:
                gesture_history.clear()
                palm_start_x = None
                palm_start_time = None
                palm_swiped = False
                palm_paused = False

            if not SILENT_MODE:
                display_text = banner_text if current_time < banner_until else status_text
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (25, 25, 25), -1)
                cv2.putText(
                    frame,
                    display_text,
                    (15, 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 120),
                    2,
                )
                cv2.imshow("Hand Gesture Controller (Press Q to Quit)", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                time.sleep(0.01)

    finally:
        if cap is not None:
            cap.release()
        if not SILENT_MODE:
            cv2.destroyAllWindows()
        detector.close()


if __name__ == "__main__":
    main()