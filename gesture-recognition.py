import cv2
import mediapipe as mp
import numpy as np
import pyautogui

FONT = cv2.FONT_HERSHEY_SIMPLEX  # Classier, thinner font

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=1
)
mp_draw = mp.solutions.drawing_utils

# Face detector
mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.7)

# Load your custom images
img_finger_mouth = cv2.imread('images/monkey_thinking.jpeg')
img_pointing = cv2.imread('images/monkey_idea.jpeg')

# Desired window size
WINDOW_WIDTH = 480
WINDOW_HEIGHT = 480

# Get screen resolution
screen_width, screen_height = pyautogui.size()

# Calculate position to center the window
x = (screen_width - (WINDOW_WIDTH * 2)) // 2  # *2 for both displays side by side
y = (screen_height - WINDOW_HEIGHT) // 2

# Create and position the window (moveWindow might fail on some systems; wrap in try)
cv2.namedWindow("Gesture Recognition", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Gesture Recognition", WINDOW_WIDTH * 2, WINDOW_HEIGHT)
try:
    cv2.moveWindow("Gesture Recognition", x, y)
except Exception:
    pass

# Resize images to fit the right-hand display
if img_finger_mouth is not None:
    img_finger_mouth = cv2.resize(img_finger_mouth, (WINDOW_WIDTH, WINDOW_HEIGHT))
if img_pointing is not None:
    img_pointing = cv2.resize(img_pointing, (WINDOW_WIDTH, WINDOW_HEIGHT))

# Open camera
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WINDOW_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WINDOW_HEIGHT)

# Gesture smoothing
gesture_history = []
HISTORY_SIZE = 8
last_stable_gesture = None
gesture_hold_frames = 0
MIN_HOLD_FRAMES = 10


def put_centered_text(img, text, y_ratio=0.5, font_scale=1.0, color=(255, 255, 255), thickness=2):
    """Draw text centered horizontally and placed vertically based on a ratio of height"""
    h, w = img.shape[:2]
    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, font_scale, thickness)[0]
    text_x = (w - text_size[0]) // 2
    text_y = int(h * y_ratio)
    cv2.putText(img, text, (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX, font_scale, color, thickness)


# Function to check if finger is 'in mouth' (uses mouth_zone returned by face detector)
def is_finger_in_mouth_dynamic(hand_landmarks, mouth_zone, frame_width, frame_height):
    (mx1, my1, mx2, my2) = mouth_zone
    tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    tip_x = int(tip.x * frame_width)
    tip_y = int(tip.y * frame_height)
    return mx1 < tip_x < mx2 and my1 < tip_y < my2


def get_dynamic_mouth_zone(frame, detection):
    """
    Returns the mouth zone coordinates (mx1,my1,mx2,my2) for detection usage
    and draws the face bounding box (not the mouth box).
    NOTE: we clamp coordinates to frame bounds to avoid out-of-range drawing.
    """
    h, w = frame.shape[:2]

    # Face bounding box (relative to frame)
    bbox = detection.location_data.relative_bounding_box
    # relative values may be slightly out of [0,1], clamp after scaling
    x1 = int(bbox.xmin * w)
    y1 = int(bbox.ymin * h)
    x2 = int((bbox.xmin + bbox.width) * w)
    y2 = int((bbox.ymin + bbox.height) * h)

    # clamp coords to valid image range
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))

    # Approximate mouth area (kept small inside the face; returned for detection)
    mx1 = int(x1 + (x2 - x1) * 0.25)
    mx2 = int(x1 + (x2 - x1) * 0.75)
    my1 = int(y1 + (y2 - y1) * 0.55)
    my2 = int(y1 + (y2 - y1) * 0.80)

    # clamp mouth coords as well
    mx1 = max(0, min(mx1, w - 1))
    mx2 = max(0, min(mx2, w - 1))
    my1 = max(0, min(my1, h - 1))
    my2 = max(0, min(my2, h - 1))

    # Draw the FULL FACE rectangle (green). We DON'T draw the mouth rectangle.
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

    return (mx1, my1, mx2, my2)


# Function to check for a pointing gesture
def is_pointing_gesture(hand_landmarks):
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    index_pip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]

    middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    middle_pip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]

    ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    ring_pip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_PIP]

    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
    pinky_pip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_PIP]

    # index extended (tip higher than pip on y-axis)
    index_extended = index_tip.y < index_pip.y

    # check other fingers roughly curled (tip below or near pip)
    middle_curled = middle_tip.y > (middle_pip.y - 0.05)
    ring_curled = ring_tip.y > (ring_pip.y - 0.05)
    pinky_curled = pinky_tip.y > (pinky_pip.y - 0.05)

    if index_extended and middle_curled and ring_curled and pinky_curled:
        return True
    return False


def smooth_gesture(gesture):
    """Smooth gesture detection to avoid flickering. Uses globals for history counters."""
    global last_stable_gesture, gesture_hold_frames

    gesture_history.append(gesture)
    if len(gesture_history) > HISTORY_SIZE:
        gesture_history.pop(0)

    gesture_count = gesture_history.count(gesture)
    threshold = HISTORY_SIZE * 0.6

    if gesture is not None and gesture_count > threshold:
        gesture_hold_frames += 1
        if gesture_hold_frames >= MIN_HOLD_FRAMES:
            last_stable_gesture = gesture
    else:
        gesture_hold_frames = max(0, gesture_hold_frames - 1)
        if gesture is None and gesture_hold_frames == 0:
            none_count = gesture_history.count(None)
            if none_count > HISTORY_SIZE * 0.7:
                last_stable_gesture = None

    return last_stable_gesture


print("=" * 60)
print("MediaPipe Gesture Recognition - Dual Display")
print("=" * 60)
print("\nInstructions:")
print("- Position your hand in front of the camera")
print("- Try moving your hand to center-top for 'finger in mouth'")
print("- Try pointing gesture (index finger extended)")
print("- Press 'q' to quit")
print("\nWindows:")
print("- 'Camera Feed' - Always shows your webcam")
print("- 'Detected Gesture' - Shows images when gestures detected")
print("=" * 60)

# Create initial gesture display
gesture_display = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)
put_centered_text(gesture_display, 'No gesture detected', y_ratio=0.45, font_scale=1.0)
put_centered_text(gesture_display, 'Waiting for gesture...', y_ratio=0.55, font_scale=0.7, color=(180, 180, 180))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Mirror & prepare frame
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Face detection (rgb input)
    face_results = face_detector.process(rgb_frame)
    dynamic_mouth_zone = None

    if face_results.detections:
        detection = face_results.detections[0]
        # pass the original (BGR) frame so the drawn face rectangle shows on camera_display
        dynamic_mouth_zone = get_dynamic_mouth_zone(frame, detection)

    # Hand detection
    results = hands.process(rgb_frame)
    camera_display = frame.copy()
    detected_gesture = None

    # Analyze hand landmarks
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # draw landmarks
            mp_draw.draw_landmarks(
                camera_display,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_draw.DrawingSpec(color=(0, 255, 255), thickness=2),
            )

            # index fingertip position (pixel coords)
            height, width = camera_display.shape[:2]
            index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            tip_x = int(index_tip.x * width)
            tip_y = int(index_tip.y * height)
            cv2.circle(camera_display, (tip_x, tip_y), 12, (0, 255, 255), -1)

            # detect gestures (finger-in-mouth uses dynamic mouth zone)
            if dynamic_mouth_zone is not None and is_finger_in_mouth_dynamic(hand_landmarks, dynamic_mouth_zone, width, height):
                detected_gesture = "finger_in_mouth"
                cv2.circle(camera_display, (tip_x, tip_y), 24, (0, 255, 0), 4)
            elif is_pointing_gesture(hand_landmarks):
                detected_gesture = "pointing"

    # smoothing
    smooth_detected = smooth_gesture(detected_gesture)

    # Update gesture display (right pane)
    if smooth_detected == "finger_in_mouth" and img_finger_mouth is not None:
        gesture_display = img_finger_mouth.copy()
    elif smooth_detected == "pointing" and img_pointing is not None:
        gesture_display = img_pointing.copy()
    else:
        gesture_display = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)
        put_centered_text(gesture_display, 'No gesture detected', y_ratio=0.45, font_scale=1.0)
        put_centered_text(gesture_display, 'Waiting for gesture...', y_ratio=0.55, font_scale=0.7, color=(180, 180, 180))

    # status text placement scaled to frame
    h, w = camera_display.shape[:2]
    status_text = "No gesture" if detected_gesture is None else f"Detected: {detected_gesture}"
    cv2.putText(camera_display, status_text, (int(0.03 * w), int(0.08 * h)), FONT, 0.7, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(camera_display, "Press 'q' to quit", (int(0.03 * w), int(0.95 * h)), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # stability progress bar (relative to width)
    if detected_gesture is not None:
        progress = min(gesture_hold_frames / MIN_HOLD_FRAMES, 1.0)
        bar_x = int(0.05 * w)
        bar_y = int(0.12 * h)
        bar_w = int(0.6 * w)
        bar_h = int(0.04 * h)
        cv2.rectangle(camera_display, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (100, 100, 100), 3)
        inner_w = int(bar_w * progress)
        if inner_w > 0:
            color = (0, 255, 0) if progress >= 1.0 else (0, 165, 255)
            cv2.rectangle(camera_display, (bar_x, bar_y), (bar_x + inner_w, bar_y + bar_h), color, -1)
        cv2.putText(camera_display, "Stability", (bar_x + bar_w + 10, bar_y + bar_h - 4), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    # Combine left (camera) and right (gesture image) into a single window (resized to match)
    camera_display_resized = cv2.resize(camera_display, (WINDOW_WIDTH, WINDOW_HEIGHT))
    gesture_display_resized = cv2.resize(gesture_display, (WINDOW_WIDTH, WINDOW_HEIGHT))
    combined_display = np.hstack((camera_display_resized, gesture_display_resized))
    cv2.imshow('Gesture Recognition', combined_display)

    # Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\nGesture recognition stopped. Goodbye!")