
import cv2
import mediapipe as mp
import time
import os
import math

# ---------------------------------------
# SETTINGS
# ---------------------------------------

MODEL_PATH = os.path.join("models", "hand_landmarker.task")

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

typed_text = ""
last_click_time = 0
pinch_was_active = False

# Move keyboard upwards
KEYBOARD_OFFSET = 150

# Hand connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# QWERTY keyboard
keyboard_rows = [
    [
        ("Q", "q", 1), ("W", "w", 1), ("E", "e", 1),
        ("R", "r", 1), ("T", "t", 1), ("Y", "y", 1),
        ("U", "u", 1), ("I", "i", 1), ("O", "o", 1),
        ("P", "p", 1)
    ],
    [
        ("A", "a", 1), ("S", "s", 1), ("D", "d", 1),
        ("F", "f", 1), ("G", "g", 1), ("H", "h", 1),
        ("J", "j", 1), ("K", "k", 1), ("L", "l", 1)
    ],
    [
        ("Z", "z", 1), ("X", "x", 1), ("C", "c", 1),
        ("V", "v", 1), ("B", "b", 1), ("N", "n", 1),
        ("M", "m", 1), ("BACK", "BACKSPACE", 2)
    ],
    [
        ("SPACE", "SPACE", 5),
        ("ENTER", "ENTER", 2)
    ]
]


# ---------------------------------------
# DRAW HAND
# ---------------------------------------

def draw_hand(frame, hand_landmarks):

    height, width, _ = frame.shape
    points = []

    for landmark in hand_landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        points.append((x, y))

    # Green connections
    for start, end in HAND_CONNECTIONS:
        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 255, 0),
            3
        )

    # Purple landmarks
    for point in points:
        cv2.circle(
            frame,
            point,
            6,
            (255, 0, 255),
            -1
        )

    return points


# ---------------------------------------
# DRAW KEYBOARD
# ---------------------------------------

def draw_keyboard(frame, index_position=None):

    height, width, _ = frame.shape

    key_height = max(28, min(48, int(height * 0.065)))
    gap = max(4, int(width * 0.006))
    bottom_margin = max(12, int(height * 0.025))

    total_height = (
        len(keyboard_rows) * key_height
        + (len(keyboard_rows) - 1) * gap
    )

    start_y = height - total_height - bottom_margin - KEYBOARD_OFFSET

    # Transparent keyboard background
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (int(width * 0.04), start_y - 12),
        (int(width * 0.96), start_y + total_height + 12),
        (20, 20, 20),
        -1
    )

    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    hovered_key = None

    max_weight = max(
        sum(key[2] for key in row)
        for row in keyboard_rows
    )

    available_width = int(width * 0.88)

    normal_key_width = (
        available_width - (max_weight - 1) * gap
    ) / max_weight

    for row_index, row in enumerate(keyboard_rows):

        row_weight = sum(key[2] for key in row)

        row_width = (
            row_weight * normal_key_width
            + (len(row) - 1) * gap
        )

        x = int((width - row_width) / 2)
        y = start_y + row_index * (key_height + gap)

        for label, value, weight in row:

            key_width = int(normal_key_width * weight)

            x1 = x
            y1 = y
            x2 = x + key_width
            y2 = y + key_height

            is_hovered = False

            if index_position is not None:

                ix, iy = index_position

                if x1 <= ix <= x2 and y1 <= iy <= y2:
                    is_hovered = True
                    hovered_key = value

            if is_hovered:
                color = (0, 200, 255)
            else:
                color = (65, 65, 65)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                -1
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (220, 220, 220),
                1
            )

            font_scale = 0.65 if len(label) <= 2 else 0.45

            text_size = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                2
            )[0]

            text_x = x1 + (key_width - text_size[0]) // 2
            text_y = y1 + (key_height + text_size[1]) // 2

            cv2.putText(
                frame,
                label,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                2
            )

            x = x2 + gap

    return hovered_key


# ---------------------------------------
# HANDLE KEY PRESS
# ---------------------------------------

def press_key(key):

    global typed_text

    if key is None:
        return

    if key == "BACKSPACE":
        typed_text = typed_text[:-1]

    elif key == "SPACE":
        typed_text += " "

    elif key == "ENTER":
        typed_text += "\n"

    else:
        typed_text += key


# ---------------------------------------
# MAIN PROGRAM
# ---------------------------------------

def main():

    global typed_text
    global last_click_time
    global pinch_was_active

    if not os.path.exists(MODEL_PATH):
        print("ERROR: Hand model not found:", MODEL_PATH)
        return

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=MODEL_PATH
        ),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    print("Virtual Gesture Keyboard started!")
    print("Press Q to quit.")
    print("Press C to clear text.")

    start_time = time.monotonic()

    try:

        with HandLandmarker.create_from_options(options) as detector:

            while True:

                success, frame = cap.read()

                if not success:
                    print("Could not read camera frame.")
                    break

                frame = cv2.flip(frame, 1)

                height, width, _ = frame.shape

                index_position = None
                hovered_key = None
                hand_detected = False
                pinch_active = False

                # Convert frame to RGB
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp_ms = int(
                    (time.monotonic() - start_time) * 1000
                )

                result = detector.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                # Hand detection
                if result.hand_landmarks:

                    hand_detected = True

                    landmarks = result.hand_landmarks[0]

                    points = draw_hand(frame, landmarks)

                    index_position = points[8]
                    thumb_position = points[4]

                    distance = math.dist(
                        thumb_position,
                        index_position
                    )

                    pinch_active = distance < width * 0.045

                    cv2.putText(
                        frame,
                        "HAND DETECTED",
                        (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 255, 0),
                        3
                    )

                    cv2.circle(
                        frame,
                        index_position,
                        12,
                        (255, 255, 0),
                        2
                    )

                else:

                    cv2.putText(
                        frame,
                        "SHOW YOUR HAND",
                        (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 165, 255),
                        3
                    )

                # Draw keyboard
                hovered_key = draw_keyboard(
                    frame,
                    index_position
                )

                # Select key using pinch
                current_time = time.monotonic()

                if (
                    hand_detected
                    and pinch_active
                    and not pinch_was_active
                    and hovered_key is not None
                    and current_time - last_click_time > 0.35
                ):

                    press_key(hovered_key)
                    last_click_time = current_time

                pinch_was_active = pinch_active

                # Text panel
                cv2.rectangle(
                    frame,
                    (20, 65),
                    (width - 20, 125),
                    (30, 30, 30),
                    -1
                )

                cv2.putText(
                    frame,
                    "TYPED TEXT:",
                    (35, 88),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (180, 180, 180),
                    1
                )

                display_text = typed_text[-45:]

                cv2.putText(
                    frame,
                    display_text,
                    (35, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                # Instructions
                cv2.putText(
                    frame,
                    "Pinch thumb + index to select | Q: quit | C: clear",
                    (20, height - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1
                )

                cv2.imshow(
                    "Virtual Gesture Keyboard",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("c"):
                    typed_text = ""

    finally:

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
