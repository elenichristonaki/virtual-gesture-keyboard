import cv2
import mediapipe as mp
import time
import os
import math
import numpy as np

MODEL_PATH = os.path.join("models", "hand_landmarker.task")

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
KEYBOARD_OFFSET = 90

COLOR_BG_PANEL = (22, 22, 26)
COLOR_KEY_DEFAULT = (48, 50, 58)
COLOR_KEY_SPECIAL = (68, 62, 82)
COLOR_KEY_HOVER = (230, 145, 45)
COLOR_KEY_ACTIVE = (95, 210, 110)
COLOR_KEY_BORDER = (110, 115, 130)
COLOR_TEXT = (245, 245, 248)
COLOR_ACCENT = (255, 190, 60)

typed_text = ""
last_click_time = 0
last_pressed_key = None
pinch_was_active = False
shift_active = False
smoothed_index = None

# MediaPipe hand landmark connections.
hand_connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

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
        ("SHIFT", "SHIFT", 1.5),
        ("Z", "z", 1), ("X", "x", 1), ("C", "c", 1),
        ("V", "v", 1), ("B", "b", 1), ("N", "n", 1),
        ("M", "m", 1),
        ("BACK", "BACKSPACE", 1.8)
    ],
    [
        ("CLEAR", "CLEAR", 1.8),
        ("SPACE", "SPACE", 4.8),
        ("ENTER", "ENTER", 1.8)
    ]
]


def draw_rounded_rect(img, pt1, pt2, color, radius=12, thickness=-1):
    x1, y1 = pt1
    x2, y2 = pt2
    w = x2 - x1
    h = y2 - y1
    radius = min(radius, w // 2, h // 2)

    if thickness < 0:
        cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        cv2.circle(img, (x1 + radius, y1 + radius), radius, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x2 - radius, y1 + radius), radius, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x1 + radius, y2 - radius), radius, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x2 - radius, y2 - radius), radius, color, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness, cv2.LINE_AA)


def draw_hand(frame, landmarks, pinch_active=False):
    height, width, _ = frame.shape
    points = [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]

    overlay = frame.copy()
    for start, end in hand_connections:
        cv2.line(overlay, points[start], points[end], (130, 220, 170), 2, cv2.LINE_AA)

    for i, point in enumerate(points):
        if i in (4, 8):
            continue
        cv2.circle(overlay, point, 4, (200, 140, 255), -1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    thumb_pt = points[4]
    index_pt = points[8]
    line_color = COLOR_KEY_ACTIVE if pinch_active else (180, 180, 180)
    cv2.line(frame, thumb_pt, index_pt, line_color, 2, cv2.LINE_AA)
    cv2.circle(frame, thumb_pt, 7, line_color, -1, cv2.LINE_AA)

    return points


def draw_keyboard(frame, index_position=None, current_time=0.0):
    height, width, _ = frame.shape

    key_height = max(44, min(62, int(height * 0.08)))
    gap = max(8, int(width * 0.008))
    bottom_margin = max(20, int(height * 0.03))

    total_height = len(keyboard_rows) * key_height + (len(keyboard_rows) - 1) * gap
    start_y = height - total_height - bottom_margin - KEYBOARD_OFFSET

    panel_x1 = int(width * 0.05)
    panel_x2 = int(width * 0.95)
    panel_y1 = start_y - 18
    panel_y2 = start_y + total_height + 18

    overlay = frame.copy()
    draw_rounded_rect(overlay, (panel_x1, panel_y1), (panel_x2, panel_y2), COLOR_BG_PANEL, radius=20, thickness=-1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    draw_rounded_rect(frame, (panel_x1, panel_y1), (panel_x2, panel_y2), (80, 85, 100), radius=20, thickness=1)

    hovered_key = None

    max_weight = max(sum(key[2] for key in row) for row in keyboard_rows)
    available_width = int(width * 0.86)
    normal_key_width = (available_width - (max_weight - 1) * gap) / max_weight

    keys_overlay = frame.copy()

    for row_index, row in enumerate(keyboard_rows):
        row_weight = sum(key[2] for key in row)
        row_width = row_weight * normal_key_width + (len(row) - 1) * gap

        x = int((width - row_width) / 2)
        y = start_y + row_index * (key_height + gap)

        for label, value, weight in row:
            key_width = int(normal_key_width * weight)
            x1, y1 = x, y
            x2, y2 = x + key_width, y + key_height

            is_hovered = False
            if index_position is not None:
                ix, iy = index_position
                if x1 <= ix <= x2 and y1 <= iy <= y2:
                    is_hovered = True
                    hovered_key = value

            # Έλεγχος αν το πλήκτρο μόλις πατήθηκε (flash effect 0.18s)
            is_just_pressed = (
                last_pressed_key == value
                and (current_time - last_click_time) < 0.18
            )

            is_special = len(value) > 1
            if is_just_pressed:
                bg_color = COLOR_KEY_ACTIVE
                border_color = (220, 255, 220)
            elif value == "SHIFT" and shift_active:
                bg_color = COLOR_KEY_HOVER
                border_color = COLOR_ACCENT
            elif is_hovered:
                bg_color = COLOR_KEY_HOVER
                border_color = COLOR_ACCENT
            elif is_special:
                bg_color = COLOR_KEY_SPECIAL
                border_color = COLOR_KEY_BORDER
            else:
                bg_color = COLOR_KEY_DEFAULT
                border_color = COLOR_KEY_BORDER

            draw_rounded_rect(keys_overlay, (x1, y1 + 3), (x2, y2 + 3), (10, 10, 12), radius=10, thickness=-1)
            draw_rounded_rect(keys_overlay, (x1, y1), (x2, y2), bg_color, radius=10, thickness=-1)
            draw_rounded_rect(keys_overlay, (x1, y1), (x2, y2), border_color, radius=10, thickness=1)

            display_label = label.upper() if (shift_active and len(label) == 1) else (
                label.lower() if len(label) == 1 else label
            )

            font_scale = 0.72 if len(display_label) == 1 else 0.48
            thickness = 2 if len(display_label) == 1 else 1

            text_size = cv2.getTextSize(display_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
            text_x = x1 + (key_width - text_size[0]) // 2
            text_y = y1 + (key_height + text_size[1]) // 2

            cv2.putText(
                keys_overlay,
                display_label,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                COLOR_TEXT,
                thickness,
                cv2.LINE_AA
            )

            x = x2 + gap

    cv2.addWeighted(keys_overlay, 0.88, frame, 0.12, 0, frame)
    return hovered_key


def draw_text_box(frame, text, current_time):
    _, width, _ = frame.shape
    box_x1, box_y1 = int(width * 0.05), 65
    box_x2, box_y2 = int(width * 0.95), 155

    overlay = frame.copy()
    draw_rounded_rect(overlay, (box_x1, box_y1), (box_x2, box_y2), COLOR_BG_PANEL, radius=16, thickness=-1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    draw_rounded_rect(frame, (box_x1, box_y1), (box_x2, box_y2), (90, 95, 115), radius=16, thickness=1)

    cv2.putText(
        frame,
        "TYPED TEXT" + ("  [SHIFT ON]" if shift_active else ""),
        (box_x1 + 20, box_y1 + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        COLOR_ACCENT if shift_active else (160, 165, 180),
        1,
        cv2.LINE_AA
    )

    cursor = "|" if int(current_time * 2) % 2 == 0 else ""

    lines = text.split("\n")
    visible_lines = lines[-2:]

    for idx, line in enumerate(visible_lines):
        suffix = cursor if idx == len(visible_lines) - 1 else ""
        shown = (line + suffix)[-52:]
        y_pos = box_y1 + 52 + idx * 26
        cv2.putText(
            frame,
            shown,
            (box_x1 + 20, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            COLOR_TEXT,
            2,
            cv2.LINE_AA
        )


def press_key(key):
    global typed_text, shift_active

    if key is None:
        return

    if key == "BACKSPACE":
        typed_text = typed_text[:-1]
    elif key == "SPACE":
        typed_text += " "
    elif key == "ENTER":
        typed_text += "\n"
    elif key == "CLEAR":
        typed_text = ""
    elif key == "SHIFT":
        shift_active = not shift_active
    else:
        typed_text += key.upper() if shift_active else key.lower()


def main():
    global typed_text, last_click_time, last_pressed_key, pinch_was_active, smoothed_index

    if not os.path.exists(MODEL_PATH):
        print("Hand model not found:", MODEL_PATH)
        return

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6
    )

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not cap.isOpened():
        print("Could not open webcam.")
        return

    print("Virtual Gesture Keyboard started!")
    print("Press Q to quit or C to clear the text.")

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
                current_time = time.monotonic()

                index_position = None
                hand_detected = False
                pinch_active = False

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = int((current_time - start_time) * 1000)

                result = detector.detect_for_video(mp_image, timestamp_ms)

                if result.hand_landmarks:
                    hand_detected = True
                    landmarks = result.hand_landmarks[0]

                    raw_index = (int(landmarks[8].x * width), int(landmarks[8].y * height))
                    thumb_pos = (int(landmarks[4].x * width), int(landmarks[4].y * height))
                    wrist_pos = (int(landmarks[0].x * width), int(landmarks[0].y * height))
                    middle_mcp = (int(landmarks[9].x * width), int(landmarks[9].y * height))

                    # Scale the pinch threshold to the size of the hand.
                    palm_size = max(1.0, math.dist(wrist_pos, middle_mcp))
                    pinch_distance = math.dist(thumb_pos, raw_index)
                    pinch_active = pinch_distance < (palm_size * 0.36)

                    # Smooth cursor movement to reduce jitter.
                    if smoothed_index is None:
                        smoothed_index = raw_index
                    else:
                        alpha = 0.55
                        sx = int(alpha * raw_index[0] + (1 - alpha) * smoothed_index[0])
                        sy = int(alpha * raw_index[1] + (1 - alpha) * smoothed_index[1])
                        smoothed_index = (sx, sy)

                    index_position = smoothed_index
                    draw_hand(frame, landmarks, pinch_active)

                    cv2.circle(frame, (int(width * 0.05) + 10, 35), 7, COLOR_KEY_ACTIVE, -1, cv2.LINE_AA)
                    cv2.putText(
                        frame,
                        "HAND TRACKING ACTIVE",
                        (int(width * 0.05) + 26, 41),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        COLOR_TEXT,
                        2,
                        cv2.LINE_AA
                    )
                else:
                    smoothed_index = None
                    cv2.circle(frame, (int(width * 0.05) + 10, 35), 7, (60, 140, 255), -1, cv2.LINE_AA)
                    cv2.putText(
                        frame,
                        "SHOW YOUR HAND TO TYPE",
                        (int(width * 0.05) + 26, 41),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (180, 190, 210),
                        2,
                        cv2.LINE_AA
                    )

                hovered_key = draw_keyboard(frame, index_position, current_time)

                if index_position is not None:
                    cursor_color = COLOR_KEY_ACTIVE if pinch_active else COLOR_ACCENT
                    cv2.circle(frame, index_position, 14, cursor_color, 2, cv2.LINE_AA)
                    cv2.circle(frame, index_position, 4, (255, 255, 255), -1, cv2.LINE_AA)

                if (
                    hand_detected
                    and pinch_active
                    and not pinch_was_active
                    and hovered_key is not None
                    and current_time - last_click_time > 0.30
                ):
                    press_key(hovered_key)
                    last_click_time = current_time
                    last_pressed_key = hovered_key

                pinch_was_active = pinch_active

                draw_text_box(frame, typed_text, current_time)

                cv2.putText(
                    frame,
                    "Pinch thumb + index to type  |  Q: Quit  |  C: Clear",
                    (int(width * 0.05), height - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (200, 205, 220),
                    1,
                    cv2.LINE_AA
                )

                cv2.imshow("Virtual Gesture Keyboard", frame)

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
