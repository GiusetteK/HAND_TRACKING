"""Draw on a webcam image using pinch gestures."""

from pathlib import Path
import math
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


SCRIPT_DIR = Path(__file__).resolve().parent
ASSET_SEARCH_DIRS = (
    SCRIPT_DIR,
    SCRIPT_DIR.parent,
    Path.cwd(),
)
MODEL_PATH = next(
    (
        directory / "hand_landmarker.task"
        for directory in ASSET_SEARCH_DIRS
        if (directory / "hand_landmarker.task").is_file()
    ),
    SCRIPT_DIR / "hand_landmarker.task",
)
CAMERA_INDEX = 1
CAPTURE_SIZE = (800, 600)
WINDOW_SIZE = (960, 720)
WINDOW_NAME = "Hand Tracking - Drawing"
DRAW_COLOR = (255, 0, 0)  # BGR blue
LINE_THICKNESS = 4
RECTANGLE_THICKNESS = 2
SMOOTHING_ALPHA = 0.35
STRAIGHTEN_MIN_LENGTH = 90
STRAIGHTEN_STILL_RADIUS = 8
STRAIGHTEN_HOLD_SECONDS = 0.7
STRAIGHT_STROKE_RATIO = 0.88
STROKE_POINT_SPACING = 3
SWAP_HANDEDNESS = True

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def to_pixel(landmark, width, height):
    return int(landmark.x * width), int(landmark.y * height)


def smooth_point(previous, current):
    if previous is None:
        return current
    alpha = SMOOTHING_ALPHA
    return (
        int(alpha * current[0] + (1 - alpha) * previous[0]),
        int(alpha * current[1] + (1 - alpha) * previous[1]),
    )


def draw_stroke(image, points):
    if len(points) == 1:
        cv2.circle(image, points[0], 3, DRAW_COLOR, -1, cv2.LINE_AA)
        return

    for start, end in zip(points, points[1:]):
        cv2.line(
            image, start, end,
            DRAW_COLOR, LINE_THICKNESS, cv2.LINE_AA,
        )


def stroke_length(points):
    return sum(
        math.dist(start, end)
        for start, end in zip(points, points[1:])
    )


def is_straight_stroke(points):
    if len(points) < 2:
        return False

    length = stroke_length(points)
    direct_distance = math.dist(points[0], points[-1])
    return (
        direct_distance >= STRAIGHTEN_MIN_LENGTH
        and length > 0
        and direct_distance / length >= STRAIGHT_STROKE_RATIO
    )


def should_straighten_stroke(points, stationary_seconds):
    return (
        stationary_seconds >= STRAIGHTEN_HOLD_SECONDS
        and is_straight_stroke(points)
    )


def is_closed_fist(hand, width, height):
    wrist = to_pixel(hand[0], width, height)
    folded = 0
    for tip_id, joint_id in ((8, 6), (12, 10), (16, 14), (20, 18)):
        tip = to_pixel(hand[tip_id], width, height)
        joint = to_pixel(hand[joint_id], width, height)
        if math.dist(tip, wrist) < math.dist(joint, wrist):
            folded += 1
    return folded >= 3


def rectangle_corners(point_a, point_b):
    return (
        min(point_a[0], point_b[0]),
        min(point_a[1], point_b[1]),
        max(point_a[0], point_b[0]),
        max(point_a[1], point_b[1]),
    )


def draw_rectangle(image, point_a, point_b):
    x1, y1, x2, y2 = rectangle_corners(point_a, point_b)
    cv2.rectangle(
        image, (x1, y1), (x2, y2),
        DRAW_COLOR, RECTANGLE_THICKNESS, cv2.LINE_AA,
    )


def invert_rectangle(image, point_a, point_b):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = rectangle_corners(point_a, point_b)
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x1 < x2 and y1 < y2:
        image[y1:y2, x1:x2] = cv2.bitwise_not(image[y1:y2, x1:x2])


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Hand Landmarker model not found: {MODEL_PATH}"
        )

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        num_hands=2,
    )
    detector = vision.HandLandmarker.create_from_options(options)
    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        detector.close()
        raise RuntimeError(
            f"Could not open camera {CAMERA_INDEX}; try another camera index."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_SIZE[0])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_SIZE[1])
    print(
        "Camera resolution:",
        int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "x",
        int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, *WINDOW_SIZE)

    canvas = None
    previous_points = {}
    fist_states = {}
    rectangles = []
    active_rectangle = None
    wait_for_pinch_release = False
    active_stroke = []
    active_stroke_side = None
    stationary_anchor = None
    stationary_since = None

    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the camera.")

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            now = time.monotonic()
            if canvas is None or canvas.shape != frame.shape:
                canvas = np.zeros_like(frame)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )
            result = detector.detect(image)

            hands = {}
            pinches = {}
            fists = {}
            pinch_limit = max(25, int(width * 0.04))

            for index, hand in enumerate(result.hand_landmarks):
                handedness = result.handedness[index]
                detected_side = (
                    handedness[0].category_name if handedness else str(index)
                )
                if SWAP_HANDEDNESS:
                    side = {"Left": "Right", "Right": "Left"}.get(
                        detected_side, detected_side
                    )
                else:
                    side = detected_side

                thumb = to_pixel(hand[4], width, height)
                index_tip = to_pixel(hand[8], width, height)
                hands[side] = hand
                fists[side] = is_closed_fist(hand, width, height)

                if (
                    math.dist(thumb, index_tip) < pinch_limit
                    and not fists[side]
                ):
                    pinches[side] = (
                        (thumb[0] + index_tip[0]) // 2,
                        (thumb[1] + index_tip[1]) // 2,
                    )

            new_fist = any(
                closed and not fist_states.get(side, False)
                for side, closed in fists.items()
            )
            both_pinching = "Left" in pinches and "Right" in pinches

            if any(fists.values()):
                if new_fist:
                    canvas[:] = 0
                    rectangles.clear()
                previous_points.clear()
                active_stroke = []
                active_stroke_side = None
                stationary_anchor = None
                stationary_since = None
                active_rectangle = None
                wait_for_pinch_release = True

            elif active_rectangle is not None:
                if both_pinching:
                    active_rectangle = (
                        pinches["Left"],
                        pinches["Right"],
                    )
                else:
                    point_a, point_b = active_rectangle
                    if abs(point_a[0] - point_b[0]) > 5 and abs(
                        point_a[1] - point_b[1]
                    ) > 5:
                        rectangles.append((point_a, point_b))
                    active_rectangle = None
                    wait_for_pinch_release = True
                previous_points.clear()

            elif wait_for_pinch_release:
                if not pinches:
                    wait_for_pinch_release = False
                previous_points.clear()

            elif both_pinching:
                draw_stroke(canvas, active_stroke)
                active_stroke = []
                active_stroke_side = None
                stationary_anchor = None
                stationary_since = None
                active_rectangle = (pinches["Left"], pinches["Right"])
                previous_points.clear()

            elif len(pinches) == 1:
                side = next(iter(pinches))
                raw_tip = to_pixel(hands[side][8], width, height)
                tip = smooth_point(previous_points.get(side), raw_tip)

                if active_stroke_side != side:
                    draw_stroke(canvas, active_stroke)
                    active_stroke = [tip]
                    active_stroke_side = side
                    stationary_anchor = tip
                    stationary_since = now
                else:
                    if math.dist(tip, stationary_anchor) > STRAIGHTEN_STILL_RADIUS:
                        stationary_anchor = tip
                        stationary_since = now
                    if (
                        math.dist(tip, active_stroke[-1])
                        >= STROKE_POINT_SPACING
                    ):
                        active_stroke.append(tip)

                    if (
                        stationary_since is not None
                        and should_straighten_stroke(
                            active_stroke,
                            now - stationary_since,
                        )
                    ):
                        draw_stroke(canvas, (active_stroke[0], tip))
                        active_stroke = [tip]
                        stationary_anchor = tip
                        stationary_since = now

                previous_points = {side: tip}
            else:
                draw_stroke(canvas, active_stroke)
                active_stroke = []
                active_stroke_side = None
                stationary_anchor = None
                stationary_since = None
                previous_points.clear()

            fist_states = fists.copy()

            output = frame.copy()
            for point_a, point_b in rectangles:
                invert_rectangle(output, point_a, point_b)

            canvas_mask = np.any(canvas != 0, axis=2)
            output[canvas_mask] = canvas[canvas_mask]

            if active_rectangle is not None:
                draw_rectangle(output, *active_rectangle)

            draw_stroke(output, active_stroke)

            for hand in result.hand_landmarks:
                points = [to_pixel(point, width, height) for point in hand]
                for start, end in HAND_CONNECTIONS:
                    cv2.line(
                        output, points[start], points[end],
                        (0, 255, 0), 2, cv2.LINE_AA,
                    )
                for point in points:
                    cv2.circle(
                        output, point, 4,
                        (0, 0, 255), -1, cv2.LINE_AA,
                    )

            cv2.imshow(WINDOW_NAME, output)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
