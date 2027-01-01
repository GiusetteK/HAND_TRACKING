"""Display MediaPipe hand landmarks from a webcam."""

from pathlib import Path

import cv2
import mediapipe as mp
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
WINDOW_NAME = "Hand Tracking"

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

    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the camera.")

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )
            result = detector.detect(image)

            for hand in result.hand_landmarks:
                points = [to_pixel(point, width, height) for point in hand]

                for start, end in HAND_CONNECTIONS:
                    cv2.line(
                        frame, points[start], points[end],
                        (0, 255, 0), 2, cv2.LINE_AA,
                    )

                for point in points:
                    cv2.circle(
                        frame, point, 4,
                        (0, 0, 255), -1, cv2.LINE_AA,
                    )

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
