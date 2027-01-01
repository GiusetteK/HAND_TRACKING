"""Interactive hand tracking HUD."""

from pathlib import Path
import asyncio
import math
import tempfile
import threading
import time
from queue import Queue

import cv2
import edge_tts
import mediapipe as mp
import numpy as np
from playsound import playsound
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parent
ASSET_SEARCH_DIRS = (SCRIPT_DIR, REPOSITORY_ROOT, Path.cwd())


def resolve_asset(filename):
    for directory in ASSET_SEARCH_DIRS:
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    return SCRIPT_DIR / filename


def resolve_directory(directory_name):
    for directory in ASSET_SEARCH_DIRS:
        candidate = directory / directory_name
        if candidate.is_dir():
            return candidate
    return SCRIPT_DIR / directory_name


HAND_MODEL = resolve_asset("hand_landmarker.task")
SEGMENTATION_MODEL = resolve_asset("selfie_segmenter.tflite")
BACKGROUND_IMAGE = resolve_asset("background.jpg")
FACE_REFERENCE_DIR = resolve_directory("face_reference")

CAMERA_INDEX = 1
CAMERA_SIZE = (800, 600)
WINDOW_NAME = "Hand Tracking HUD"
WINDOW_SIZE = (960, 720)

FACE_SIZE = (200, 200)
FACE_MATCH_DISTANCE = 75
FACE_DETECTION_INTERVAL = 5
FACE_BOX_THICKNESS = 1

SMOOTHING_ALPHA = 0.35
COMMAND_HOLD_SECONDS = 0.45
WORD_HOLD_SECONDS = 0.35
SWAP_HANDEDNESS = True

VOICE_NAME = "it-IT-ElsaNeural"
VOICE_RATE = "-15%"
WELCOME_MESSAGE = "Welcome back, sir. HUD ready."
ASSISTANCE_MESSAGE = "Hello sir, how can I help you?"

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
    return (
        int(SMOOTHING_ALPHA * current[0] + (1 - SMOOTHING_ALPHA) * previous[0]),
        int(SMOOTHING_ALPHA * current[1] + (1 - SMOOTHING_ALPHA) * previous[1]),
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


def finger_is_up(points, tip_id, joint_id, wrist, scale):
    tip = points[tip_id]
    joint = points[joint_id]
    return (
        tip[1] < joint[1] - 0.08 * scale
        and math.dist(tip, wrist) > math.dist(joint, wrist) * 1.08
    )


def finger_is_folded(points, tip_id, joint_id, wrist):
    return (
        math.dist(points[tip_id], wrist)
        < math.dist(points[joint_id], wrist) * 1.15
    )


def recognize_word_gesture(hand, width, height):
    points = [to_pixel(point, width, height) for point in hand]
    wrist = points[0]
    scale = max(1.0, math.dist(points[0], points[9]))

    thumb_tip = points[4]
    thumb_joint = points[3]
    little_tip = points[20]
    little_joint = points[18]

    thumb_extended = (
        math.dist(thumb_tip, wrist)
        > math.dist(thumb_joint, wrist) * 1.08
    )
    thumb_up = (
        thumb_extended
        and thumb_tip[1] < thumb_joint[1] - 0.08 * scale
    )
    thumb_horizontal = (
        thumb_extended
        and abs(thumb_tip[0] - thumb_joint[0])
        > 1.3 * abs(thumb_tip[1] - thumb_joint[1])
    )
    little_up = (
        little_tip[1] < little_joint[1] - 0.08 * scale
        and math.dist(little_tip, wrist)
        > math.dist(little_joint, wrist) * 1.08
    )

    index_up = finger_is_up(points, 8, 6, wrist, scale)
    middle_up = finger_is_up(points, 12, 10, wrist, scale)
    index_folded = finger_is_folded(points, 8, 6, wrist)
    middle_folded = finger_is_folded(points, 12, 10, wrist)
    ring_folded = finger_is_folded(points, 16, 14, wrist)
    little_folded = finger_is_folded(points, 20, 18, wrist)

    if thumb_horizontal and index_folded and middle_folded and ring_folded and little_folded:
        return "I"
    if thumb_up and index_up and middle_up and ring_folded and little_folded:
        return "HE"
    if index_up and middle_folded and ring_folded and little_folded:
        return "YOU"
    return None


def recognize_command_gesture(hand, width, height):
    points = [to_pixel(point, width, height) for point in hand]
    thumb = points[4]
    middle_tip = points[12]
    middle_joint = points[10]
    ring_tip = points[16]
    ring_joint = points[14]
    little_tip = points[20]
    little_joint = points[18]
    wrist = points[0]
    scale = max(1.0, math.dist(wrist, points[9]))

    pinch_limit = max(28, int(scale * 0.22))
    thumb_middle = math.dist(thumb, middle_tip) < pinch_limit
    thumb_ring = math.dist(thumb, ring_tip) < pinch_limit

    middle_down = (
        middle_tip[1] >= middle_joint[1]
        and ring_tip[1] >= ring_joint[1]
    )
    thumb_up = (
        thumb[1] < points[3][1] - 0.08 * scale
        and math.dist(thumb, wrist) > math.dist(points[3], wrist) * 1.08
    )
    little_up = (
        little_tip[1] < little_joint[1] - 0.08 * scale
        and math.dist(little_tip, wrist)
        > math.dist(little_joint, wrist) * 1.08
    )
    index_folded = finger_is_folded(points, 8, 6, wrist)
    middle_folded = finger_is_folded(points, 12, 10, wrist)
    ring_folded = finger_is_folded(points, 16, 14, wrist)

    if thumb_middle:
        return "MENU"
    if thumb_ring:
        return "SAY"
    if thumb_up and little_up and index_folded and middle_folded and ring_folded:
        return "LIST"
    if middle_down:
        return "EXIT"
    return None


def replace_background(frame, mp_image, segmenter, background):
    result = segmenter.segment(mp_image)
    category_mask = result.category_mask.numpy_view()
    person_mask = (category_mask == 1).astype(np.float32)

    height, width = frame.shape[:2]
    person_mask = cv2.resize(person_mask, (width, height))
    person_mask = cv2.GaussianBlur(person_mask, (0, 0), 3)
    alpha = person_mask[:, :, np.newaxis]

    resized_background = cv2.resize(background, (width, height))
    composite = frame.astype(np.float32) * alpha
    composite += resized_background.astype(np.float32) * (1.0 - alpha)
    return np.clip(composite, 0, 255).astype(np.uint8)


def speech_worker(speech_queue):
    while True:
        text = speech_queue.get()
        try:
            if text is None:
                return

            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as file:
                audio_path = Path(file.name)

            try:
                message = edge_tts.Communicate(
                    text,
                    voice=VOICE_NAME,
                    rate=VOICE_RATE,
                )
                asyncio.run(
                    asyncio.wait_for(message.save(str(audio_path)), timeout=30)
                )
                playsound(str(audio_path))
            finally:
                audio_path.unlink(missing_ok=True)
        except Exception as error:
            print(f"Speech synthesis failed: {error}")
        finally:
            speech_queue.task_done()


def load_face_recognizer(face_cascade):
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths = [
        path
        for path in FACE_REFERENCE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in image_extensions
    ]
    if not image_paths:
        raise RuntimeError(
            f"No face-reference images found in {FACE_REFERENCE_DIR}"
        )

    faces = []
    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detected = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )
        if not len(detected):
            continue

        x, y, width, height = max(
            detected,
            key=lambda box: box[2] * box[3],
        )
        face = cv2.resize(gray[y:y + height, x:x + width], FACE_SIZE)
        faces.append(cv2.equalizeHist(face))

    if not faces:
        raise RuntimeError(
            "No usable face-reference images found. "
            "Use clear, front-facing photos."
        )

    recognizer = cv2.face.LBPHFaceRecognizer_create(
        threshold=FACE_MATCH_DISTANCE
    )
    recognizer.train(faces, np.ones(len(faces), dtype=np.int32))
    return recognizer


def draw_status(output, gesture_status):
    cv2.putText(
        output,
        f"Gesture: {gesture_status}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )


def draw_command_menu(output, width):
    items = (
        "Thumb + middle: toggle menu",
        "Thumb + ring: speak assistance phrase",
        "Middle + ring down: exit",
        "Thumb + little raised: toggle command list",
    )
    panel_x = max(12, width - 410)
    panel_y = 20

    cv2.rectangle(
        output,
        (panel_x - 10, panel_y - 10),
        (width - 10, panel_y + 116),
        (20, 20, 20),
        -1,
    )
    for index, item in enumerate(items):
        cv2.putText(
            output,
            item,
            (panel_x, panel_y + 18 + index * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def main():
    for asset in (HAND_MODEL, SEGMENTATION_MODEL, BACKGROUND_IMAGE):
        if not asset.is_file():
            raise FileNotFoundError(f"Required asset not found: {asset}")
    if not FACE_REFERENCE_DIR.is_dir():
        raise FileNotFoundError(
            f"Face-reference folder not found: {FACE_REFERENCE_DIR}"
        )
    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "cv2.face is unavailable. Install opencv-contrib-python "
            "in this Python environment."
        )

    background = cv2.imread(str(BACKGROUND_IMAGE))
    if background is None:
        raise RuntimeError(f"Could not read background image: {BACKGROUND_IMAGE}")

    cascade_path = Path(
        cv2.data.haarcascades
    ) / "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(str(cascade_path))
    if face_cascade.empty():
        raise RuntimeError("Could not load OpenCV's face detector.")
    face_recognizer = load_face_recognizer(face_cascade)

    hand_options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL)),
        num_hands=2,
    )
    hand_detector = vision.HandLandmarker.create_from_options(hand_options)

    segmenter_options = vision.ImageSegmenterOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(SEGMENTATION_MODEL)
        ),
        output_category_mask=True,
    )
    segmenter = vision.ImageSegmenter.create_from_options(segmenter_options)

    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        hand_detector.close()
        segmenter.close()
        raise RuntimeError(
            f"Could not open camera {CAMERA_INDEX}; try another index."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
    print(
        "Camera resolution:",
        int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "x",
        int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, *WINDOW_SIZE)

    speech_queue = Queue()
    speech_thread = threading.Thread(
        target=speech_worker,
        args=(speech_queue,),
        daemon=True,
    )
    speech_thread.start()
    speech_queue.put(WELCOME_MESSAGE)

    background_mode = False
    both_fists_were_closed = False
    menu_open = False
    candidate_command = None
    candidate_command_since = 0.0
    last_command = None
    candidate_word = None
    candidate_word_since = 0.0
    last_word = None
    last_word_seen = 0.0
    shutdown_requested = False
    frame_count = 0
    cached_faces = []

    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the camera.")

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            frame_count += 1

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )
            hand_result = hand_detector.detect(mp_image)

            fists = {}
            words = []
            commands = []

            for i, hand in enumerate(hand_result.hand_landmarks):
                handedness = hand_result.handedness[i]
                detected_side = (
                    handedness[0].category_name if handedness else str(i)
                )
                side = (
                    {"Left": "Right", "Right": "Left"}.get(
                        detected_side, detected_side
                    )
                    if SWAP_HANDEDNESS
                    else detected_side
                )
                fists[side] = is_closed_fist(hand, width, height)

                word = recognize_word_gesture(hand, width, height)
                if word:
                    points = [to_pixel(point, width, height) for point in hand]
                    words.append((
                        word,
                        (
                            min(point[0] for point in points),
                            max(25, min(point[1] for point in points) - 15),
                        ),
                    ))

                command = recognize_command_gesture(hand, width, height)
                if command:
                    points = [to_pixel(point, width, height) for point in hand]
                    commands.append((
                        command,
                        (
                            min(point[0] for point in points),
                            max(25, min(point[1] for point in points) - 15),
                        ),
                    ))

            now = time.monotonic()
            current_command = commands[0][0] if commands else None
            if current_command is None:
                candidate_command = None
                candidate_command_since = 0.0
            elif current_command != candidate_command:
                candidate_command = current_command
                candidate_command_since = now
                last_command = None
            elif (
                now - candidate_command_since >= COMMAND_HOLD_SECONDS
                and current_command != last_command
            ):
                last_command = current_command
                if current_command == "MENU" or current_command == "LIST":
                    menu_open = not menu_open
                elif current_command == "SAY":
                    speech_queue.put(ASSISTANCE_MESSAGE)
                elif current_command == "EXIT":
                    shutdown_requested = True

            current_word = words[0][0] if words else None
            if current_word is None:
                candidate_word = None
                candidate_word_since = 0.0
                if now - last_word_seen > 0.6:
                    last_word = None
            else:
                last_word_seen = now
                if current_word != candidate_word:
                    candidate_word = current_word
                    candidate_word_since = now
                elif (
                    now - candidate_word_since >= WORD_HOLD_SECONDS
                    and current_word != last_word
                ):
                    speech_queue.put(current_word.lower())
                    last_word = current_word

            both_fists = len(fists) == 2 and all(fists.values())
            if both_fists and not both_fists_were_closed:
                background_mode = not background_mode
            both_fists_were_closed = both_fists

            if both_fists:
                gesture_status = "background toggle"
            elif any(fists.values()):
                gesture_status = "fist"
            elif candidate_command is not None:
                gesture_status = candidate_command.lower()
            elif words:
                gesture_status = words[0][0]
            else:
                gesture_status = "waiting"

            if frame_count == 1 or frame_count % FACE_DETECTION_INTERVAL == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                detected_faces = face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(60, 60),
                )
                cached_faces = []
                for x, y, face_width, face_height in detected_faces:
                    face = cv2.resize(
                        gray[y:y + face_height, x:x + face_width],
                        FACE_SIZE,
                    )
                    _label, confidence = face_recognizer.predict(
                        cv2.equalizeHist(face)
                    )
                    cached_faces.append((
                        x,
                        y,
                        face_width,
                        face_height,
                        confidence < FACE_MATCH_DISTANCE,
                    ))

            if background_mode:
                output = replace_background(
                    frame,
                    mp_image,
                    segmenter,
                    background,
                )
            else:
                output = frame.copy()

            if not background_mode:
                for x, y, face_width, face_height, is_known in cached_faces:
                    if is_known:
                        cv2.rectangle(
                            output,
                            (x, y),
                            (x + face_width, y + face_height),
                            (0, 255, 0),
                            FACE_BOX_THICKNESS,
                            cv2.LINE_AA,
                        )

                for hand in hand_result.hand_landmarks:
                    points = [to_pixel(point, width, height) for point in hand]
                    for start, end in HAND_CONNECTIONS:
                        cv2.line(
                            output,
                            points[start],
                            points[end],
                            (0, 255, 0),
                            2,
                            cv2.LINE_AA,
                        )
                    for point in points:
                        cv2.circle(
                            output,
                            point,
                            4,
                            (0, 0, 255),
                            -1,
                            cv2.LINE_AA,
                        )

            for word, position in words:
                cv2.putText(
                    output,
                    word,
                    position,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            for command, position in commands:
                cv2.putText(
                    output,
                    command,
                    position,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 180, 80),
                    2,
                    cv2.LINE_AA,
                )

            if menu_open:
                draw_command_menu(output, width)

            draw_status(output, gesture_status)
            cv2.imshow(WINDOW_NAME, output)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or shutdown_requested:
                break
    finally:
        camera.release()
        hand_detector.close()
        segmenter.close()
        speech_queue.put(None)
        speech_thread.join(timeout=2)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
