"""Interactive hand tracking HUD."""

from pathlib import Path
import asyncio
import math
import os
import tempfile
import threading
import time
from queue import Empty, Full, Queue

import cv2
import edge_tts
from elevenlabs import ElevenLabs
from elevenlabs.conversational_ai.conversation import AudioInterface, Conversation
import mediapipe as mp
import numpy as np
import sounddevice as sd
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

DRAW_COLOR = (255, 0, 0)  # BGR blue
DRAW_THICKNESS = 4
RECTANGLE_THICKNESS = 2
SMOOTHING_ALPHA = 0.35
STRAIGHTEN_MIN_LENGTH = 90
STRAIGHTEN_STILL_RADIUS = 8
STRAIGHTEN_HOLD_SECONDS = 0.7
STRAIGHT_STROKE_RATIO = 0.88
STROKE_POINT_SPACING = 3
COMMAND_HOLD_SECONDS = 0.45
WORD_HOLD_SECONDS = 0.35
SWAP_HANDEDNESS = True

VOICE_NAME = "it-IT-ElsaNeural"
VOICE_RATE = "-15%"
WELCOME_MESSAGE = "Bentornato Signore, HUD pronto."
ASSISTANCE_MESSAGE = "Salve Signore, come posso esserti utile?"
ELEVENLABS_API_KEY_ENV = "ELEVENLABS_API_KEY"
ELEVENLABS_AGENT_ID_ENV = "ELEVENLABS_AGENT_ID"
SPEECH_SAMPLE_RATE = 16000
CONVERSATION_BLOCK_SAMPLES = 4000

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


def draw_stroke(image, points):
    if len(points) == 1:
        cv2.circle(image, points[0], 3, DRAW_COLOR, -1, cv2.LINE_AA)
        return

    for start, end in zip(points, points[1:]):
        cv2.line(
            image,
            start,
            end,
            DRAW_COLOR,
            DRAW_THICKNESS,
            cv2.LINE_AA,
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
    thumb_tip = to_pixel(hand[4], width, height)
    thumb_joint = to_pixel(hand[3], width, height)
    index_base = to_pixel(hand[5], width, height)

    # Do not treat an extended thumb-index pinch as a fist.
    thumb_extended = (
        math.dist(thumb_tip, index_base)
        > math.dist(thumb_joint, index_base) * 1.15
    )
    if thumb_extended:
        return False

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
    ring_tip = points[16]
    ring_joint = points[14]
    little_tip = points[20]
    little_joint = points[18]
    wrist = points[0]
    scale = max(1.0, math.dist(wrist, points[9]))

    pinch_limit = max(28, int(scale * 0.22))
    thumb_ring = math.dist(thumb, ring_tip) < pinch_limit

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

    if thumb_ring:
        return "SAY"
    if (
        thumb_up
        and little_up
        and index_folded
        and middle_folded
        and ring_folded
    ):
        return "LIST"
    return None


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
        image,
        (x1, y1),
        (x2, y2),
        DRAW_COLOR,
        RECTANGLE_THICKNESS,
        cv2.LINE_AA,
    )


def invert_rectangle(image, point_a, point_b):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = rectangle_corners(point_a, point_b)
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x1 < x2 and y1 < y2:
        image[y1:y2, x1:x2] = cv2.bitwise_not(image[y1:y2, x1:x2])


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


class HUDAudioInterface(AudioInterface):
    """Streams microphone audio to ElevenLabs and plays its audio responses."""

    def __init__(self, status_queue):
        self.status_queue = status_queue
        self._input_callback = None
        self._listening = threading.Event()
        self._stopping = threading.Event()
        self._input_audio = Queue(maxsize=20)
        self._output_audio = Queue()
        self._input_stream = None
        self._output_stream = None
        self._input_thread = None
        self._output_thread = None
        self.ready = threading.Event()

    def start(self, input_callback):
        self._input_callback = input_callback
        self._stopping.clear()
        try:
            self._output_stream = sd.RawOutputStream(
                samplerate=SPEECH_SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=CONVERSATION_BLOCK_SAMPLES,
            )
            self._output_stream.start()
            self._output_thread = threading.Thread(
                target=self._play_audio,
                daemon=True,
            )
            self._output_thread.start()
            self._input_thread = threading.Thread(
                target=self._send_audio,
                daemon=True,
            )
            self._input_thread.start()
            self._input_stream = sd.InputStream(
                samplerate=SPEECH_SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=CONVERSATION_BLOCK_SAMPLES,
                callback=self._capture_audio,
            )
            self._input_stream.start()
            self.ready.set()
        except Exception:
            self.stop()
            raise

    def set_listening(self, enabled):
        if enabled:
            self._clear_queue(self._input_audio)
            self._listening.set()
        else:
            self._listening.clear()
            self._clear_queue(self._input_audio)

    def _capture_audio(self, audio, _frames, _time_info, status):
        if status:
            self.status_queue.put(f"Microphone: {status}")
        if not self._listening.is_set():
            return
        try:
            self._input_audio.put_nowait(audio.copy().tobytes())
        except Full:
            self.status_queue.put("Microphone buffer is full; check the connection.")

    def _send_audio(self):
        while not self._stopping.is_set():
            try:
                audio = self._input_audio.get(timeout=0.1)
            except Empty:
                continue
            try:
                if self._listening.is_set() and self._input_callback is not None:
                    self._input_callback(audio)
            except Exception as error:
                print(f"Could not send microphone audio: {error}")
                self.status_queue.put("Microphone streaming failed; check the console.")
            finally:
                self._input_audio.task_done()

    def output(self, audio):
        if not self._stopping.is_set():
            self._output_audio.put(audio)

    def _play_audio(self):
        while not self._stopping.is_set() or not self._output_audio.empty():
            try:
                audio = self._output_audio.get(timeout=0.1)
            except Empty:
                continue
            try:
                if self._output_stream is not None:
                    self._output_stream.write(audio)
            except Exception as error:
                if not self._stopping.is_set():
                    print(f"Could not play ElevenLabs audio: {error}")
                    self.status_queue.put("Audio playback failed; check the console.")
            finally:
                self._output_audio.task_done()

    def interrupt(self):
        self._clear_queue(self._output_audio)
        if self._output_stream is not None:
            self._output_stream.abort()
            self._output_stream.start()

    @staticmethod
    def _clear_queue(audio_queue):
        while True:
            try:
                audio_queue.get_nowait()
            except Empty:
                return
            else:
                audio_queue.task_done()

    def stop(self):
        self.set_listening(False)
        self._stopping.set()
        self._clear_queue(self._output_audio)
        if self._input_stream is not None:
            self._input_stream.stop()
            self._input_stream.close()
        if self._output_stream is not None:
            self._output_stream.abort()
            self._output_stream.close()
        for thread in (self._input_thread, self._output_thread):
            if thread is not None:
                thread.join(timeout=2)


def assistant_worker(
    request_queue,
    status_queue,
    assistant_busy,
    api_key,
    agent_id,
):
    conversation = None
    audio_interface = None

    def on_agent_response(text):
        print(f"ElevenLabs: {text}")
        status_queue.put(f"ElevenLabs: {text[:90]}")
        audio_interface.set_listening(False)
        assistant_busy.clear()

    def on_user_transcript(text):
        print(f"You: {text}")
        status_queue.put(f"You: {text[:90]}")

    def on_disconnect(details):
        audio_interface.set_listening(False)
        status_queue.put(f"ElevenLabs disconnected: {details}")
        assistant_busy.clear()

    try:
        while True:
            request = request_queue.get()
            try:
                if request is None:
                    return

                if not api_key or not agent_id:
                    missing = []
                    if not api_key:
                        missing.append(ELEVENLABS_API_KEY_ENV)
                    if not agent_id:
                        missing.append(ELEVENLABS_AGENT_ID_ENV)
                    status_queue.put(
                        "Set these environment variables: " + ", ".join(missing)
                    )
                    continue

                if conversation is None:
                    status_queue.put("Connecting to ElevenLabs...")
                    client = ElevenLabs(api_key=api_key)
                    audio_interface = HUDAudioInterface(status_queue)
                    conversation = Conversation(
                        client=client,
                        agent_id=agent_id,
                        requires_auth=True,
                        audio_interface=audio_interface,
                        callback_agent_response=on_agent_response,
                        callback_user_transcript=on_user_transcript,
                        callback_disconnect=on_disconnect,
                    )
                    conversation.start_session()
                    if not audio_interface.ready.wait(timeout=15):
                        raise RuntimeError(
                            "Timed out while opening the ElevenLabs audio session."
                        )
                else:
                    conversation.register_user_activity()

                audio_interface.set_listening(True)
                status_queue.put("Listening to ElevenLabs. Speak now.")
            except Exception as error:
                print(f"ElevenLabs conversation failed: {error}")
                status_queue.put("ElevenLabs failed; check the key, agent ID, and console.")
                assistant_busy.clear()
                if conversation is not None:
                    conversation.end_session()
                    conversation = None
                    audio_interface = None
            finally:
                request_queue.task_done()
    finally:
        if conversation is not None:
            conversation.end_session()
            conversation.wait_for_session_end()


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


def draw_assistant_status(output, assistant_status):
    cv2.putText(
        output,
        assistant_status[:100],
        (12, output.shape[0] - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 0),
        1,
        cv2.LINE_AA,
    )


def draw_command_menu(output, width):
    items = (
        "GESTURE COMMANDS",
        "Horizontal thumb: say I",
        "Index finger raised: say YOU",
        "Thumb, index + middle raised: say HE",
        "Thumb + middle pinch: no action assigned",
        "Thumb + ring pinch: speak assistance phrase",
        "Thumb + little finger raised: toggle this menu",
        "Press V: talk to the ElevenLabs agent",
        "One-hand thumb + index pinch: draw",
        "Both-hand thumb + index pinches: inversion rectangle",
        "One fist: clear drawings and rectangles",
        "Two fists: toggle replacement background",
        "Esc: exit",
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.39
    line_height = 22
    max_text_width = max(
        cv2.getTextSize(item, font, font_scale, 1)[0][0]
        for item in items
    )
    panel_width = min(width - 16, max_text_width + 20)
    panel_x = max(8, width - panel_width - 8)
    panel_y = 12
    panel_height = 14 + line_height * len(items)

    cv2.rectangle(
        output,
        (panel_x, panel_y),
        (panel_x + panel_width, panel_y + panel_height),
        (20, 20, 20),
        -1,
    )
    for index, item in enumerate(items):
        cv2.putText(
            output,
            item,
            (panel_x + 10, panel_y + 20 + index * line_height),
            font,
            font_scale,
            (0, 255, 255) if index == 0 else (255, 255, 255),
            2 if index == 0 else 1,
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

    assistant_requests = Queue()
    assistant_statuses = Queue()
    assistant_busy = threading.Event()
    assistant_thread = threading.Thread(
        target=assistant_worker,
        args=(
            assistant_requests,
            assistant_statuses,
            assistant_busy,
            os.getenv(ELEVENLABS_API_KEY_ENV),
            os.getenv(ELEVENLABS_AGENT_ID_ENV),
        ),
        daemon=True,
    )
    assistant_thread.start()
    assistant_status = "Press V to talk to the ElevenLabs agent."

    background_mode = False
    both_fists_were_closed = False
    fist_was_closed = False
    menu_open = False
    draw_canvas = None
    previous_draw_points = {}
    inverted_rectangles = []
    active_rectangle = None
    wait_for_pinch_release = False
    active_stroke = []
    active_stroke_side = None
    stationary_anchor = None
    stationary_since = None
    candidate_command = None
    candidate_command_since = 0.0
    last_command = None
    candidate_word = None
    candidate_word_since = 0.0
    last_word = None
    last_word_seen = 0.0
    frame_count = 0
    cached_faces = []

    try:
        while True:
            while True:
                try:
                    assistant_status = assistant_statuses.get_nowait()
                except Empty:
                    break

            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the camera.")

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            frame_count += 1
            if draw_canvas is None or draw_canvas.shape != frame.shape:
                draw_canvas = np.zeros_like(frame)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )
            hand_result = hand_detector.detect(mp_image)

            fists = {}
            words = []
            commands = []
            pinches = {}
            hands_by_side = {}
            pinch_limit = max(25, int(width * 0.04))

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
                hands_by_side[side] = hand
                fists[side] = is_closed_fist(hand, width, height)

                thumb = to_pixel(hand[4], width, height)
                index_tip = to_pixel(hand[8], width, height)
                if (
                    math.dist(thumb, index_tip) < pinch_limit
                    and not fists[side]
                ):
                    pinches[side] = (
                        (thumb[0] + index_tip[0]) // 2,
                        (thumb[1] + index_tip[1]) // 2,
                    )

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
                if current_command == "LIST":
                    menu_open = not menu_open
                elif current_command == "SAY":
                    speech_queue.put(ASSISTANCE_MESSAGE)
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

            any_fist = any(fists.values())
            if any_fist and not both_fists and not fist_was_closed:
                draw_canvas[:] = 0
                inverted_rectangles.clear()
                active_rectangle = None
                previous_draw_points.clear()
                active_stroke = []
                active_stroke_side = None
                stationary_anchor = None
                stationary_since = None
                menu_open = False
                words = []
                commands = []
            fist_was_closed = any_fist

            both_pinching = "Left" in pinches and "Right" in pinches
            if both_fists or any_fist:
                if both_fists:
                    draw_stroke(draw_canvas, active_stroke)
                active_stroke = []
                active_stroke_side = None
                stationary_anchor = None
                stationary_since = None
                active_rectangle = None
                previous_draw_points.clear()
                wait_for_pinch_release = True
            elif active_rectangle is not None:
                if both_pinching:
                    active_rectangle = (
                        pinches["Left"],
                        pinches["Right"],
                    )
                else:
                    point_a, point_b = active_rectangle
                    if (
                        abs(point_a[0] - point_b[0]) > 5
                        and abs(point_a[1] - point_b[1]) > 5
                    ):
                        inverted_rectangles.append((point_a, point_b))
                        draw_rectangle(draw_canvas, point_a, point_b)
                    active_rectangle = None
                    wait_for_pinch_release = True
                previous_draw_points.clear()
            elif wait_for_pinch_release:
                if not pinches:
                    wait_for_pinch_release = False
                previous_draw_points.clear()
            elif both_pinching:
                draw_stroke(draw_canvas, active_stroke)
                active_stroke = []
                active_stroke_side = None
                stationary_anchor = None
                stationary_since = None
                active_rectangle = (
                    pinches["Left"],
                    pinches["Right"],
                )
                previous_draw_points.clear()
            elif len(pinches) == 1:
                drawing_side = next(iter(pinches))
                raw_tip = to_pixel(
                    hands_by_side[drawing_side][8],
                    width,
                    height,
                )
                current = smooth_point(
                    previous_draw_points.get(drawing_side),
                    raw_tip,
                )

                if active_stroke_side != drawing_side:
                    draw_stroke(draw_canvas, active_stroke)
                    active_stroke = [current]
                    active_stroke_side = drawing_side
                    stationary_anchor = current
                    stationary_since = now
                else:
                    if (
                        math.dist(current, stationary_anchor)
                        > STRAIGHTEN_STILL_RADIUS
                    ):
                        stationary_anchor = current
                        stationary_since = now
                    if (
                        math.dist(current, active_stroke[-1])
                        >= STROKE_POINT_SPACING
                    ):
                        active_stroke.append(current)

                    if (
                        stationary_since is not None
                        and should_straighten_stroke(
                            active_stroke,
                            now - stationary_since,
                        )
                    ):
                        draw_stroke(
                            draw_canvas,
                            (active_stroke[0], current),
                        )
                        active_stroke = [current]
                        stationary_anchor = current
                        stationary_since = now

                previous_draw_points = {drawing_side: current}
            else:
                draw_stroke(draw_canvas, active_stroke)
                active_stroke = []
                active_stroke_side = None
                stationary_anchor = None
                stationary_since = None
                previous_draw_points.clear()

            if both_fists:
                gesture_status = "background toggle"
            elif any_fist:
                gesture_status = "fist: cleared"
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

            for point_a, point_b in inverted_rectangles:
                invert_rectangle(output, point_a, point_b)

            drawing_mask = np.any(draw_canvas != 0, axis=2)
            output[drawing_mask] = draw_canvas[drawing_mask]

            if active_rectangle is not None:
                draw_rectangle(output, *active_rectangle)

            draw_stroke(output, active_stroke)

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
            draw_assistant_status(output, assistant_status)
            cv2.imshow(WINDOW_NAME, output)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key in (ord("v"), ord("V")):
                if assistant_busy.is_set():
                    assistant_status = "The voice assistant is busy."
                else:
                    assistant_busy.set()
                    assistant_requests.put(True)
    finally:
        camera.release()
        hand_detector.close()
        segmenter.close()
        assistant_requests.put(None)
        assistant_thread.join(timeout=2)
        speech_queue.put(None)
        speech_thread.join(timeout=2)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
