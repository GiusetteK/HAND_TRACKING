# Hand Tracking Projects

Three standalone Python demos for webcam hand tracking, gesture drawing, and an interactive HUD.
Each folder contains one focused script.

## Project versions

| Folder | Focus | Gestures and features |
| --- | --- | --- |
| [`hand_tracking`](hand_tracking/hand_tracking.py) | Hand tracking | Detects up to two hands and draws their landmarks and connections. |
| [`hand_tracking_drawing`](hand_tracking_drawing/hand_tracking_drawing.py) | Gesture drawing | Draws with either hand, creates an inverted-color rectangle with two pinches, and clears with a fist. |
| [`hand_tracking_HUD`](hand_tracking_HUD/hand_tracking_hud.py) | Interactive HUD | Combines hand-sign speech, gesture drawing, face recognition from local reference photos, and a replacement background. |

The scripts are separate programs, not modules that need to be run together.

## Requirements

- Windows 10/11
- Python 3.10 or 3.11 (use a Python version supported by the installed MediaPipe release)
- A working webcam
- Internet access for Edge TTS, speech recognition, and Gemini in the HUD version
- A Gemini API key to use the HUD voice assistant

Create and activate a virtual environment, then install the shared and HUD dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install mediapipe opencv-contrib-python numpy edge-tts playsound==1.2.2 google-genai SpeechRecognition sounddevice
```

`opencv-contrib-python` provides the `cv2.face` module used by the face-recognition demo. Do not install it alongside `opencv-python` in the same environment; they both provide the `cv2` package.

Before starting the HUD, set your Gemini API key in the current PowerShell window:

```powershell
$env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
python hand_tracking_HUD/hand_tracking_hud.py
```

Get an API key from [Google AI Studio](https://aistudio.google.com/app/apikey). Keep it private: do not paste it into the Python file or commit it to GitHub. The environment variable above applies only to the current PowerShell window.

## Model and image files

Model files and personal images are intentionally not included in this repository.
Put these files in the repository root:

- `hand_landmarker.task` — required by all three programs.
- `selfie_segmenter.tflite` — required by the HUD program.
- `background.jpg` — the replacement background used by the HUD program.
- `face_reference/` — a folder containing several clear photos of the same person for the HUD demo.

The scripts search for assets first next to the script, then in the repository root,
and finally in the directory from which the script was launched. This also supports
running a copied script directly from another folder.

Download [`hand_landmarker.task`](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) for hand detection.
Download [`selfie_segmenter.tflite`](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite) for the HUD background effect; it outputs the person/background category mask expected by the script.
Use a locally stored background image in JPEG format.

The HUD face demo loads the largest detected face from each image in `face_reference/`. Use several varied, well-lit photos. The face model is a basic local LBPH demonstration, not secure identity verification; it can misidentify people and must not be used for access control or other consequential decisions.

## Run a version

From the repository root, with the virtual environment active:

```powershell
python hand_tracking/hand_tracking.py
python hand_tracking_drawing/hand_tracking_drawing.py
python hand_tracking_HUD/hand_tracking_hud.py
```

Press **Esc** in the OpenCV window to exit. Camera index and capture size are configured near the top of each script. The camera may choose a different resolution if it does not support the requested one.

## Gesture controls

### Drawing version

- Pinch thumb and index on either hand to draw with that hand.
- Pinch thumb and index on both hands to preview a rectangle; release to commit it.
- The rectangle's interior has inverted colors.
- Close a fist to clear the drawing and rectangles.

### HUD version

- Horizontal thumb: display and speak **I**.
- Index finger raised: display and speak **YOU**.
- Thumb, index, and middle fingers raised: display and speak **HE**.
- Thumb and middle finger pinched: no command is assigned yet.
- Thumb and ring finger pinched: speak the configured assistance phrase.
- Thumb and little finger raised: open or close the command menu.
- Press **V**: record one Italian utterance, send its transcription to Gemini, and speak Gemini's reply. Pause briefly when you finish speaking; press **V** again for the next turn.
- The command menu lists the gestures and actions available in the HUD.
- Pinch thumb and index with one hand: draw with either hand.
- Pinch thumb and index with both hands: create a color-inverting rectangle.
- Close one fist: clear the drawing and rectangles.
- Close both fists to toggle the replacement background.
- Press **Esc** to exit.

The hand gestures use landmark heuristics and may need good lighting, a clear view of the hand, and calibration for different orientations.
The voice assistant records from the default microphone only after **V** is pressed. It sends the audio to Google's speech-recognition service for transcription, then sends the recognized text to Gemini. Gemini replies are spoken using Microsoft's Edge TTS service. These features require Internet access; Gemini usage may be subject to the account's API limits and billing terms.

## Known limitations

- MediaPipe and OpenCV processing speed depends on the camera, CPU, and requested resolution.
- Requested webcam resolution is not guaranteed; each script prints the actual resolution when available.
- Handedness labels are swapped in the scripts to match the mirrored preview and the requested controls. If controls feel reversed, adjust `SWAP_HANDEDNESS`.
- Face detection is run periodically in the HUD to reduce processing load, so its displayed box can lag slightly.
- Personal photos, model assets, and generated speech files should remain local and are excluded from version control by `.gitignore`.
