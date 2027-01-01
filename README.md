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
- Internet access for Edge TTS and ElevenLabs Conversational AI in the HUD version
- An ElevenLabs API key and Conversational AI agent ID to use the HUD voice assistant

Create and activate a virtual environment, then install the shared and HUD dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install mediapipe opencv-contrib-python numpy edge-tts playsound==1.2.2 elevenlabs sounddevice
```

`opencv-contrib-python` provides the `cv2.face` module used by the face-recognition demo. Do not install it alongside `opencv-python` in the same environment; they both provide the `cv2` package.

Create a Conversational AI agent in the [ElevenLabs dashboard](https://elevenlabs.io/app/conversational-ai), configure it to speak Italian, and copy its agent ID. Create an API key with Conversational AI access. Before starting the HUD, set both values in the current PowerShell window:

```powershell
$env:ELEVENLABS_API_KEY = "YOUR_ELEVENLABS_API_KEY"
$env:ELEVENLABS_AGENT_ID = "YOUR_AGENT_ID"
python hand_tracking_HUD/hand_tracking_hud.py
```

Keep the API key private: do not paste it into the Python file or commit it to GitHub. These environment variables apply only to the current PowerShell window.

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

## Run the HUD from VS Code

1. Open the cloned `HAND_TRACKING` project folder in VS Code.
2. Open the Command Palette with **Ctrl+Shift+P**, select **Python: Select Interpreter**, and choose the virtual environment where the project dependencies are installed. For the setup above, this is usually `.venv\Scripts\python.exe`. If you are using an existing environment outside the repository, select its `python.exe` instead.
3. Open **Terminal → New Terminal**. Set the ElevenLabs credentials in that integrated PowerShell terminal:

   ```powershell
   $env:ELEVENLABS_API_KEY = "YOUR_ELEVENLABS_API_KEY"
   $env:ELEVENLABS_AGENT_ID = "YOUR_AGENT_ID"
   ```

4. Open `hand_tracking_HUD\hand_tracking_hud.py` and select **Run Python File**. You can also launch it from the integrated terminal:

   ```powershell
   python .\hand_tracking_HUD\hand_tracking_hud.py
   ```

If PowerShell blocks virtual-environment activation, you can still run the script with the selected interpreter's full path, without activating the environment:

```powershell
& "C:\path\to\your\venv\Scripts\python.exe" ".\hand_tracking_HUD\hand_tracking_hud.py"
```

Keep the integrated terminal open while running the HUD; its environment variables are temporary and must be set again in a new terminal. Do not save API keys in the script, settings, or source control.

## Gesture controls

### Drawing version

- Pinch thumb and index on either hand to draw with that hand.
- Draw a line at least about 90 pixels long, then hold the pinching hand still for about 0.7 seconds to straighten a roughly straight stroke.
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
- Press **V**: start or resume a voice turn with the ElevenLabs agent. The HUD streams microphone audio while listening and plays the agent's spoken reply. Press **V** again to speak after the reply.
- The command menu lists the gestures and actions available in the HUD.
- Pinch thumb and index with one hand: draw with either hand.
- Hold still for about 0.7 seconds at the end of a long, roughly straight line to straighten the stroke.
- Pinch thumb and index with both hands: create a color-inverting rectangle.
- Close one fist: clear the drawing and rectangles.
- Close both fists to toggle the replacement background.
- Press **Esc** to exit.

The hand gestures use landmark heuristics and may need good lighting, a clear view of the hand, and calibration for different orientations.
The voice assistant opens a persistent ElevenLabs Conversational AI session after the first **V** press. Microphone audio is sent only while a voice turn is active; the agent's audio is played through the default output device. Existing HUD greetings and gesture words use Microsoft's Edge TTS service. Internet access and an ElevenLabs plan/API key with access to Conversational AI are required.

## Known limitations

- MediaPipe and OpenCV processing speed depends on the camera, CPU, and requested resolution.
- Requested webcam resolution is not guaranteed; each script prints the actual resolution when available.
- Handedness labels are swapped in the scripts to match the mirrored preview and the requested controls. If controls feel reversed, adjust `SWAP_HANDEDNESS`.
- Face detection is run periodically in the HUD to reduce processing load, so its displayed box can lag slightly.
- Personal photos, model assets, and generated speech files should remain local and are excluded from version control by `.gitignore`.
