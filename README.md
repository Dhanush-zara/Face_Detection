# Face Emotion Detection

Real-time face emotion detection using your webcam, OpenCV, and DeepFace.

## Setup

1. Install Python 3.10+ (recommended).
2. Open PowerShell in this folder:

   ```powershell
   cd "D:\face dectetion"
   py -m pip install -r requirements.txt
   ```

   > First run of DeepFace may download emotion model weights automatically.

## Run

```powershell
cd "D:\face dectetion"
py main.py
```

## Controls

- **Q** - Quit
- **S** - Save current frame to `captures/`

## Notes

- Emotions detected: angry, disgust, fear, happy, sad, surprise, neutral.
- For better performance, the app analyzes emotion every few frames.
- If your camera does not open, try changing `CAMERA_INDEX` in `main.py` from `0` to `1`.
