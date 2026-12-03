import time
from pathlib import Path

import cv2
from deepface import DeepFace

# --- Configuration ---
CAMERA_INDEX = 0  # Try 1 if your webcam does not open
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
ANALYZE_EVERY_N_FRAMES = 5  # Analyze emotion every N frames for performance
MIN_FACE_SIZE = (60, 60)
FONT = cv2.FONT_HERSHEY_SIMPLEX

EMOTION_COLORS = {
    "angry": (0, 0, 255),
    "disgust": (0, 140, 0),
    "fear": (255, 0, 255),
    "happy": (0, 255, 255),
    "sad": (255, 0, 0),
    "surprise": (0, 165, 255),
    "neutral": (200, 200, 200),
}


def clamp(value, low, high):
    return max(low, min(high, value))


def analyze_face(face_bgr):
    """Return (dominant_emotion, scores) or (None, None) on failure."""
    try:
        # DeepFace expects RGB.
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        results = DeepFace.analyze(
            img_path=face_rgb,
            actions=["emotion"],
            enforce_detection=False,
            detector_backend="skip",  # We already detected face with OpenCV.
            silent=True,
        )
        if isinstance(results, list):
            result = results[0] if results else None
        else:
            result = results
        if not result:
            return None, None
        emotion = result.get("dominant_emotion")
        scores = result.get("emotion", {})
        return emotion, scores
    except Exception:
        return None, None


def draw_label(frame, x, y, w, h, emotion, scores):
    color = EMOTION_COLORS.get(emotion, (0, 255, 0))
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    label = emotion if emotion else "detecting..."
    if emotion and scores:
        confidence = scores.get(emotion, 0)
        label = f"{emotion} {confidence:.0f}%"

    # Background for text readability.
    (text_w, text_h), baseline = cv2.getTextSize(label, FONT, 0.7, 2)
    text_y = y - 10 if y - 10 > text_h else y + h + text_h + 10
    cv2.rectangle(
        frame,
        (x, text_y - text_h - baseline),
        (x + text_w + 4, text_y + baseline),
        (0, 0, 0),
        -1,
    )
    cv2.putText(frame, label, (x + 2, text_y - 2), FONT, 0.7, color, 2, cv2.LINE_AA)


def main():
    captures_dir = Path(__file__).resolve().parent / "captures"
    captures_dir.mkdir(exist_ok=True)

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(str(cascade_path))
    if face_cascade.empty():
        raise RuntimeError(f"Failed to load face cascade: {cascade_path}")

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print(
            f"Error: Could not open camera index {CAMERA_INDEX}. "
            "Try changing CAMERA_INDEX in main.py."
        )
        return

    print("Camera opened. Press 'q' to quit, 's' to save a frame.")
    frame_count = 0
    last_emotions = {}  # face_key -> (emotion, scores)
    fps_time = time.time()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Warning: Failed to read frame from camera.")
                break

            frame_count += 1
            now = time.time()
            dt = now - fps_time
            if dt >= 1.0:
                fps = frame_count / dt if dt > 0 else 0.0
                frame_count = 0
                fps_time = now

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=MIN_FACE_SIZE,
                flags=cv2.CASCADE_SCALE_IMAGE,
            )

            current_keys = set()
            for (x, y, w, h) in faces:
                # Add padding for better emotion analysis.
                pad = int(0.15 * w)
                x1 = clamp(x - pad, 0, frame.shape[1])
                y1 = clamp(y - pad, 0, frame.shape[0])
                x2 = clamp(x + w + pad, 0, frame.shape[1])
                y2 = clamp(y + h + pad, 0, frame.shape[0])
                face_roi = frame[y1:y2, x1:x2]

                # Simple key based on coarse location to reuse recent result.
                key = (round(x / 50), round(y / 50), round(w / 50), round(h / 50))
                current_keys.add(key)

                if frame_count % ANALYZE_EVERY_N_FRAMES == 0 or key not in last_emotions:
                    emotion, scores = analyze_face(face_roi)
                    if emotion:
                        last_emotions[key] = (emotion, scores)

                emotion, scores = last_emotions.get(key, (None, None))
                draw_label(frame, x, y, w, h, emotion, scores)

            # Drop stale cached faces.
            for k in list(last_emotions.keys()):
                if k not in current_keys:
                    del last_emotions[k]

            cv2.putText(
                frame,
                f"Faces: {len(faces)}  FPS: {fps:.1f}  [Q] quit  [S] save",
                (10, 30),
                FONT,
                0.7,
                (50, 255, 50),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Face Emotion Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                out_path = captures_dir / f"capture_{int(time.time())}.jpg"
                cv2.imwrite(str(out_path), frame)
                print(f"Saved: {out_path}")

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
