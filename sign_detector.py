"""
Simple Sign Language Detector (static hand signs, 21 words)
Works with the NEW mediapipe (0.10.31+), no mp.solutions needed.

Install:
    pip install opencv-python mediapipe scikit-learn numpy

Usage:
    python sign_detector.py images    # 1) load training data from images/<Word>/ folders
    python sign_detector.py train     # 2) train the model
    python sign_detector.py run       # 3) live webcam detection   (Q = quit)
    python sign_detector.py upload    # 4) pick an image from your PC and detect the sign
"""

import sys
import os
import csv
import pickle
import urllib.request
from collections import deque, Counter

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------------------------------------------------------------
# The signs/words to recognise. Must match the folder names in images/
# ---------------------------------------------------------------
WORDS = [
    "A", "B", "C", "E", "F", "G", "H", "I", "K", "L", "O",
    "U", "V", "W", "Y",
    "1", "4", "5",
    "I Love You", "Thumbs Up", "Thumbs Down",
]

DATA_FILE = "sign_data.csv"
MODEL_FILE = "sign_model.pkl"
HAND_MODEL = "hand_landmarker.task"
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                  "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
CONF_THRESHOLD = 0.60           # minimum confidence to show a word
SMOOTHING = 10                  # number of recent predictions to vote over (webcam)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


# ---------------------------------------------------------------
# Hand detection helpers
# ---------------------------------------------------------------
def make_detector(min_conf=0.5):
    """Create the MediaPipe hand detector (downloads the model file once)."""
    if not os.path.exists(HAND_MODEL):
        print("Downloading hand model (one time only)...")
        try:
            urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL)
        except Exception as e:
            sys.exit(f"Could not download the hand model: {e}\n"
                     f"Download it manually from:\n{HAND_MODEL_URL}\n"
                     f"and save it as '{HAND_MODEL}' in this folder.")
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=min_conf,
    )
    return vision.HandLandmarker.create_from_options(options)


def extract_features(landmarks):
    """Turn 21 hand landmarks into a 63-number vector that does not
    depend on where the hand is in the frame or how big it is."""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
    pts = pts - pts[0]                      # make wrist the origin
    scale = np.max(np.abs(pts)) or 1.0
    pts = pts / scale                       # normalise size
    return pts.flatten()


def get_hand(frame, detector):
    """Return (features, landmarks) for the first hand found, else (None, None)."""
    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)
    if result.hand_landmarks:
        lms = result.hand_landmarks[0]
        return extract_features(lms), lms
    return None, None


def draw_hand(img, landmarks):
    h, w = img.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, pts[a], pts[b], (255, 255, 255), 2)
    for p in pts:
        cv2.circle(img, p, 4, (0, 0, 255), -1)


def load_model():
    if not os.path.exists(MODEL_FILE):
        sys.exit("No trained model found. Run 'images' and 'train' first.")
    with open(MODEL_FILE, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------
# 1) LOAD TRAINING DATA FROM IMAGES
#    Put images in:  images/<Word>/pic1.jpg, pic2.jpg ...
#    Folder names must match the words in WORDS exactly.
# ---------------------------------------------------------------
def from_images(folder="images"):
    exts = (".jpg", ".jpeg", ".png", ".webp")
    rows, used, skipped = 0, 0, 0
    detector = make_detector(0.5)
    with open(DATA_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        for word in WORDS:
            path = os.path.join(folder, word)
            if not os.path.isdir(path):
                print("Missing folder:", path)
                continue
            count = 0
            for name in os.listdir(path):
                if not name.lower().endswith(exts):
                    continue
                data = np.fromfile(os.path.join(path, name), dtype=np.uint8)
                img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if img is None:
                    skipped += 1
                    continue
                # use the image and its mirror (covers left and right hands)
                for variant in (img, cv2.flip(img, 1)):
                    feats, _ = get_hand(variant, detector)
                    if feats is None:
                        skipped += 1
                        continue
                    # small noise copies so a few images go further
                    for _ in range(10):
                        noisy = feats + np.random.normal(0, 0.02, feats.shape)
                        writer.writerow([word] + noisy.tolist())
                        rows += 1
                    writer.writerow([word] + feats.tolist())
                    rows += 1
                    count += 1
                used += 1
            print(f"{word}: {count} hands found")
    detector.close()
    print(f"Images used: {used}, hands not found/skipped: {skipped}, rows saved: {rows}")
    print("Data saved to", DATA_FILE)


# ---------------------------------------------------------------
# 2) TRAIN
# ---------------------------------------------------------------
def train():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    if not os.path.exists(DATA_FILE):
        sys.exit("No sign_data.csv found. Run 'images' first.")

    X, y = [], []
    with open(DATA_FILE) as f:
        for row in csv.reader(f):
            y.append(row[0])
            X.append([float(v) for v in row[1:]])
    X, y = np.array(X), np.array(y)
    print(f"Loaded {len(X)} samples, {len(set(y))} words")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_tr, y_tr)
    print("Test accuracy: {:.1f}%".format(model.score(X_te, y_te) * 100))

    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)
    print("Model saved to", MODEL_FILE)


# ---------------------------------------------------------------
# 3) LIVE WEBCAM
# ---------------------------------------------------------------
def run():
    model = load_model()
    detector = make_detector(0.6)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Could not open the webcam.")
    recent = deque(maxlen=SMOOTHING)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        feats, lms = get_hand(frame, detector)

        shown = ""
        if feats is not None:
            draw_hand(frame, lms)
            probs = model.predict_proba([feats])[0]
            best = np.argmax(probs)
            recent.append(model.classes_[best] if probs[best] >= CONF_THRESHOLD else None)
            votes = Counter(w for w in recent if w)
            if votes:
                word, n = votes.most_common(1)[0]
                if n >= SMOOTHING // 2:     # stable for enough frames
                    shown = word
        else:
            recent.clear()

        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 70), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, shown or "...", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 3)
        cv2.imshow("Sign Detector - webcam (Q to quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    detector.close()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------
# 4) UPLOAD AN IMAGE FROM YOUR PC
# ---------------------------------------------------------------
def pick_image():
    """Open a file-picker window and return the chosen path (or '')."""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Choose an image of a hand sign",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp"), ("All files", "*.*")])
    root.destroy()
    return path


def read_image(path):
    # np.fromfile works even if the path has spaces or non-English characters
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def detect_in_image(img, model, detector):
    """Return the image with the result drawn on it (also prints it)."""
    # shrink big photos so they use less memory and fit on screen
    h, w = img.shape[:2]
    scale = min(640 / w, 480 / h, 1.0)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    h, w = img.shape[:2]

    feats, lms = get_hand(img, detector)
    if feats is None:
        text, sub = "No hand found", "Try a clearer picture of one hand"
        color = (0, 0, 255)
        print("Result: no hand found")
    else:
        draw_hand(img, lms)
        probs = model.predict_proba([feats])[0]
        order = np.argsort(probs)[::-1][:3]
        text = f"{model.classes_[order[0]]} ({probs[order[0]] * 100:.0f}%)"
        sub = "Also: " + ", ".join(
            f"{model.classes_[i]} {probs[i] * 100:.0f}%" for i in order[1:])
        color = (0, 255, 0) if probs[order[0]] >= CONF_THRESHOLD else (0, 165, 255)
        print("Result:", text, "|", sub)

    # draw the label directly on the picture (no extra images)
    try:
        cv2.rectangle(img, (0, h - 60), (w, h), (0, 0, 0), -1)
        cv2.putText(img, text, (10, h - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(img, sub, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    except cv2.error as e:
        print("Could not draw the label on the picture:", e)
    return img


def upload(path=None):
    model = load_model()
    detector = make_detector(0.5)
    while True:
        path = path or pick_image()
        if not path:
            break
        img = read_image(path)
        if img is None:
            print("Could not read that file as an image:", path)
        else:
            result = detect_in_image(img, model, detector)
            try:
                cv2.imshow("Result  (O = open another image, Q = quit)", result)
                key = cv2.waitKey(0) & 0xFF
                cv2.destroyAllWindows()
            except cv2.error as e:
                print("Could not show the window:", e)
                key = ord("q")
            if key != ord("o"):
                break
        path = None             # ask for a new image on the next loop
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    modes = {"images": from_images, "train": train, "run": run, "upload": upload}
    if len(sys.argv) < 2 or sys.argv[1] not in modes:
        print("Usage: python sign_detector.py [images|train|run|upload]")
        print('Tip:   python sign_detector.py upload "C:\\path\\to\\picture.jpg"')
    elif sys.argv[1] == "upload":
        upload(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        modes[sys.argv[1]]()