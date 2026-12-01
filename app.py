"""
Web app for the Sign Language Detector.

Put this file in the SAME folder as sign_detector.py, and put index.html
inside a folder called "templates" (see the folder layout in the README note).

Install:   pip install flask
Run:       python app.py
Open:      http://127.0.0.1:5000
"""
import threading

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

import sign_detector as sd     # re-uses your existing model + hand detection

app = Flask(__name__)

model = sd.load_model()                 # needs sign_model.pkl (run 'images' + 'train' first)
detector = sd.make_detector(0.5)
lock = threading.Lock()                 # the MediaPipe detector is not thread-safe


def predict(img):
    """Return a JSON-friendly dict for one BGR image."""
    h, w = img.shape[:2]
    scale = min(640 / w, 480 / h, 1.0)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))

    with lock:
        feats, lms = sd.get_hand(img, detector)
    if feats is None:
        return {"found": False}

    probs = model.predict_proba([feats])[0]
    order = np.argsort(probs)[::-1][:3]
    return {
        "found": True,
        "word": str(model.classes_[order[0]]),
        "confidence": float(probs[order[0]]),
        "confident": bool(probs[order[0]] >= sd.CONF_THRESHOLD),
        "top": [{"word": str(model.classes_[i]), "p": float(probs[i])} for i in order],
        "landmarks": [[float(lm.x), float(lm.y)] for lm in lms],
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/config")
def config():
    return jsonify(words=sd.WORDS, connections=sd.HAND_CONNECTIONS)


@app.route("/predict", methods=["POST"])
def predict_route():
    file = request.files.get("image")
    if file is None:
        return jsonify(error="No image received"), 400
    data = np.frombuffer(file.read(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(error="That file is not a readable image"), 400
    return jsonify(predict(img))


if __name__ == "__main__":
    app.run(debug=False, threaded=True)
