"""Gradio web UI for the Sign Language Detector (used on Hugging Face Spaces)."""
import threading

import cv2
import gradio as gr
import numpy as np

import sign_detector as sd

model = sd.load_model()
detector = sd.make_detector(0.5)
lock = threading.Lock()


def predict_sign(rgb_img):
    """Detect hand landmarks and return annotated image + top-3 class probabilities."""
    if rgb_img is None:
        return None, {}

    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    scale = min(640 / w, 480 / h, 1.0)
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)))

    with lock:
        feats, lms = sd.get_hand(bgr, detector)

    if feats is None:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), {"No hand detected": 1.0}

    annotated = bgr.copy()
    sd.draw_hand(annotated, lms)
    probs = model.predict_proba([feats])[0]
    order = np.argsort(probs)[::-1][:3]
    top_preds = {str(model.classes_[i]): float(probs[i]) for i in order}

    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), top_preds


demo = gr.Interface(
    fn=predict_sign,
    inputs=gr.Image(sources=["webcam", "upload"], type="numpy", label="Webcam or Upload Image"),
    outputs=[
        gr.Image(type="numpy", label="Detected Hand Landmarks"),
        gr.Label(num_top_classes=3, label="Predicted Sign"),
    ],
    title="Sign Language Detector",
    description=f"Recognises {len(sd.WORDS)} static hand signs: {', '.join(sd.WORDS)}",
)

if __name__ == "__main__":
    demo.launch()
