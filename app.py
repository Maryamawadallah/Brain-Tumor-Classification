import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import matplotlib.pyplot as plt

st.set_page_config(page_title="Brain Tumor MRI Assistant", layout="wide")

# --- Named preprocess functions (must match the notebook's section 1) ---
# The saved ResNet50 models contain Lambda layers that call these by
# name, so they must exist here and be passed as custom_objects on load.
def resnet_preprocess_fn(t):
    return tf.keras.applications.resnet50.preprocess_input(t * 255.0)

def _load_json(_name):
    try:
        with open(_name) as _f:
            return json.load(_f)
    except Exception:
        return None

# --- Class order: loaded from the notebook's class_mapping.json, never hardcoded ---
# The mapping is written by the notebook (section 8) from the label encoding used in
# training. If the file is missing, fall back to the order printed in the §8 test
# report of the last run and warn - do NOT silently assume it.
_class_map = _load_json("class_mapping.json")
if _class_map and _class_map.get("class_names"):
    CLASS_NAMES = [str(n) for n in _class_map["class_names"]]
    CLASS_MAP_FROM_FILE = True
else:
    CLASS_NAMES = ["no_tumor", "pituitary", "glioma", "meningioma"]
    CLASS_MAP_FROM_FILE = False

# --- Calibration + review threshold: fitted on VALIDATION in the notebook ---
_cal = _load_json("calibration.json")
CAL_T = float(_cal.get("temperature", 1.0)) if _cal else 1.0
CAL_FROM_FILE = bool(_cal)
_rev = _load_json("review_threshold.json")
REVIEW_THRESHOLD = float(_rev.get("threshold", 0.95)) if _rev else 0.95
REVIEW_FROM_FILE = bool(_rev)

MODEL_ORDER = ["best_resnet50_tuned.keras", "best_vgg19.keras", "best_resnet50.keras", "best_baseline_cnn.keras"]
_CLASS_CUSTOM_OBJECTS = {"resnet_preprocess_fn": resnet_preprocess_fn}

@st.cache_resource
def load_classification_model():
    # The notebook writes best_model.json (best model by VALIDATION accuracy) next
    # to the .keras files - load that model first. A fixed MODEL_ORDER would load
    # whichever file happens to be first, even if it was not the winner.
    try:
        with open("best_model.json") as _f:
            _best = json.load(_f)
        _file = _best.get("file")
        if _file and os.path.exists(_file):
            return keras.models.load_model(_file, custom_objects=_CLASS_CUSTOM_OBJECTS), _file + " (best by validation: " + str(_best.get("best_model", "")) + ")"
    except Exception:
        pass
    for candidate in MODEL_ORDER:
        if os.path.exists(candidate):
            return keras.models.load_model(candidate, custom_objects=_CLASS_CUSTOM_OBJECTS), candidate
    return None, None

def _apply_temperature(probs, T):
    # Temperature scaling fitted on validation in the notebook (calibration.json).
    # T > 1 softens overconfident scores. Does not change the predicted class.
    logits = np.log(np.clip(probs, 1e-12, 1.0))
    z = logits / float(T)
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)

def preprocess_classification(pil_image):
    # [0, 1] input is correct for every model here: the ResNet50 models contain
    # their own preprocess layer inside the .keras file, and VGG19 / baseline
    # were trained on [0, 1] directly (see notebook §7).
    image = pil_image.convert("RGB").resize((224, 224))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def _find_last_conv_layer_app(model):
    def _walk(m):
        for layer in m.layers:
            yield layer
            if isinstance(layer, keras.Model):
                yield from _walk(layer)
    last = None
    for layer in _walk(model):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last = layer
    return last

def gradcam_app(model, img_array, class_idx):
    layer = _find_last_conv_layer_app(model)
    if layer is None:
        raise ValueError("No Conv2D layer found - Grad-CAM cannot be computed for this model.")
    grad_model = keras.Model(inputs=model.inputs, outputs=[layer.output, model.output])
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, class_idx]
    grads = tape.gradient(loss, conv_outputs)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * pooled, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()
    heatmap = tf.image.resize(heatmap[..., tf.newaxis], [224, 224]).numpy().squeeze()
    cmap = plt.get_cmap("jet")
    coloured = cmap(heatmap)[:, :, :3]
    overlay = np.clip(0.6 * img_array[0] + 0.4 * coloured, 0, 1)
    return overlay

def main():
    st.title("Brain Tumor MRI Assistant")
    st.warning("This is an academic research prototype, not a medical diagnostic device. It must not be used to diagnose, treat, or make decisions about real patients.")
    if not CLASS_MAP_FROM_FILE:
        st.warning("class_mapping.json was not found next to app.py, so the class order below is the fallback order from the last run's §8 report. Check that it matches your run before demonstrating the app.")
    if not REVIEW_FROM_FILE:
        st.warning("review_threshold.json was not found, so the human-review rule below uses the fallback threshold 0.95. Run the notebook's §8 threshold cell to generate the validation-selected threshold.")
    st.write("Upload a brain MRI slice. The app predicts one of glioma / meningioma / pituitary / no_tumor, and shows model scores and a Grad-CAM overlay.")
    uploaded = st.file_uploader("Upload an MRI image", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("No image uploaded yet.")
        return
    if uploaded.size > 10 * 1024 * 1024:
        st.error("File is too large (limit 10 MB). Please upload a smaller image.")
        return
    try:
        pil_image = Image.open(uploaded).convert("RGB")
    except Exception as exc:
        st.error("Could not read this image. Please upload a valid JPG or PNG file. Error: " + str(exc))
        return
    st.image(pil_image, caption="Uploaded MRI slice", width=400)
    model, model_path = load_classification_model()
    if model is None:
        st.error("No classification model file was found. Place one of best_vgg19.keras, best_resnet50.keras, best_resnet50_tuned.keras or best_baseline_cnn.keras next to app.py.")
        return
    st.caption("Model used: " + str(model_path))
    img_array = preprocess_classification(pil_image)
    probs = model.predict(img_array, verbose=0)[0]
    probs_cal = _apply_temperature(probs, CAL_T) if CAL_FROM_FILE else probs
    pred_idx = int(np.argmax(probs))
    if CAL_FROM_FILE:
        st.subheader("Predicted: " + CLASS_NAMES[pred_idx] + " (calibrated score " + format(float(probs_cal[pred_idx]), ".2%") + ", raw model score " + format(float(probs[pred_idx]), ".2%") + ")")
        st.write("The calibrated score is the raw softmax score adjusted by temperature scaling (T = " + format(float(CAL_T), ".2f") + ", fitted on validation data in the notebook). It is a better-calibrated model score, NOT a clinical probability of disease.")
    else:
        st.subheader("Predicted: " + CLASS_NAMES[pred_idx] + " (model score " + format(float(probs[pred_idx]), ".2%") + ")")
        st.write("Model scores are NOT calibrated probabilities of disease. Run the notebook's §8 calibration cell to generate calibration.json.")
    # PATIENT SAFETY: a missed tumour is the most dangerous error. A no_tumor
    # prediction is only auto-cleared when the model is very sure. The threshold
    # below is the VALIDATION-selected threshold from review_threshold.json.
    needs_review = False
    if CLASS_NAMES[pred_idx] == "no_tumor" and float(probs_cal[pred_idx]) < REVIEW_THRESHOLD:
        needs_review = True
        st.error("NEEDS HUMAN REVIEW: the model says no_tumor but is not sure (calibrated score " + format(float(probs_cal[pred_idx]), ".2%") + " < " + format(float(REVIEW_THRESHOLD), ".0%") + "). Do NOT clear this case automatically - a radiologist must review it. A missed tumour is the most dangerous error this app can make.")
    elif CLASS_NAMES[pred_idx] != "no_tumor" and float(probs_cal[pred_idx]) < 0.80:
        needs_review = True
        st.warning("Low-confidence tumour prediction (calibrated score " + format(float(probs_cal[pred_idx]), ".2%") + "). Treat as needing human review. (The 80% cut-off here is a display heuristic, not a threshold tuned on validation.)")
    chart_df = pd.DataFrame({"class": CLASS_NAMES, "score": [float(p) for p in probs_cal]})
    st.bar_chart(chart_df.set_index("class"))
    try:
        overlay = gradcam_app(model, img_array, pred_idx)
        st.subheader("Grad-CAM - where the model looked")
        st.image(overlay, caption="Grad-CAM overlay (red = most influential region)", width=400)
        st.caption("Grad-CAM shows where the model looked, not why a diagnosis is true. It is not proof that the model used medically valid evidence.")
    except Exception as exc:
        st.warning("Grad-CAM could not be computed for this model: " + str(exc))

if __name__ == "__main__":
    main()

