# services/predictor.py

from models.image_model.resnet18_model import ImageModel
from models.text_model.text_model import TextModel
from models.fusion_model.fusion_model import FusionModel
from models.utils.utils import generate_heatmap, overlay_heatmap_on_image
from services.nlp_helper import extract_symptom_keywords

from PIL import Image
import torch
import matplotlib.pyplot as plt
import os
from pathlib import Path
import time
import numpy as np

# ------------------- CLASSES -------------------

DISEASE_CLASSES = [
    "Calculus", "Dental Caries", "Gingivitis", "Hypodontia",
    "Malocclusion", "Oral Cancer", "Oral Lichen Planus",
    "Oral Thrush", "Oral Ulcer", "Tooth Discoloration"
]

SEVERITY_CLASSES = ["Mild", "Moderate", "Severe"]
RISK_CLASSES = ["Low", "Medium", "High"]

# ------------------- RECOMMENDATIONS -------------------

RECOMMENDATIONS = {
    "Gingivitis": "Improve oral hygiene and consult a dentist.",
    "Dental Caries": "Dental restoration and sugar reduction advised.",
    "Oral Cancer": "Urgent referral to an oral oncologist."
}

# ------------------- PROGRESSION -------------------

PROGRESSION = {
    "Mild": "May worsen gradually if untreated.",
    "Moderate": "Likely to progress and cause complications.",
    "Severe": "High risk without immediate treatment."
}

STATIC_FOLDER = "static"
os.makedirs(STATIC_FOLDER, exist_ok=True)

# ------------------- SIMPLE DENTAL IMAGE CHECK -------------------

def is_likely_dental_image(img):
    """Heuristic check: dental images usually contain pink/red gum regions"""
    try:
        arr = np.array(img)
        if arr.ndim != 3 or arr.shape[2] != 3:
            return False
        red_mean = arr[:, :, 0].mean()
        green_mean = arr[:, :, 1].mean()
        blue_mean = arr[:, :, 2].mean()
        return red_mean > green_mean * 0.9 and red_mean > blue_mean * 0.9
    except:
        return False

# ------------------- PREDICTOR CLASS -------------------

class DentalPredictor:

    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        self.image_model = ImageModel(device=device)
        self.text_model = TextModel(device=device)
        self.fusion_model = FusionModel(device=device)
        self.static_folder = Path(STATIC_FOLDER)

    def predict(self, text, images):
        perf_times = {}
        keywords = extract_symptom_keywords(text)

        # -------- TEXT EMBEDDING --------
        start_time = time.time()
        try:
            txt_emb = self.text_model.get_embedding(text)
        except:
            return self.invalid_input_response(keywords, perf_times, "Invalid symptom text")
        perf_times['text_embedding_sec'] = time.time() - start_time

        # -------- IMAGE VALIDATION --------
        if len(images) == 0:
            return self.invalid_input_response(keywords, perf_times, "No image uploaded")

        try:
            img = Image.open(images[0]).convert("RGB")
        except:
            return self.invalid_input_response(keywords, perf_times, "Cannot open image")

        if not is_likely_dental_image(img):
            return self.invalid_input_response(keywords, perf_times, "Non-dental image detected")

        # -------- IMAGE EMBEDDINGS --------
        start_time = time.time()
        image_embeddings = []
        img_tensors = []
        for image in images:
            try:
                img_obj = Image.open(image).convert("RGB")
                img_tensor = self.image_model.transform(img_obj).unsqueeze(0)
                emb = self.image_model.get_embedding(img_tensor)
                image_embeddings.append(emb)
                img_tensors.append(img_tensor)
            except:
                continue

        if len(image_embeddings) == 0:
            return self.invalid_input_response(keywords, perf_times, "No valid images after processing")
        img_emb = torch.stack(image_embeddings).mean(dim=0)
        perf_times['image_embedding_sec'] = time.time() - start_time

        # -------- FUSION PREDICTION --------
        start_time = time.time()
        try:
            d_out, s_out, r_out = self.fusion_model.predict(img_emb, txt_emb)
            d_probs = torch.softmax(d_out, dim=1)[0].cpu().numpy() if d_out is not None else []
            s_probs = torch.softmax(s_out, dim=1)[0].cpu().numpy() if s_out is not None else []
            r_probs = torch.softmax(r_out, dim=1)[0].cpu().numpy() if r_out is not None else []
        except:
            return self.invalid_input_response(keywords, perf_times, "Fusion prediction failed")

        if len(d_probs) == 0 or len(s_probs) == 0 or len(r_probs) == 0:
            return self.invalid_input_response(keywords, perf_times, "Prediction returned empty probabilities")

        d_idx = int(d_probs.argmax())
        s_idx = int(s_probs.argmax())
        r_idx = int(r_probs.argmax())
        disease_conf = float(d_probs[d_idx])

        # -------- CONFIDENCE THRESHOLD --------
        if disease_conf < 0.60:
            return self.invalid_input_response(keywords, perf_times, "Low confidence for image/text")

        disease = DISEASE_CLASSES[d_idx]
        severity = SEVERITY_CLASSES[s_idx]
        risk = RISK_CLASSES[r_idx]
        perf_times['fusion_prediction_sec'] = time.time() - start_time

        # -------- HEATMAP GENERATION --------
        heatmap_paths = []
        if len(img_tensors) > 0:
            start_time = time.time()
            for i, img_tensor in enumerate(img_tensors):
                try:
                    cam = generate_heatmap(self.image_model.model, img_tensor, d_idx)
                    overlay = overlay_heatmap_on_image(img_tensor, cam)
                    heatmap_path = self.static_folder / f"heatmap_{i}.png"
                    plt.imsave(heatmap_path, overlay)
                    heatmap_paths.append(str(heatmap_path))
                except:
                    continue
            perf_times['heatmap_generation_sec'] = time.time() - start_time

        # -------- IMAGE/TEXT AGREEMENT --------
        try:
            image_pred_logits = self.image_model.predict(img_tensors[0])
            image_pred = DISEASE_CLASSES[int(image_pred_logits.argmax())]
        except:
            image_pred = disease

        try:
            txt_logits = self.fusion_model.predict_text_only(txt_emb)
            text_pred = DISEASE_CLASSES[int(txt_logits.argmax())]
        except:
            text_pred = disease

        agreement = (image_pred == text_pred == disease)

        # -------- CONFIDENCE --------
        confidence = {
            "disease": dict(zip(DISEASE_CLASSES, d_probs.tolist())),
            "severity": dict(zip(SEVERITY_CLASSES, s_probs.tolist())),
            "risk": dict(zip(RISK_CLASSES, r_probs.tolist()))
        }

        # -------- XAI ENHANCED RECOMMENDATIONS --------
        key_symptoms = ", ".join(keywords) if keywords else "unspecified symptoms"
        recommendations = (
            f"Because the model detected {disease.lower()} "
            f"and symptoms such as {key_symptoms}, "
            f"improving oral hygiene and consulting a dentist is recommended."
            if disease in RECOMMENDATIONS else
            "Please consult a dentist for further evaluation."
        )

        # -------- XAI ENHANCED PROGRESSION --------
        severity_probs = confidence['severity']
        severity_conf = severity_probs.get(severity, 0) * 100 if severity_probs else 0
        progression = (
            f"The predicted severity is {severity} with {severity_conf:.1f}% probability. "
            f"If untreated, {disease.lower()} may progress and cause complications such as periodontitis."
        )

        # -------- MULTIMODAL EXPLAINABLE SUMMARY --------
        confidence_score = disease_conf * 100
        symptom_text = ", ".join(keywords) if keywords else "no specific symptoms detected"
        heatmap_info = "Key visual regions influencing the prediction are highlighted in the heatmap."
        summary = (
            f"The AI model predicts {disease} with {confidence_score:.1f}% confidence. "
            f"{heatmap_info} "
            f"Detected symptom keywords from the patient description include: {symptom_text}. "
            f"The predicted severity is {severity} and risk level is {risk}. "
            f"Image-text prediction agreement: {'Yes' if agreement else 'No'}. "
            f"If untreated, the condition may progress as follows: {progression}."
        )


        return {
            "disease": disease,
            "severity": severity,
            "risk": risk,
            "confidence": confidence,
            "heatmap_paths": heatmap_paths,
            "keywords": keywords,
            "agreement": agreement,
            "summary": summary,
            "recommendations": recommendations,
            "progression": progression,
            "perf_times": perf_times
        }

    # -------- INVALID INPUT RESPONSE --------
    def invalid_input_response(self, keywords, perf_times, reason="Invalid input"):
        return {
            "disease": "Invalid input",
            "severity": "N/A",
            "risk": "N/A",
            "confidence": {},
            "heatmap_paths": [],
            "keywords": keywords,
            "agreement": False,
            "summary": f"Your image or symptom text does not match dental conditions. ({reason})",
            "recommendations": "Please upload a valid intraoral image and provide symptom details.",
            "progression": "N/A",
            "perf_times": perf_times
        }