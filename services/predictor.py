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
import time  # PERF MONITOR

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

# ------------------- PREDICTOR CLASS -------------------

class DentalPredictor:

    def __init__(self, device="cpu"):
        self.device = torch.device(device)

        self.image_model = ImageModel(device=device)
        self.text_model = TextModel(device=device)
        self.fusion_model = FusionModel(device=device)

        self.static_folder = Path(STATIC_FOLDER)

    def predict(self, text, images):
        perf_times = {}  # PERF MONITOR: store step timings

        # ---------------- TEXT EMBEDDING ----------------
        start_time = time.time()  # PERF MONITOR
        txt_emb = self.text_model.get_embedding(text)
        perf_times['text_embedding_sec'] = time.time() - start_time  # PERF MONITOR

        # ---------------- IMAGE EMBEDDINGS ----------------
        start_time = time.time()  # PERF MONITOR
        image_embeddings = []
        img_tensors = []

        for image in images:
            img = Image.open(image).convert("RGB")
            img_tensor = self.image_model.transform(img).unsqueeze(0)
            emb = self.image_model.get_embedding(img_tensor)
            image_embeddings.append(emb)
            img_tensors.append(img_tensor)

        img_emb = torch.stack(image_embeddings).mean(dim=0)
        perf_times['image_embedding_sec'] = time.time() - start_time  # PERF MONITOR

        # ---------------- FUSION PREDICTION ----------------
        start_time = time.time()  # PERF MONITOR
        d_out, s_out, r_out = self.fusion_model.predict(img_emb, txt_emb)

        d_probs = torch.softmax(d_out, dim=1)[0].cpu().numpy()
        s_probs = torch.softmax(s_out, dim=1)[0].cpu().numpy()
        r_probs = torch.softmax(r_out, dim=1)[0].cpu().numpy()

        d_idx = int(d_probs.argmax())
        s_idx = int(s_probs.argmax())
        r_idx = int(r_probs.argmax())

        disease = DISEASE_CLASSES[d_idx]
        severity = SEVERITY_CLASSES[s_idx]
        risk = RISK_CLASSES[r_idx]
        perf_times['fusion_prediction_sec'] = time.time() - start_time  # PERF MONITOR

        # ---------------- HEATMAP GENERATION ----------------
        start_time = time.time()  # PERF MONITOR
        heatmap_paths = []

        for i, img_tensor in enumerate(img_tensors):
            cam = generate_heatmap(self.image_model.model, img_tensor, d_idx)
            overlay = overlay_heatmap_on_image(img_tensor, cam)
            heatmap_path = self.static_folder / f"heatmap_{i}.png"
            plt.imsave(heatmap_path, overlay)
            heatmap_paths.append(str(heatmap_path))

        perf_times['heatmap_generation_sec'] = time.time() - start_time  # PERF MONITOR

        # ---------------- SYMPTOM KEYWORDS ----------------
        start_time = time.time()  # PERF MONITOR
        keywords = extract_symptom_keywords(text)
        perf_times['keyword_extraction_sec'] = time.time() - start_time  # PERF MONITOR

        # ---------------- IMAGE-ONLY CHECK ----------------
        image_pred_logits = self.image_model.predict(img_tensors[0])
        image_pred = DISEASE_CLASSES[int(image_pred_logits.argmax())]

        # ---------------- TEXT-ONLY CHECK ----------------
        try:
            txt_logits = self.fusion_model.predict_text_only(txt_emb)
            text_pred = DISEASE_CLASSES[int(txt_logits.argmax())]
        except:
            text_pred = disease

        agreement = (image_pred == text_pred == disease)

        # ---------------- CONFIDENCE ----------------
        confidence = {
            "disease": dict(zip(DISEASE_CLASSES, d_probs.tolist())),
            "severity": dict(zip(SEVERITY_CLASSES, s_probs.tolist())),
            "risk": dict(zip(RISK_CLASSES, r_probs.tolist()))
        }

        # ---------------- RECOMMENDATIONS ----------------
        recommendations = RECOMMENDATIONS.get(disease, "Consult a dentist.")

        # ---------------- PROGRESSION ----------------
        progression = PROGRESSION.get(severity, "Unknown progression.")

        # ---------------- SUMMARY ----------------
        confidence_score = d_probs[d_idx] * 100

        summary = (
            f"The patient likely has {disease} (confidence {confidence_score:.1f}%) "
            f"based on the intraoral image and reported symptoms. "
            f"Likely progression if untreated: {progression}. "
            f"Image-text prediction agreement: {'Yes' if agreement else 'No'}."
        )

        # ---------------- RETURN ----------------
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
            "perf_times": perf_times  # PERF MONITOR: returns step-wise inference times
        }