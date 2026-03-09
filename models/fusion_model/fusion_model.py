# models/fusion_model/fusion_model.py
import torch
from pathlib import Path
from models.utils.fusion_model import AttentionFusion

BASE_DIR = Path(__file__).resolve().parent
FUSION_MODEL_PATH = BASE_DIR / "multimodal_fusion_model_18.pth"

class FusionModel:
    def __init__(self, device="cpu"):
        """
        Initialize the Fusion model and load pretrained weights.
        """
        self.device = torch.device(device)
        self.model = AttentionFusion()
        self.model.load_state_dict(torch.load(FUSION_MODEL_PATH, map_location=self.device))
        self.model.eval()
        self.model.to(self.device)

    def predict(self, img_emb, txt_emb):
        """
        Perform multimodal fusion prediction.

        Args:
            img_emb (torch.Tensor): Image embedding tensor [1, 512]
            txt_emb (torch.Tensor): Text embedding tensor [1, 768]

        Returns:
            tuple: (disease_logits, severity_logits, risk_logits)
        """
        img_emb = img_emb.to(self.device)
        txt_emb = txt_emb.to(self.device)

        with torch.no_grad():
            d_out, s_out, r_out = self.model(img_emb, txt_emb)
        return d_out, s_out, r_out

    def predict_text_only(self, txt_emb):
        """
        Optional: Predict using only text embedding if your model supports it.
        """
        txt_emb = txt_emb.to(self.device)
        with torch.no_grad():
            try:
                logits = self.model.text_head(txt_emb)
                return logits
            except AttributeError:
                raise NotImplementedError("Text-only prediction not implemented in this model.")