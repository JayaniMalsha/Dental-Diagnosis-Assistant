# models/image_model/resnet18_model.py
import torch
from torchvision import models, transforms
from pathlib import Path
import copy
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DISEASE_CLASSES = [
    "Calculus", "Dental Caries", "Gingivitis", "Hypodontia",
    "Malocclusion", "Oral Cancer", "Oral Lichen Planus",
    "Oral Thrush", "Oral Ulcer", "Tooth Discoloration"
]

class ImageModel:
    def __init__(self, model_path=None, device="cpu"):
        self.device = torch.device(device)

        # Load ResNet18
        self.model = models.resnet18(weights=None)
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, len(DISEASE_CLASSES))
        if model_path is None:
            model_path = BASE_DIR / "Resnet18_best_model.pth"
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

        # Embedding extractor (without final fc)
        self.emb_model = copy.deepcopy(self.model)
        self.emb_model.fc = torch.nn.Identity()
        self.emb_model.eval()

        # Image transform
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def get_embedding(self, img_tensor):
        """Return 512-d embedding vector from ResNet18 (without fc)."""
        with torch.no_grad():
            return self.emb_model(img_tensor)

    def predict(self, img_tensor):
        """Return softmax probabilities for disease classes."""
        with torch.no_grad():
            logits = self.model(img_tensor)
            probs = torch.softmax(logits, dim=1)
        return probs

    def generate_heatmap(self, img_tensor, class_idx):
        """Generate Grad-CAM heatmap for a given class index."""
        activations, gradients = [], []

        def f_hook(_, __, output): activations.append(output)
        def b_hook(_, grad_in, grad_out): gradients.append(grad_out[0])

        h1 = self.model.layer4.register_forward_hook(f_hook)
        h2 = self.model.layer4.register_full_backward_hook(b_hook)

        self.model.zero_grad()
        out = self.model(img_tensor)
        out[0, class_idx].backward()

        acts = activations[0][0].detach().numpy()
        grads = gradients[0][0].detach().numpy()
        weights = grads.mean(axis=(1,2))
        cam = np.maximum(np.sum(weights[:, None, None] * acts, axis=0), 0)
        cam /= cam.max() + 1e-8

        h1.remove()
        h2.remove()

        # Resize to 224x224
        return cv2.resize(cam, (224, 224))

    def overlay_heatmap(self, img_tensor, cam):
        """Overlay heatmap on original image."""
        img_np = img_tensor[0].permute(1,2,0).numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() + 1e-8)
        heatmap = cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET)
        heatmap = heatmap[:, :, ::-1] / 255.0
        overlay = np.clip(0.6*img_np + 0.4*heatmap, 0, 1)
        return overlay