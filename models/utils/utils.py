# models/utils.py

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

# ------------------- IMAGE TRANSFORMS -------------------
img_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def preprocess_image(image: Image.Image):
    """
    Convert PIL image to normalized tensor for model input.
    """
    return img_tf(image).unsqueeze(0)


# ------------------- GRAD-CAM / HEATMAP -------------------
def generate_heatmap(model, img_tensor: torch.Tensor, class_idx: int):
    """
    Generate Grad-CAM heatmap for a given image tensor and class index.
    """
    activations, gradients = [], []

    # Forward hook to get feature maps
    def f_hook(_, __, output): 
        activations.append(output)
    
    def b_hook(_, grad_in, grad_out): 
        gradients.append(grad_out[0])

    # Register hooks on the last convolutional layer
    h1 = model.layer4.register_forward_hook(f_hook)
    h2 = model.layer4.register_full_backward_hook(b_hook)
   
    # Zero gradients and forward pass
    model.zero_grad()
    out = model(img_tensor)
    # Backpropagate for the predicted class
    out[0, class_idx].backward()

    # Get stored activations and gradients
    acts = activations[0][0].detach().numpy()
    grads = gradients[0][0].detach().numpy()

    # Compute channel-wise weights
    weights = grads.mean(axis=(1, 2))
    # Weighted sum of feature maps
    cam = np.maximum(np.sum(weights[:, None, None] * acts, axis=0), 0)
    cam /= cam.max() + 1e-8  # Normalize

    # Remove hooks
    h1.remove()
    h2.remove()

    # Resize to 224x224 for overlay
    return cv2.resize(cam, (224, 224))


def overlay_heatmap_on_image(img_tensor: torch.Tensor, cam: np.ndarray, alpha=0.4):
    """
    Overlay Grad-CAM heatmap on the original image.
    Returns a NumPy array suitable for saving with plt.imsave().
    """
    img_np = img_tensor[0].permute(1,2,0).numpy()
    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)

    heatmap = cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET)
    heatmap = heatmap[:, :, ::-1] / 255.0  # Convert BGR to RGB

    overlay = np.clip((1-alpha)*img_np + alpha*heatmap, 0, 1)
    return overlay