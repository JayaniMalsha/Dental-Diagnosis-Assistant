# combines image features and text features using attention to make one final medical prediction
import torch
import torch.nn as nn

class AttentionFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.img_proj = nn.Linear(512, 256)
        self.txt_proj = nn.Linear(768, 256)

        self.attn = nn.MultiheadAttention(
            embed_dim=256, num_heads=4, batch_first=True
        )

        self.shared = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.disease_head = nn.Linear(256, 10)
        self.severity_head = nn.Linear(256, 3)
        self.risk_head = nn.Linear(256, 3)

    def forward(self, img, txt):
        img = self.img_proj(img).unsqueeze(1)
        txt = self.txt_proj(txt).unsqueeze(1)

        tokens = torch.cat([img, txt], dim=1)
        fused, _ = self.attn(tokens, tokens, tokens)
        fused = fused.mean(dim=1)

        fused = self.shared(fused)

        return (
            self.disease_head(fused),
            self.severity_head(fused),
            self.risk_head(fused)
        )
