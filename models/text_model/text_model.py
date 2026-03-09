# models/text_model/text_model.py

import torch
from transformers import BertTokenizer, BertModel
from pathlib import Path


class TextModel:

    def __init__(self, device="cpu"):

        self.device = torch.device(device)

        # Correct path to the folder containing BERT files
        BASE_DIR = Path(__file__).resolve().parent

        self.tokenizer = BertTokenizer.from_pretrained(str(BASE_DIR))
        self.model = BertModel.from_pretrained(str(BASE_DIR))

        self.model.to(self.device)
        self.model.eval()

    def get_embedding(self, text):

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        return outputs.last_hidden_state[:, 0, :]