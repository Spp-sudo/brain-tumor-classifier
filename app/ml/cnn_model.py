"""A small CNN built and trained from scratch (no pre-trained weights).

Used by train_cnn.py for training and by the web app for inference.
"""
import json

import torch
import torch.nn as nn
from torchvision import transforms

IMG_SIZE = 160


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class BrainCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
            conv_block(256, 256),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


# Preprocessing used for validation, testing and the app
eval_transform = transforms.Compose([
    transforms.Grayscale(1),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])


def load_model(weights="cnn_model.pt", labels_path="labels.json", device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    with open(labels_path) as f:
        labels = json.load(f)
    model = BrainCNN(len(labels))
    model.load_state_dict(torch.load(weights, map_location=device))
    model.to(device).eval()
    return model, labels, device


@torch.no_grad()
def predict(model, labels, device, pil_image):
    """Returns (top_label, confidence, {label: score}) for one PIL image."""
    x = eval_transform(pil_image).unsqueeze(0).to(device)
    probs = torch.softmax(model(x), dim=1)[0].cpu().tolist()
    scores = dict(zip(labels, probs))
    top = max(scores, key=scores.get)
    return top, scores[top], scores
