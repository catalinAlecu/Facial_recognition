import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from facenet_pytorch import InceptionResnetV1
import config


class EmotionResNet(nn.Module):
    """
    Backbone ResNet-18 -> Global Average Pooling (vector 512D)
    -> Dropout(p=0.4) -> FC (7 clase de emoții).
    """

    def __init__(self, num_classes=len(config.EMOTION_LABELS), pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)

        # Păstrăm totul până la Global Average Pooling (output: 512 dimensiuni)
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        self.classifier = nn.Sequential(
            nn.Dropout(p=config.DROPOUT_RATE),
            nn.Linear(512, num_classes),
        )

    def extract_embedding(self, x):
        feat = self.feature_extractor(x)
        return torch.flatten(feat, 1)  # (batch, 512)

    def forward(self, x):
        emb = self.extract_embedding(x)
        return self.classifier(emb)    # Logits (batch, 7)


class IdentityResNet(nn.Module):
    """
    Backbone ResNet preantrenat pe VGGFace2 (FaceNet) care scoate
    embedding-uri de 512 dimensiuni normalizate L2.
    """

    def __init__(self):
        super().__init__()
        self.backbone = InceptionResnetV1(pretrained="vggface2").eval()

    @torch.no_grad()
    def forward(self, x):
        emb = self.backbone(x)
        return F.normalize(emb, p=2, dim=1)  # Normalizare L2 (norma = 1.0)


# Transformări de preprocesare pentru inferență
emotion_inference_transform = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.Resize((config.EMOTION_IMG_SIZE, config.EMOTION_IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

identity_inference_transform = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.Resize((config.IDENTITY_IMG_SIZE, config.IDENTITY_IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ]
)


def load_emotion_model(weights_path=config.EMOTION_WEIGHTS_PATH, device=config.DEVICE):
    """Încarcă ponderile antrenate (.pth) pentru emoții."""
    model = EmotionResNet(pretrained=False).to(device)
    is_trained = False
    try:
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        is_trained = True
    except FileNotFoundError:
        print(
            f"[INFO] Nu s-a găsit {weights_path}. "
            "Modelul de emoții este neantrenat până rulăm pasul de antrenare."
        )
    model.eval()
    return model, is_trained


# --- Test rapid pentru dimensiuni și normalizare ---
if __name__ == "__main__":
    print(f"Testare modele pe device: {config.DEVICE}")

    # Simulăm o față aliniată (224x224 RGB) venită din alignment.py
    dummy_face = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

    # 1. Test ramura de emoții
    emo_model, is_trained = load_emotion_model()
    emo_tensor = emotion_inference_transform(dummy_face).unsqueeze(0).to(config.DEVICE)
    with torch.no_grad():
        emo_emb = emo_model.extract_embedding(emo_tensor)
        emo_logits = emo_model(emo_tensor)
        emo_probs = F.softmax(emo_logits, dim=1)

    print(
        f"[EmotionResNet]  Embedding: {tuple(emo_emb.shape)} | "
        f"Probs: {tuple(emo_probs.shape)} | Suma prob: {emo_probs.sum().item():.4f} | "
        f"Antrenat: {is_trained}"
    )

    # 2. Test ramura de identitate
    id_model = IdentityResNet().to(config.DEVICE)
    id_tensor = identity_inference_transform(dummy_face).unsqueeze(0).to(config.DEVICE)
    id_emb = id_model(id_tensor)
    norm_val = torch.linalg.norm(id_emb, dim=1).item()

    print(
        f"[IdentityResNet] Embedding: {tuple(id_emb.shape)} | "
        f"Norma L2: {norm_val:.4f}"
    )