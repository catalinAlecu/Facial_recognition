import os
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FOLDER = os.path.join(BASE_DIR, "database")
EMBEDDINGS_FILE = os.path.join(DB_FOLDER, "embeddings.pt")
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
EMOTION_WEIGHTS_PATH = os.path.join(WEIGHTS_DIR, "emotion_resnet18.pth")

os.makedirs(DB_FOLDER, exist_ok=True)
os.makedirs(WEIGHTS_DIR, exist_ok=True)

EMOTION_LABELS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
]

EMOTION_IMG_SIZE = 224         
IDENTITY_IMG_SIZE = 160        
IDENTITY_SIM_THRESHOLD = 0.60  
SMOOTHING_WINDOW = 5          
DROPOUT_RATE = 0.4             