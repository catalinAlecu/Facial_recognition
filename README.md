# Facial Recognition and Emotion Analysis System (PyTorch)

A modular Computer Vision system built in **Python** and **PyTorch** for multi-face detection, geometric alignment, biometric identity verification/recognition, and real-time classification of the 7 basic emotions (*Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral*).

The project supports **two execution modes**:
- **Standalone CLI Mode (No Database):** stateless emotion analysis and 1-to-1 or portrait-vs-group identity verification (`run_algorithm.py`).
- **Desktop Application (CustomTkinter):** real-time inference on **Webcam**, **Image**, and **Video** streams with local identity database management (`app_gui.py`).

---

## Key Features

- **Multi-Face Detection & Alignment (`alignment.py`):** detects one or multiple faces simultaneously using **MTCNN** (5 facial landmarks), applies eye-based affine alignment (`224×224`), and supports optional adaptive illumination equalization (**CLAHE** in CIE LAB color space).
- **Biometric Identity Recognition (`IdentityResNet`):** extracts L2-normalized 512-dimensional embeddings using **FaceNet (`InceptionResnetV1`)** pretrained on VGGFace2 and compares faces via *Cosine Similarity* (threshold `0.60`).
- **Emotion Classification (`EmotionResNet`):** fine-tuned **ResNet-18** (*Transfer Learning* with Dropout `0.4` and a 7-class linear head) trained on **FER-2013**, with optional 5-frame temporal moving-average smoothing for video streams.
- **Desktop GUI (`app_gui.py`):** supports **Webcam**, **Image**, and **Video** inputs, displays matched reference photos and similarity scores, allows inspecting multiple faces in a frame, and provides live database management (**Add / Delete**).

---

## Model Training & Experimental Results (FER-2013)

The emotion classifier (`EmotionResNet`) was fine-tuned in **Google Colab** on an **NVIDIA Tesla T4 GPU (16 GB VRAM, CUDA)** for **20 epochs** (`batch size = 64`, `Cross-Entropy Loss`, `AdamW` optimizer, `CosineAnnealingLR` schedule, with online horizontal flip and `±10°` rotation augmentations). The best checkpoint was saved automatically at **Epoch 16** (`68.45%` validation accuracy).

Evaluated on the held-out **FER-2013 Test set (7,178 images)**, the model exceeds the `~65%` average human baseline reported in the literature:

| Metric (FER-2013 Test Set, N = 7,178) | Result |
| :--- | :---: |
| **Overall Test Accuracy** | **69.04%** (4,956 / 7,178 correct) |
| **Weighted F1-Score** | **69.05%** |
| **Macro F1-Score** | **68.36%** |
| **Best Validation Accuracy (Epoch 16)** | **68.45%** |
| **Top-Performing Classes (F1)** | Happy (**87.35%**), Surprise (**80.79%**), Disgust (**72.54%**, Precision 85.37%) |

### Training Curves & Confusion Matrix

![Training Curves](results/training_curves.png)
![Confusion Matrix](results/confusion_matrix.png)

---

## Project Structure

| File / Directory | Role |
| :--- | :--- |
| `config.py` | Global settings (paths, 7 emotion labels, similarity threshold `0.60`, CPU/CUDA device). |
| `alignment.py` | Multi-face detection with MTCNN, optional CIE LAB CLAHE, and eye-based affine alignment. |
| `models.py` | PyTorch definitions of `IdentityResNet` (FaceNet VGGFace2) and `EmotionResNet` (ResNet-18). |
| `train_emotion.py` | Training (`AdamW` + `CosineAnnealingLR`) and evaluation pipeline on FER-2013. |
| `run_algorithm.py` | Standalone CLI runner (no database): emotion analysis and 1-to-1 / group verification. |
| `inference_engine.py` | Inference engine for the desktop app, temporal smoothing, and `embeddings.pt` management. |
| `app_gui.py` / `main.py` | CustomTkinter desktop interface and application entry point. |
| `weights/` | Pre-trained emotion classifier checkpoint (`emotion_resnet18.pth`). |
| `results/` | Evaluation plots (`training_curves.png`, `confusion_matrix.png`) and `training_history.csv`. |
| `database/` | Reference images and `embeddings.pt` cache (used only in Desktop GUI mode). |

---

## Installation & Usage

The trained emotion weights (`weights/emotion_resnet18.pth`) are included, so the project can be run immediately without retraining.

### 1. Environment Setup (Python 3.10 / 3.11)

```bash
python -m venv env
env\Scripts\activate        # Windows
# source env/bin/activate   # Linux / macOS

pip install -r requirements.txt
```

### 2. Standalone CLI Mode (Without Database)

```bash
# Detect all faces and classify emotions (single person or group photo)
python run_algorithm.py --mode emotion --image test_face.jpg
python run_algorithm.py --mode emotion --image group.jpg --save group_emotions.jpg

# Identity verification without database (1-to-1 or portrait vs. group photo)
python run_algorithm.py --mode verify --image1 personA_1.jpg --image2 personA_2.jpg
python run_algorithm.py --mode verify --image1 portrait.jpg --image2 group.jpg --save group_verify.jpg

# Optional flags: --clahe (lighting correction) | --save <file> (export annotated image)
```

### 3. Desktop Application Mode (GUI)

```bash
python app_gui.py
```

### 4. Optional Retraining on FER-2013

```bash
python train_emotion.py --data /path/to/fer2013 --epochs 20 --batch-size 64
```
