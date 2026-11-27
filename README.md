# Sistem de Recunoaștere Facială și Analiză a Emoțiilor (PyTorch)

Aplicație desktop modulară pentru detecția fețelor, recunoașterea identității și clasificarea în timp real a celor 7 emoții de bază (*Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise*).

## Funcționalități principale
* **Detecție și aliniere facială:** detectează simultan una sau mai multe fețe cu **MTCNN**, le aliniază geometric după poziția ochilor (`224×224`) și oferă opțiunea de egalizare a iluminării (**CLAHE**).
* **Recunoaștere identitate:** extrage vectori faciali normalizați L2 (512 dimensiuni) folosind **FaceNet (`InceptionResnetV1`)** preantrenat și îi compară prin *Cosine Similarity* (prag `0.60`) cu baza de date locală.
* **Clasificare emoții:** folosește o rețea **ResNet-18** antrenată prin *transfer learning* pe setul **FER-2013**, stabilizată pe flux video prin medie mobilă pe ultimele 5 cadre.
* **Interfață grafică (CustomTkinter):** suportă **Webcam**, **Imagine** și **Video**, afișează poza de referință și scorul de similaritate, permite inspectarea mai multor fețe și administrarea live a bazei de date (**Adaugă / Șterge**).

## Structura proiectului

| Fișier / Folder | Rol |
| :--- | :--- |
| `config.py` | Setări globale (căi, etichete emoții, prag similaritate, device CPU/CUDA). |
| `alignment.py` | Detecție multi-față, aliniere afină (MTCNN) și preprocesare CLAHE. |
| `models.py` | Definițiile rețelelor `IdentityResNet` (FaceNet) și `EmotionResNet` (ResNet-18). |
| `inference_engine.py` | Motorul de inferență, netezirea temporală și gestiunea bazei de date (`embeddings.pt`). |
| `train_emotion.py` | Scriptul de antrenare (AdamW + Cross-Entropy) și evaluare pe FER-2013. |
| `app_gui.py` | Interfața grafică principală (punctul de pornire al aplicației). |
| `weights/` | Conține ponderile antrenate ale modelului de emoții (`emotion_resnet18.pth`). |
| `results/` | Graficele de evaluare din antrenare (`training_curves.png`, `confusion_matrix.png`, CSV). |
| `database/` | Fotografiile de referință ale persoanelor înregistrate și cache-ul `embeddings.pt`. |

## Instalare și rulare

Modelul de emoții (`weights/emotion_resnet18.pth`) este deja inclus, deci aplicația poate fi pornită direct fără reantrenare.


# 1. Creează și activează un mediu virtual (Python 3.10 / 3.11)
python -m venv env
env\Scripts\activate        # Windows
# source env/bin/activate   # Linux / macOS

# 2. Instalează dependențele
pip install -r requirements.txt

# 3. Pornește aplicația
python app_gui.py