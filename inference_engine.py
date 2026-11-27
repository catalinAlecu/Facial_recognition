import os
from collections import deque
import cv2
import numpy as np
import torch
import torch.nn.functional as F

import config
from alignment import FaceDetectorAligner
from models import (
    IdentityResNet,
    emotion_inference_transform,
    identity_inference_transform,
    load_emotion_model,
)


class EmotionSmoother:
    """
    Păstrează o medie mobilă (Moving Average) pe ultimele 5 cadre
    pentru fiecare față vizibilă, ca predicția emoției să nu pâlpâie.
    """

    def __init__(self, window_size=config.SMOOTHING_WINDOW, max_dist=120.0):
        self.window_size = window_size
        self.max_dist = max_dist
        # Listă de track-uri active: [{"center": (cx, cy), "history": deque}]
        self.tracks = []

    def reset(self):
        self.tracks.clear()

    def update(self, centers, probs_list):
        """
        Asociază fiecare față curentă cu cel mai apropiat centru din cadrul anterior
        și întoarce vectorii de probabilități mediați.
        """
        new_tracks = []
        used_indices = set()
        smoothed_outputs = []

        for center, probs in zip(centers, probs_list):
            best_idx = -1
            best_dist = self.max_dist

            for idx, track in enumerate(self.tracks):
                if idx in used_indices:
                    continue
                dist = np.hypot(center[0] - track["center"][0], center[1] - track["center"][1])
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            if best_idx != -1:
                used_indices.add(best_idx)
                history = self.tracks[best_idx]["history"]
            else:
                history = deque(maxlen=self.window_size)

            history.append(probs)
            new_tracks.append({"center": center, "history": history})
            smoothed_outputs.append(np.mean(history, axis=0))

        self.tracks = new_tracks
        return smoothed_outputs


class FaceRecognitionEngine:
    """
    Motorul principal de recunoaștere:
    - gestionează baza de date locală (poze + embedding-uri normalizate L2);
    - execută detecția, alinierea, recunoașterea identității și clasificarea emoțiilor.
    """

    def __init__(self, apply_clahe=False):
        self.device = config.DEVICE
        self.detector = FaceDetectorAligner(device=self.device, apply_clahe=apply_clahe)
        self.identity_model = IdentityResNet().to(self.device)
        self.emotion_model, self.emotion_trained = load_emotion_model(device=self.device)
        self.smoother = EmotionSmoother(window_size=config.SMOOTHING_WINDOW)

        # Dicționare pentru baza de date: {nume: tensor(512,)} și {nume: cale_poza}
        self.db_embeddings = {}
        self.db_image_paths = {}
        self.sync_database()

    # -------------------------------------------------------------------------
    # Metode pentru Baza de Date (Cerințele 2 și 3)
    # -------------------------------------------------------------------------
    def _extract_identity_embedding(self, aligned_face_rgb):
        """Extrage vectorul 512D normalizat L2 dintr-o față aliniată."""
        tensor = identity_inference_transform(aligned_face_rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            emb = self.identity_model(tensor).squeeze(0).cpu()  # (512,)
        return emb

    def _save_embeddings_cache(self):
        torch.save(self.db_embeddings, config.EMBEDDINGS_FILE)

    def sync_database(self):
        """
        Sincronizează imaginile din folderul database/ cu cache-ul embeddings.pt.
        Calculează vectorul doar pentru pozele noi, fără să reia toată baza de date.
        """
        cached = {}
        if os.path.exists(config.EMBEDDINGS_FILE):
            try:
                cached = torch.load(config.EMBEDDINGS_FILE, map_location="cpu", weights_only=True)
            except Exception:
                cached = {}

        self.db_embeddings.clear()
        self.db_image_paths.clear()
        updated = False

        for filename in sorted(os.listdir(config.DB_FOLDER)):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            name = os.path.splitext(filename)[0]
            path = os.path.join(config.DB_FOLDER, filename)

            if name in cached:
                self.db_embeddings[name] = cached[name]
                self.db_image_paths[name] = path
            else:
                img_bgr = cv2.imread(path)
                if img_bgr is None:
                    continue
                faces = self.detector.detect_and_align(img_bgr)
                if faces:
                    # Dacă sunt mai multe fețe într-o poză de referință, o luăm pe cea mai mare
                    main_face = max(
                        faces,
                        key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]),
                    )
                    emb = self._extract_identity_embedding(main_face["aligned_face"])
                    self.db_embeddings[name] = emb
                    self.db_image_paths[name] = path
                    updated = True

        if updated or len(cached) != len(self.db_embeddings):
            self._save_embeddings_cache()

        print(f"[DB] Baza de date încărcată ({len(self.db_embeddings)} persoane): {self.list_persons()}")

    def list_persons(self):
        return sorted(self.db_embeddings.keys())

    def get_person_image_path(self, name):
        return self.db_image_paths.get(name)

    def add_person(self, name, frame_bgr):
        """
        Detectează fața din imaginea achiziționată, salvează poza în database/
        și înregistrează vectorul 512D în baza de date.
        Returnează (success: bool, message: str).
        """
        clean_name = "".join(c for c in name.strip() if c.isalnum() or c in (" ", "_", "-")).strip()
        if not clean_name:
            return False, "Introdu un nume valid (litere, cifre, spațiu, _ sau -)."

        faces = self.detector.detect_and_align(frame_bgr)
        if not faces:
            return False, "Nu a fost detectată nicio față clară în imaginea curentă."

        # Selectăm cea mai mare față din cadru
        main_face = max(
            faces,
            key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]),
        )
        emb = self._extract_identity_embedding(main_face["aligned_face"])

        # Salvăm imaginea feței aliniate în database/ (curată pentru afișare în GUI)
        save_path = os.path.join(config.DB_FOLDER, f"{clean_name}.jpg")
        aligned_bgr = cv2.cvtColor(main_face["aligned_face"], cv2.COLOR_RGB2BGR)
        cv2.imwrite(save_path, aligned_bgr)

        self.db_embeddings[clean_name] = emb
        self.db_image_paths[clean_name] = save_path
        self._save_embeddings_cache()
        return True, f"Persoana '{clean_name}' a fost adăugată în baza de date."

    def delete_person(self, name):
        """Șterge poza și vectorul asociat unei persoane din baza de date."""
        clean_name = name.strip()
        if clean_name not in self.db_embeddings:
            return False, f"Persoana '{clean_name}' nu există în baza de date."

        img_path = self.db_image_paths.pop(clean_name, None)
        if img_path and os.path.exists(img_path):
            os.remove(img_path)

        self.db_embeddings.pop(clean_name, None)
        self._save_embeddings_cache()
        return True, f"Persoana '{clean_name}' a fost ștearsă din baza de date."

    # -------------------------------------------------------------------------
    # Inferență în timp real & Vizualizare (Cerința 1)
    # -------------------------------------------------------------------------
    def reload_emotion_model(self):
        """Reîncarcă modelul de emoții (util după ce pui emotion_resnet18.pth în weights/)."""
        self.emotion_model, self.emotion_trained = load_emotion_model(device=self.device)
        return self.emotion_trained

    def analyze_frame(self, frame_bgr, use_smoothing=True):
        """
        Rulează întregul pipeline pe un cadru:
        MTCNN (detecție + aliniere) -> IdentityResNet (Cosine Sim) + EmotionResNet (Softmax).
        """
        faces = self.detector.detect_and_align(frame_bgr)
        if not faces:
            if use_smoothing:
                self.smoother.reset()
            return []

        # Pregătim batch-urile pentru toate fețele detectate simultan
        id_tensors = torch.stack(
            [identity_inference_transform(f["aligned_face"]) for f in faces]
        ).to(self.device)

        emo_tensors = torch.stack(
            [emotion_inference_transform(f["aligned_face"]) for f in faces]
        ).to(self.device)

        with torch.no_grad():
            id_embeddings = self.identity_model(id_tensors).cpu()  # (N, 512), norm=1
            emo_logits = self.emotion_model(emo_tensors)
            emo_probs_raw = F.softmax(emo_logits, dim=1).cpu().numpy()  # (N, 7)

        # Aplicăm Moving Average (ultimele 5 cadre) pe probabilitățile emoțiilor
        if use_smoothing:
            centers = [
                ((f["box"][0] + f["box"][2]) / 2.0, (f["box"][1] + f["box"][3]) / 2.0)
                for f in faces
            ]
            emo_probs_final = self.smoother.update(centers, emo_probs_raw)
        else:
            emo_probs_final = emo_probs_raw

        results = []
        for face, emb, probs in zip(faces, id_embeddings, emo_probs_final):
            # 1. Identitate prin Cosine Similarity (produs scalar pe vectori normalizați L2)
            best_name = "Unknown"
            best_sim = -1.0
            for db_name, db_emb in self.db_embeddings.items():
                sim = float(torch.dot(emb, db_emb).item())
                if sim > best_sim:
                    best_sim = sim
                    best_name = db_name

            if best_sim >= config.IDENTITY_SIM_THRESHOLD:
                recognized_name = best_name
                db_img = self.db_image_paths.get(best_name)
            else:
                recognized_name = "Unknown"
                db_img = None

            # 2. Emoția dominantă + procent de încredere
            if self.emotion_trained:
                top_idx = int(np.argmax(probs))
                emotion_label = config.EMOTION_LABELS[top_idx]
                emotion_conf = float(probs[top_idx] * 100.0)
            else:
                emotion_label = "Untrained"
                emotion_conf = 0.0

            results.append(
                {
                    "box": face["box"],
                    "name": recognized_name,
                    "similarity": max(0.0, best_sim),
                    "emotion": emotion_label,
                    "emotion_conf": emotion_conf,
                    "db_image_path": db_img,
                    "aligned_face": face["aligned_face"],
                }
            )

        return results

    @staticmethod
    def draw_results(frame_bgr, results, fps=None):
        """Desenează chenarele, identitatea, emoția (%) și FPS pe imagine."""
        annotated = frame_bgr.copy()

        for res in results:
            x1, y1, x2, y2 = res["box"]
            is_known = res["name"] != "Unknown"
            color = (0, 210, 0) if is_known else (0, 0, 230)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            if res["emotion"] != "Untrained":
                label = f"{res['name']} | {res['emotion']} ({res['emotion_conf']:.0f}%)"
            else:
                label = f"{res['name']} | Emo: N/A"

            # Fundal discret sub text pentru lizibilitate
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            text_y = max(th + 8, y1 - 8)
            cv2.rectangle(annotated, (x1, text_y - th - 6), (x1 + tw + 6, text_y + 4), color, -1)
            cv2.putText(
                annotated,
                label,
                (x1 + 3, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
            )

        if fps is not None:
            cv2.putText(
                annotated,
                f"FPS: {fps:.1f}",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2,
            )

        return annotated


# --- Test rapid de inițializare ---
if __name__ == "__main__":
    engine = FaceRecognitionEngine()
    print(f"Motor pregătit pe: {engine.device}")
    print(f"Model emoții antrenat: {engine.emotion_trained}")
    print(f"Persoane în DB: {engine.list_persons()}")