import argparse
import os
import sys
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


def load_image_bgr(image_path: str):
    if not os.path.isfile(image_path):
        print(f"[ERROR] Image not found: {image_path}")
        sys.exit(1)
    data = np.fromfile(image_path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        print(f"[ERROR] Could not decode image: {image_path}")
        sys.exit(1)
    return img


def save_image_bgr(image_path: str, img_bgr):
    ext = os.path.splitext(image_path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img_bgr)
    if ok:
        buf.tofile(image_path)
        print(f"[INFO] Annotated image saved to: {image_path}")


def sort_faces_left_to_right(faces):
    return sorted(faces, key=lambda f: f["box"][0])


def select_largest_face(faces):
    return max(
        faces,
        key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]),
    )


def draw_label(img, box, text, color):
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        img, text, (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA
    )


def run_emotion_mode(image_path: str, apply_clahe: bool, save_path: str = None):
    print(f"[INFO] Device: {config.DEVICE} | CLAHE: {apply_clahe}")
    img_bgr = load_image_bgr(image_path)

    detector = FaceDetectorAligner(device=config.DEVICE, apply_clahe=apply_clahe)
    faces = sort_faces_left_to_right(detector.detect_and_align(img_bgr))

    if not faces:
        print("[RESULT] No faces detected in the image.")
        return

    emo_model, is_trained = load_emotion_model(
        weights_path=config.EMOTION_WEIGHTS_PATH, device=config.DEVICE
    )
    if not is_trained:
        print("[WARNING] Emotion weights not found — predictions will be random.")

    annotated = img_bgr.copy()
    print(f"\n=== Emotion Analysis ({len(faces)} face(s), left-to-right) ===")
    for idx, face in enumerate(faces, start=1):
        tensor = (
            emotion_inference_transform(face["aligned_face"])
            .unsqueeze(0)
            .to(config.DEVICE)
        )
        with torch.no_grad():
            probs = F.softmax(emo_model(tensor), dim=1)[0].cpu().numpy()

        top_idx = int(np.argmax(probs))
        top_label = config.EMOTION_LABELS[top_idx]
        top_conf = float(probs[top_idx]) * 100.0

        print(f"\nFace #{idx} | Box: {face['box']} | Det Conf: {face['prob']*100:.1f}%")
        print(f"  -> Predicted Emotion: {top_label} ({top_conf:.2f}%)")
        ranked = sorted(zip(config.EMOTION_LABELS, probs), key=lambda x: x[1], reverse=True)
        print("  -> Probabilities: " + " | ".join(f"{l}: {p*100:.1f}%" for l, p in ranked))

        draw_label(annotated, face["box"], f"#{idx} {top_label} {top_conf:.0f}%", (0, 220, 0))

    if save_path:
        save_image_bgr(save_path, annotated)


def run_verify_mode(image1_path: str, image2_path: str, apply_clahe: bool, save_path: str = None):
    print(f"[INFO] Device: {config.DEVICE} | CLAHE: {apply_clahe}")
    img1_bgr = load_image_bgr(image1_path)
    img2_bgr = load_image_bgr(image2_path)

    detector = FaceDetectorAligner(device=config.DEVICE, apply_clahe=apply_clahe)
    faces1 = detector.detect_and_align(img1_bgr)
    faces2 = sort_faces_left_to_right(detector.detect_and_align(img2_bgr))

    if not faces1:
        print(f"[RESULT] No face detected in Image 1: {image1_path}")
        return
    if not faces2:
        print(f"[RESULT] No face detected in Image 2: {image2_path}")
        return

    ref_face = select_largest_face(faces1)
    id_model = IdentityResNet().to(config.DEVICE)
    ref_emb = id_model(
        identity_inference_transform(ref_face["aligned_face"]).unsqueeze(0).to(config.DEVICE)
    )

    annotated = img2_bgr.copy()
    print(f"\n=== Identity Verification (Image 1 vs. {len(faces2)} face(s) in Image 2) ===")
    print(f"Threshold: {config.IDENTITY_SIM_THRESHOLD:.2f}\n")

    any_match = False
    for idx, face in enumerate(faces2, start=1):
        emb = id_model(
            identity_inference_transform(face["aligned_face"]).unsqueeze(0).to(config.DEVICE)
        )
        sim = float(F.cosine_similarity(ref_emb, emb).item())
        is_match = sim >= config.IDENTITY_SIM_THRESHOLD
        any_match = any_match or is_match

        status = "SAME PERSON (Match)" if is_match else "DIFFERENT PERSON"
        print(f"  Face #{idx} | Box: {face['box']} | Cosine Similarity: {sim:.4f} -> {status}")

        color = (0, 220, 0) if is_match else (0, 0, 230)
        tag = f"#{idx} MATCH ({sim:.2f})" if is_match else f"#{idx} DIFF ({sim:.2f})"
        draw_label(annotated, face["box"], tag, color)

    print(f"\nOverall Decision: {'MATCH FOUND' if any_match else 'NO MATCH FOUND'}")
    if save_path:
        save_image_bgr(save_path, annotated)


def main():
    parser = argparse.ArgumentParser(
        description="Standalone Facial Recognition & Emotion Classification Algorithm (No Database)."
    )
    parser.add_argument("--mode", choices=["emotion", "verify"], required=True)
    parser.add_argument("--image", help="Input image path (--mode emotion).")
    parser.add_argument("--image1", help="Reference image path (--mode verify).")
    parser.add_argument("--image2", help="Target/group image path (--mode verify).")
    parser.add_argument("--clahe", action="store_true", help="Enable CLAHE lighting correction.")
    parser.add_argument("--save", help="Optional path to save the annotated output image.")
    args = parser.parse_args()

    if args.mode == "emotion":
        if not args.image:
            print("[ERROR] --mode emotion requires --image <path>")
            sys.exit(1)
        run_emotion_mode(args.image, apply_clahe=args.clahe, save_path=args.save)
    else:
        if not args.image1 or not args.image2:
            print("[ERROR] --mode verify requires --image1 <path> and --image2 <path>")
            sys.exit(1)
        run_verify_mode(args.image1, args.image2, apply_clahe=args.clahe, save_path=args.save)


if __name__ == "__main__":
    main()