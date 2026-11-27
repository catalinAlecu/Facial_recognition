import cv2
import numpy as np
from facenet_pytorch import MTCNN
import config


class FaceDetectorAligner:
    """
    Detectează toate fețele din cadru folosind MTCNN și aplică o transformare
    afină bazată pe coordonatele ochilor pentru a le alinia orizontal.
    """

    def __init__(self, device=config.DEVICE, apply_clahe=False):
        self.device = device
        self.apply_clahe = apply_clahe
        self.mtcnn = MTCNN(
            keep_all=True,
            min_face_size=40,
            thresholds=[0.6, 0.7, 0.7],
            device=self.device,
        )
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def enhance_lighting(self, img_rgb):
        """Egalizare adaptivă a histogramei (CLAHE) pe canalul de luminanță."""
        lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = self.clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

    @staticmethod
    def _align_and_crop(img_rgb, box, landmarks, margin=0.1):
        left_eye = landmarks[0]
        right_eye = landmarks[1]

        dy = float(right_eye[1] - left_eye[1])
        dx = float(right_eye[0] - left_eye[0])
        angle = np.degrees(np.arctan2(dy, dx))

        eyes_center = (
            float((left_eye[0] + right_eye[0]) / 2.0),
            float((left_eye[1] + right_eye[1]) / 2.0),
        )

        rot_mat = cv2.getRotationMatrix2D(eyes_center, angle, 1.0)
        h, w = img_rgb.shape[:2]
        rotated_img = cv2.warpAffine(
            img_rgb, rot_mat, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

        x1, y1, x2, y2 = box
        corners = np.array(
            [[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]],
            dtype=np.float32,
        )
        rotated_corners = corners @ rot_mat.T

        rx1, ry1 = rotated_corners.min(axis=0)
        rx2, ry2 = rotated_corners.max(axis=0)

        bw, bh = rx2 - rx1, ry2 - ry1
        rx1 = max(0, int(rx1 - bw * margin))
        ry1 = max(0, int(ry1 - bh * margin))
        rx2 = min(w, int(rx2 + bw * margin))
        ry2 = min(h, int(ry2 + bh * margin))

        face_crop = rotated_img[ry1:ry2, rx1:rx2]
        if face_crop.size == 0:
            return None

        return cv2.resize(
            face_crop,
            (config.EMOTION_IMG_SIZE, config.EMOTION_IMG_SIZE),
            interpolation=cv2.INTER_AREA,
        )

    def detect_and_align(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        proc_rgb = self.enhance_lighting(frame_rgb) if self.apply_clahe else frame_rgb

        boxes, probs, landmarks_list = self.mtcnn.detect(proc_rgb, landmarks=True)
        results = []

        if boxes is None or landmarks_list is None:
            return results

        for box, prob, landmarks in zip(boxes, probs, landmarks_list):
            if prob is None or prob < 0.90:
                continue
            aligned = self._align_and_crop(proc_rgb, box, landmarks)
            if aligned is not None:
                results.append(
                    {
                        "box": tuple(int(v) for v in box),
                        "prob": float(prob),
                        "landmarks": landmarks,
                        "aligned_face": aligned,
                    }
                )

        return results


if __name__ == "__main__":
    detector = FaceDetectorAligner(apply_clahe=False)
    cap = cv2.VideoCapture(0)
    print("Test activ! Înclină capul stânga/dreapta și urmărește fereastra aliniată. Apasă 'q' pentru ieșire.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = detector.detect_and_align(frame)
        for idx, face in enumerate(faces):
            x1, y1, x2, y2 = face["box"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            for (lx, ly) in face["landmarks"]:
                cv2.circle(frame, (int(lx), int(ly)), 3, (0, 255, 255), -1)

            if idx == 0:
                aligned_bgr = cv2.cvtColor(face["aligned_face"], cv2.COLOR_RGB2BGR)
                cv2.imshow("Aligned Face (224x224)", aligned_bgr)

        cv2.imshow("MTCNN Detection & Landmarks", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()