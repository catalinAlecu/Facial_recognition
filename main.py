import cv2
import torch
import os
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
from facenet_pytorch import MTCNN, InceptionResnetV1
from scipy.spatial.distance import cosine
# Noua bibliotecă pentru emoții (necesită: pip install deepface)
from deepface import DeepFace 

mtcnn = MTCNN(keep_all=False, device='cpu')
resnet = InceptionResnetV1(pretrained='vggface2').eval()

DB_FOLDER = 'database'
if not os.path.exists(DB_FOLDER):
    os.makedirs(DB_FOLDER)

database_vectors = {}

def extract_vector(img_rgb):
    face = mtcnn(img_rgb)
    if face is not None:
        return resnet(face.unsqueeze(0)).detach().numpy()[0], face
    return None, None

def load_database():
    global database_vectors
    database_vectors.clear()
    for file in os.listdir(DB_FOLDER):
        if file.endswith(('.jpg', '.png')):
            name = os.path.splitext(file)[0]
            path = os.path.join(DB_FOLDER, file)
            img = cv2.imread(path)
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                vector, _ = extract_vector(img_rgb)
                if vector is not None:
                    database_vectors[name] = vector
    print(f"Database updated: {list(database_vectors.keys())}")

load_database()

class FaceApp:
    def __init__(self, window):
        self.window = window
        self.window.title("Face Recognition System & Emotion Detection")
        self.window.geometry("800x650")

        self.cap = cv2.VideoCapture(0)
        self.current_frame = None
        self.frame_rgb = None

        self.video_label = tk.Label(window)
        self.video_label.pack(pady=10)

        # Adăugăm spațiu pentru emoție în status
        self.status_label = tk.Label(window, text="Initializing...", font=("Arial", 16, "bold"))
        self.status_label.pack(pady=5)
        
        self.emotion_label = tk.Label(window, text="Emotion: -", font=("Arial", 14, "italic"), fg="blue")
        self.emotion_label.pack(pady=5)

        control_frame = tk.Frame(window)
        control_frame.pack(pady=10)

        tk.Label(control_frame, text="Person Name:").grid(row=0, column=0, padx=5)
        self.name_input = tk.Entry(control_frame, font=("Arial", 14))
        self.name_input.grid(row=0, column=1, padx=5)

        tk.Button(control_frame, text="Add to DB", command=self.add_person, bg="lightgreen", width=15).grid(row=0, column=2, padx=5)
        tk.Button(control_frame, text="Delete from DB", command=self.delete_person, bg="salmon", width=15).grid(row=0, column=3, padx=5)

        self.update_video()

    def update_video(self):
        ret, frame = self.cap.read()
        if ret:
            self.current_frame = frame.copy()
            self.frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            boxes, _ = mtcnn.detect(self.frame_rgb)
            recognized_name = "Unknown"
            detected_emotion = "Analyzing..."
            color = (0, 0, 255) # Red
            
            if boxes is not None:
                box = boxes[0]
                x1, y1, x2, y2 = [int(b) for b in box]
                
                # --- Partea de Identitate ---
                current_vector, _ = extract_vector(self.frame_rgb)
                
                if current_vector is not None:
                    min_distance = 1.0
                    
                    for name, db_vector in database_vectors.items():
                        distance = cosine(current_vector, db_vector)
                        if distance < min_distance:
                            min_distance = distance
                            recognized_name = name

                    if min_distance < 0.5:
                        color = (0, 255, 0) # Green
                    else:
                        recognized_name = "Unknown"

                # --- Partea de Emoție ---
                try:
                    # Folosim DeepFace doar pe zona decupată a feței pentru rapiditate
                    face_roi = self.frame_rgb[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                    if face_roi.size > 0:
                        analysis = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False, silent=True)
                        detected_emotion = analysis[0]['dominant_emotion'].capitalize()
                except:
                    detected_emotion = "Unknown"

                # Desenăm chenarul și textul pe imagine
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{recognized_name}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            
            # Actualizăm interfața grafică
            self.status_label.config(
                text=f"Recognized: {recognized_name}", 
                fg="green" if recognized_name != "Unknown" else "red"
            )
            self.emotion_label.config(text=f"Emotion: {detected_emotion}")

            img_rgb_tk = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb_tk)
            img_tk = ImageTk.PhotoImage(image=img_pil)

            self.video_label.imgtk = img_tk
            self.video_label.configure(image=img_tk)

        self.window.after(15, self.update_video)

    def add_person(self):
        name = self.name_input.get().strip()
        if not name:
            messagebox.showwarning("Error", "Please enter a name before adding!")
            return
            
        if self.current_frame is not None:
            path = os.path.join(DB_FOLDER, f"{name}.jpg")
            cv2.imwrite(path, self.current_frame)
            load_database()
            messagebox.showinfo("Success", f"{name} was added to the database!")
            self.name_input.delete(0, tk.END)

    def delete_person(self):
        name = self.name_input.get().strip()
        path = os.path.join(DB_FOLDER, f"{name}.jpg")
        
        if os.path.exists(path):
            os.remove(path)
            load_database()
            messagebox.showinfo("Success", f"{name} was deleted from the database!")
            self.name_input.delete(0, tk.END)
        else:
            messagebox.showwarning("Error", f"Person {name} does not exist in the database.")

    def close_app(self):
        self.cap.release()
        self.window.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = FaceApp(root)
    root.protocol("WM_DELETE_WINDOW", app.close_app)
    root.mainloop()