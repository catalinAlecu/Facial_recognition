import sys
import threading
import time
import cv2
import numpy as np
import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image

import config
from inference_engine import FaceRecognitionEngine

# Configure global modern theme (Dark Mode)
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class FaceRecognitionApp(ctk.CTk):
    """
    Modern CustomTkinter graphical user interface connecting data acquisition
    (Webcam / Video / Image), the AI inference engine, and database management.
    """

    # Display dimensions and thumbnail sizes
    DISPLAY_W = 660
    DISPLAY_H = 460
    REF_IMG_SIZE = 118
    THUMB_SIZE = 34

    # Color palette
    BG_CARD = "#1E222B"
    BG_INNER = "#14171F"
    ACCENT_GREEN = "#22C55E"
    ACCENT_RED = "#EF4444"
    ACCENT_BLUE = "#3B82F6"
    TEXT_MUTED = "#94A3B8"

    def __init__(self):
        super().__init__()
        self.title("Face Recognition & Emotion Analysis — PyTorch")
        self.geometry("1120x670")
        self.minsize(1040, 630)

        # Initialize AI engine and thread-safety locks
        self.engine = FaceRecognitionEngine(apply_clahe=False)
        self.engine_lock = threading.Lock()
        self.state_lock = threading.Lock()

        # Data acquisition state
        self.running = False
        self._stream_id = 0
        self.worker_thread = None
        self.source_mode = "none"  # "webcam", "video", "image", or "none"
        self._after_id = None

        # Shared frame buffers and inference results
        self.latest_raw_frame = None
        self.latest_annotated_frame = None
        self.latest_results = []
        self.new_frame_available = False
        self.selected_face_idx = 0

        # Persistent CTkImage references to prevent premature garbage collection
        self._video_ctk_img = None
        self._ref_ctk_img = None
        self._last_ref_path = None
        self._db_thumb_refs = []
        self._db_row_buttons = {}
        self.selected_db_person = None

        self._build_ui()
        self._refresh_db_list()
        self._ui_loop()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    # =========================================================================
    # UI Construction (Header + 2-Column Layout)
    # =========================================================================
    def _build_ui(self):
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(1, weight=1)

        self._build_header()
        self._build_left_panel()
        self._build_right_panel()

    def _build_header(self):
        header = ctk.CTkFrame(self, fg_color=self.BG_CARD, corner_radius=12, height=56)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=14, pady=(12, 8))
        header.grid_propagate(False)

        title_box = ctk.CTkFrame(header, fg_color="transparent")
        title_box.pack(side="left", padx=16, pady=8)

        ctk.CTkLabel(
            title_box,
            text="Sistem Recunoaștere Facială & Emoții",
            font=ctk.CTkFont(family="Segoe UI", size=17, weight="bold"),
        ).pack(side="left")

        ctk.CTkLabel(
            title_box,
            text=f"  |  PyTorch ({str(self.engine.device).upper()})",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=self.TEXT_MUTED,
        ).pack(side="left", pady=(2, 0))

        # Status pills on the right side of the header
        pills = ctk.CTkFrame(header, fg_color="transparent")
        pills.pack(side="right", padx=16)

        self.source_badge = ctk.CTkLabel(
            pills,
            text="Sursă: Niciuna",
            fg_color="#2A303D",
            corner_radius=8,
            padx=10,
            pady=4,
            font=ctk.CTkFont(size=12),
            text_color="#CBD5E1",
        )
        self.source_badge.pack(side="left", padx=(0, 8))

        model_ok = self.engine.emotion_trained
        self.model_badge = ctk.CTkLabel(
            pills,
            text="● Model Emoții: Activ" if model_ok else "● Model Emoții: Neantrenat",
            fg_color="#143322" if model_ok else "#3A181B",
            text_color=self.ACCENT_GREEN if model_ok else self.ACCENT_RED,
            corner_radius=8,
            padx=10,
            pady=4,
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.model_badge.pack(side="left")

    def _build_left_panel(self):
        left_card = ctk.CTkFrame(self, fg_color=self.BG_CARD, corner_radius=14)
        left_card.grid(row=1, column=0, sticky="nsew", padx=(14, 8), pady=(0, 14))
        left_card.grid_rowconfigure(1, weight=1)
        left_card.grid_columnconfigure(0, weight=1)

        # Section title and CLAHE toggle switch
        top_bar = ctk.CTkFrame(left_card, fg_color="transparent")
        top_bar.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 6))

        ctk.CTkLabel(
            top_bar,
            text="Date Achiziționate (Live / Offline)",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(side="left")

        self.clahe_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(
            top_bar,
            text="Iluminare CLAHE",
            variable=self.clahe_var,
            command=self._toggle_clahe,
            font=ctk.CTkFont(size=12),
            switch_width=38,
            switch_height=20,
        ).pack(side="right")

        # Main video/image display viewport
        viewport = ctk.CTkFrame(left_card, fg_color=self.BG_INNER, corner_radius=10)
        viewport.grid(row=1, column=0, sticky="nsew", padx=14, pady=4)

        self.video_label = ctk.CTkLabel(
            viewport,
            text="Selectează o sursă de mai jos:\nWebcam Live, Imagine sau Fișier Video",
            font=ctk.CTkFont(size=14),
            text_color=self.TEXT_MUTED,
        )
        self.video_label.pack(expand=True, fill="both", padx=6, pady=6)

        # Data acquisition control buttons
        controls = ctk.CTkFrame(left_card, fg_color="transparent")
        controls.grid(row=2, column=0, sticky="ew", padx=14, pady=(8, 14))
        controls.grid_columnconfigure((0, 1, 2), weight=1)

        self.btn_webcam = ctk.CTkButton(
            controls,
            text="▶  Pornește Webcam",
            command=self.toggle_webcam,
            height=38,
            corner_radius=10,
            fg_color="#16A34A",
            hover_color="#15803D",
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self.btn_webcam.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        ctk.CTkButton(
            controls,
            text="🖼  Încarcă Imagine",
            command=self.load_image,
            height=38,
            corner_radius=10,
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=0, column=1, sticky="ew", padx=6)

        ctk.CTkButton(
            controls,
            text="🎬  Încarcă Video",
            command=self.load_video,
            height=38,
            corner_radius=10,
            fg_color="#475569",
            hover_color="#334155",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=0, column=2, sticky="ew", padx=(6, 0))

    def _build_right_panel(self):
        right_col = ctk.CTkFrame(self, fg_color="transparent")
        right_col.grid(row=1, column=1, sticky="nsew", padx=(6, 14), pady=(0, 14))
        right_col.grid_rowconfigure(1, weight=1)
        right_col.grid_columnconfigure(0, weight=1)

        # --- CARD 1: Recognition Results ---
        rec_card = ctk.CTkFrame(right_col, fg_color=self.BG_CARD, corner_radius=14)
        rec_card.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        rec_header = ctk.CTkFrame(rec_card, fg_color="transparent")
        rec_header.pack(fill="x", padx=14, pady=(12, 8))

        ctk.CTkLabel(
            rec_header,
            text="Rezultat Recunoaștere",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(side="left")

        # Multi-face navigator for frames containing multiple faces
        pager = ctk.CTkFrame(rec_header, fg_color="transparent")
        pager.pack(side="right")

        self.btn_prev_face = ctk.CTkButton(
            pager, text="◀", width=26, height=24, corner_radius=6,
            fg_color="#2A303D", hover_color="#3B4254",
            command=lambda: self._cycle_face(-1), state="disabled"
        )
        self.btn_prev_face.pack(side="left")

        self.face_counter_label = ctk.CTkLabel(
            pager, text="0 fețe", font=ctk.CTkFont(size=11), text_color=self.TEXT_MUTED, width=54
        )
        self.face_counter_label.pack(side="left", padx=4)

        self.btn_next_face = ctk.CTkButton(
            pager, text="▶", width=26, height=24, corner_radius=6,
            fg_color="#2A303D", hover_color="#3B4254",
            command=lambda: self._cycle_face(1), state="disabled"
        )
        self.btn_next_face.pack(side="left")

        # Card content: reference photo (left) + identity & emotion metrics (right)
        rec_body = ctk.CTkFrame(rec_card, fg_color=self.BG_INNER, corner_radius=10)
        rec_body.pack(fill="x", padx=14, pady=(0, 14))

        ref_container = ctk.CTkFrame(
            rec_body, width=self.REF_IMG_SIZE, height=self.REF_IMG_SIZE,
            fg_color="#252A36", corner_radius=10
        )
        ref_container.pack_propagate(False)
        ref_container.pack(side="left", padx=12, pady=12)

        self.ref_image_label = ctk.CTkLabel(
            ref_container,
            text="Poză\nBază de Date",
            font=ctk.CTkFont(size=11),
            text_color=self.TEXT_MUTED,
        )
        self.ref_image_label.pack(expand=True, fill="both")

        info_box = ctk.CTkFrame(rec_body, fg_color="transparent")
        info_box.pack(side="left", fill="both", expand=True, padx=(2, 12), pady=12)

        ctk.CTkLabel(
            info_box, text="IDENTITATE", font=ctk.CTkFont(size=10, weight="bold"), text_color=self.TEXT_MUTED
        ).pack(anchor="w")

        self.name_result_label = ctk.CTkLabel(
            info_box, text="—", font=ctk.CTkFont(size=18, weight="bold"), anchor="w"
        )
        self.name_result_label.pack(anchor="w", pady=(0, 6))

        sim_header = ctk.CTkFrame(info_box, fg_color="transparent")
        sim_header.pack(fill="x")
        ctk.CTkLabel(
            sim_header, text="SIMILARITATE", font=ctk.CTkFont(size=10, weight="bold"), text_color=self.TEXT_MUTED
        ).pack(side="left")
        self.sim_value_label = ctk.CTkLabel(
            sim_header, text="0%", font=ctk.CTkFont(size=11, weight="bold"), text_color="#E2E8F0"
        )
        self.sim_value_label.pack(side="right")

        self.sim_bar = ctk.CTkProgressBar(info_box, height=8, corner_radius=4)
        self.sim_bar.pack(fill="x", pady=(3, 10))
        self.sim_bar.set(0)

        self.emotion_badge = ctk.CTkLabel(
            info_box,
            text="Emoție: —",
            fg_color="#1E293B",
            text_color="#93C5FD",
            corner_radius=8,
            padx=10,
            pady=5,
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.emotion_badge.pack(anchor="w")

        # --- CARD 2: Database Management ---
        db_card = ctk.CTkFrame(right_col, fg_color=self.BG_CARD, corner_radius=14)
        db_card.grid(row=1, column=0, sticky="nsew")
        db_card.grid_rowconfigure(3, weight=1)
        db_card.grid_columnconfigure(0, weight=1)

        db_header = ctk.CTkFrame(db_card, fg_color="transparent")
        db_header.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 6))

        ctk.CTkLabel(
            db_header, text="Gestiune Bază de Date", font=ctk.CTkFont(size=14, weight="bold")
        ).pack(side="left")

        self.db_count_label = ctk.CTkLabel(
            db_header, text="0 persoane", font=ctk.CTkFont(size=12), text_color=self.TEXT_MUTED
        )
        self.db_count_label.pack(side="right")

        self.name_entry = ctk.CTkEntry(
            db_card,
            placeholder_text="Introdu numele persoanei (sau selectează din listă)...",
            height=36,
            corner_radius=8,
            font=ctk.CTkFont(size=12),
        )
        self.name_entry.grid(row=1, column=0, sticky="ew", padx=14, pady=(2, 8))

        db_btns = ctk.CTkFrame(db_card, fg_color="transparent")
        db_btns.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 8))
        db_btns.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkButton(
            db_btns,
            text="+ Adaugă în DB",
            command=self.add_person,
            height=34,
            corner_radius=8,
            fg_color="#16A34A",
            hover_color="#15803D",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).grid(row=0, column=0, sticky="ew", padx=(0, 5))

        ctk.CTkButton(
            db_btns,
            text="✕ Șterge din DB",
            command=self.delete_person,
            height=34,
            corner_radius=8,
            fg_color="#DC2626",
            hover_color="#B91C1C",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).grid(row=0, column=1, sticky="ew", padx=(5, 0))

        self.db_scroll = ctk.CTkScrollableFrame(
            db_card, fg_color=self.BG_INNER, corner_radius=10
        )
        self.db_scroll.grid(row=3, column=0, sticky="nsew", padx=14, pady=(2, 14))

    # =========================================================================
    # Data Acquisition: Webcam, Image, Video (Non-blocking UI)
    # =========================================================================
    def _toggle_clahe(self):
        """Enable or disable CLAHE lighting equalization and reprocess static images."""
        with self.engine_lock:
            self.engine.detector.apply_clahe = self.clahe_var.get()
        if self.source_mode == "image" and self.latest_raw_frame is not None:
            self._process_static_image(self.latest_raw_frame)

    def _stop_stream(self):
        """Signal the active video/webcam worker thread to stop and wait briefly."""
        self.running = False
        self._stream_id += 1
        if self.worker_thread is not None and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=1.5)
        self.worker_thread = None

        self.btn_webcam.configure(
            text="▶  Pornește Webcam", fg_color="#16A34A", hover_color="#15803D"
        )

    def toggle_webcam(self):
        """Start or stop the live webcam acquisition thread."""
        if self.running and self.source_mode == "webcam":
            self._stop_stream()
            self.source_mode = "none"
            self.source_badge.configure(text="Sursă: Oprită")
            return

        self._stop_stream()
        self.source_mode = "webcam"
        self.selected_face_idx = 0
        self.running = True
        self._stream_id += 1
        current_id = self._stream_id

        with self.engine_lock:
            self.engine.smoother.reset()

        self.btn_webcam.configure(
            text="■  Oprește Webcam", fg_color="#DC2626", hover_color="#B91C1C"
        )
        self.source_badge.configure(text="Sursă: Se conectează...")
        self.worker_thread = threading.Thread(
            target=self._video_worker,
            args=(current_id, 0, "webcam"),
            daemon=True,
        )
        self.worker_thread.start()

    def load_video(self):
        """Open a video file from disk and process it in a background worker thread."""
        path = filedialog.askopenfilename(
            title="Selectează un fișier video",
            filetypes=[("Fișiere Video", "*.mp4 *.avi *.mov *.mkv"), ("Toate fișierele", "*.*")],
        )
        if not path:
            return

        self._stop_stream()
        self.source_mode = "video"
        self.selected_face_idx = 0
        self.running = True
        self._stream_id += 1
        current_id = self._stream_id

        with self.engine_lock:
            self.engine.smoother.reset()

        self.source_badge.configure(text="Sursă: Se încarcă video...")
        self.worker_thread = threading.Thread(
            target=self._video_worker,
            args=(current_id, path, "video"),
            daemon=True,
        )
        self.worker_thread.start()

    def load_image(self):
        """Load a static image from disk (Unicode-safe path handling on Windows)."""
        path = filedialog.askopenfilename(
            title="Selectează o imagine",
            filetypes=[("Imagini", "*.jpg *.jpeg *.png *.bmp"), ("Toate fișierele", "*.*")],
        )
        if not path:
            return

        self._stop_stream()
        data = np.fromfile(path, dtype=np.uint8)
        img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img_bgr is None:
            messagebox.showerror("Eroare Imagine", "Nu s-a putut încărca imaginea selectată.")
            return

        self.source_mode = "image"
        self.selected_face_idx = 0
        self.source_badge.configure(text="Sursă: Imagine")
        self._process_static_image(img_bgr)

    def _process_static_image(self, img_bgr):
        """Run single-frame inference without temporal emotion smoothing."""
        with self.engine_lock:
            results = self.engine.analyze_frame(img_bgr, use_smoothing=False)
            annotated = self.engine.draw_results(img_bgr, results, fps=None)

        with self.state_lock:
            self.latest_raw_frame = img_bgr.copy()
            self.latest_annotated_frame = annotated
            self.latest_results = results
            self.new_frame_available = True

    def _on_stream_opened(self, stream_id, mode):
        """Update header status badge once the video/webcam stream opens successfully."""
        if stream_id != self._stream_id or not self.running:
            return
        self.source_badge.configure(
            text="Sursă: Webcam Live" if mode == "webcam" else "Sursă: Video"
        )

    def _on_stream_open_failed(self, stream_id, mode):
        """Reset UI state and notify the user if opening the webcam or video fails."""
        if stream_id != self._stream_id:
            return
        self.running = False
        self.source_mode = "none"
        self.btn_webcam.configure(
            text="▶  Pornește Webcam", fg_color="#16A34A", hover_color="#15803D"
        )
        self.source_badge.configure(text="Sursă: Eroare")
        if mode == "webcam":
            messagebox.showerror(
                "Eroare Cameră",
                "Nu s-a putut deschide webcam-ul.\n"
                "Verifică să nu fie folosit de altă aplicație sau terminal.",
            )
        else:
            messagebox.showerror("Eroare Video", "Nu s-a putut deschide fișierul video selectat.")

    def _video_worker(self, stream_id, source, mode):
        """Background worker reading frames, running inference, and computing FPS."""
        cap = None
        try:
            # Use DirectShow on Windows for instant webcam startup and to avoid MSMF freezes
            if mode == "webcam" and sys.platform.startswith("win"):
                cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(source)
            else:
                cap = cv2.VideoCapture(source)

            if not cap.isOpened():
                self.after(0, lambda sid=stream_id, m=mode: self._on_stream_open_failed(sid, m))
                return

            self.after(0, lambda sid=stream_id, m=mode: self._on_stream_opened(sid, m))

            prev_time = time.time()
            while self.running and self._stream_id == stream_id:
                ret, frame = cap.read()
                if not ret:
                    # Loop video files seamlessly when reaching the end
                    if mode == "video":
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    time.sleep(0.05)
                    continue

                with self.engine_lock:
                    results = self.engine.analyze_frame(frame, use_smoothing=True)

                curr_time = time.time()
                fps = 1.0 / max(curr_time - prev_time, 1e-6)
                prev_time = curr_time

                annotated = self.engine.draw_results(frame, results, fps=fps)

                with self.state_lock:
                    if self._stream_id == stream_id:
                        self.latest_raw_frame = frame.copy()
                        self.latest_annotated_frame = annotated
                        self.latest_results = results
                        self.new_frame_available = True

                # Yield briefly so the main UI thread remains responsive on CPU
                time.sleep(0.01)
        except Exception as exc:
            print(f"[WORKER ERROR] {exc}")
        finally:
            if cap is not None:
                cap.release()

    # =========================================================================
    # UI Refresh Loop & Multi-Face Inspector
    # =========================================================================
    def _cycle_face(self, delta):
        """Switch the inspected face in the right panel when multiple faces are detected."""
        with self.state_lock:
            results = list(self.latest_results)
        if len(results) <= 1:
            return
        self.selected_face_idx = (self.selected_face_idx + delta) % len(results)
        self._update_recognition_panel(results)

    def _ui_loop(self):
        """Periodic main-thread loop (~33 FPS max) rendering the latest processed frame."""
        try:
            frame_to_show = None
            results_to_show = None

            with self.state_lock:
                if self.new_frame_available:
                    frame_to_show = self.latest_annotated_frame
                    results_to_show = list(self.latest_results)
                    self.new_frame_available = False

            if frame_to_show is not None:
                self._render_main_frame(frame_to_show)
                self._update_recognition_panel(results_to_show)
        except Exception as exc:
            print(f"[UI WARNING] {exc}")
        finally:
            if self.winfo_exists():
                self._after_id = self.after(30, self._ui_loop)

    def _render_main_frame(self, frame_bgr):
        """Resize the BGR frame while preserving aspect ratio and display it."""
        h, w = frame_bgr.shape[:2]
        scale = min(self.DISPLAY_W / w, self.DISPLAY_H / h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(rgb)
        new_img = ctk.CTkImage(
            light_image=img_pil, dark_image=img_pil, size=(new_w, new_h)
        )
        self.video_label.configure(image=new_img, text="")
        self._video_ctk_img = new_img

    def _update_recognition_panel(self, results):
        """Update identity, similarity bar, emotion badge, and reference photo."""
        total = len(results)
        if total == 0:
            self.selected_face_idx = 0
            self.face_counter_label.configure(text="0 fețe")
            self.btn_prev_face.configure(state="disabled")
            self.btn_next_face.configure(state="disabled")
            self.name_result_label.configure(text="Nicio față", text_color=self.TEXT_MUTED)
            self.sim_value_label.configure(text="0%")
            self.sim_bar.set(0)
            self.sim_bar.configure(progress_color="#475569")
            self.emotion_badge.configure(text="Emoție: —")
            self._set_reference_image(None, "Fără față")
            return

        if self.selected_face_idx >= total:
            self.selected_face_idx = 0

        self.face_counter_label.configure(text=f"{self.selected_face_idx + 1} / {total}")
        nav_state = "normal" if total > 1 else "disabled"
        self.btn_prev_face.configure(state=nav_state)
        self.btn_next_face.configure(state=nav_state)

        primary = results[self.selected_face_idx]
        is_known = primary["name"] != "Unknown"

        self.name_result_label.configure(
            text=primary["name"],
            text_color=self.ACCENT_GREEN if is_known else self.ACCENT_RED,
        )

        sim = max(0.0, min(1.0, float(primary["similarity"])))
        self.sim_value_label.configure(text=f"{sim * 100:.1f}%")
        self.sim_bar.set(sim)
        self.sim_bar.configure(
            progress_color=self.ACCENT_GREEN if sim >= config.IDENTITY_SIM_THRESHOLD else self.ACCENT_RED
        )

        if primary["emotion"] != "Untrained":
            self.emotion_badge.configure(
                text=f"Emoție: {primary['emotion']} ({primary['emotion_conf']:.0f}%)"
            )
        else:
            self.emotion_badge.configure(text="Emoție: Neantrenat")

        if is_known and primary["db_image_path"]:
            self._set_reference_image(primary["db_image_path"], "")
        else:
            self._set_reference_image(None, "Necunoscut\n(nu e în DB)")

    def _set_reference_image(self, img_path, placeholder_text):
        """Display the matched person's database photo or safely reset to placeholder text."""
        if img_path is None:
            if self._last_ref_path is not None or self._ref_ctk_img is not None:
                # Reset internal Tk label references directly to avoid CTk image=None TclError
                self.ref_image_label._image = None
                self.ref_image_label._label.configure(image="")
                self.ref_image_label.configure(text=placeholder_text)
                self._ref_ctk_img = None
                self._last_ref_path = None
            else:
                self.ref_image_label.configure(text=placeholder_text)
            return

        if img_path == self._last_ref_path:
            return

        try:
            # Copy image into memory and close file handle immediately (allows deletion on Windows)
            with Image.open(img_path) as im:
                img_copy = im.convert("RGB").copy()
            new_img = ctk.CTkImage(
                light_image=img_copy,
                dark_image=img_copy,
                size=(self.REF_IMG_SIZE - 8, self.REF_IMG_SIZE - 8),
            )
            self.ref_image_label.configure(image=new_img, text="")
            self._ref_ctk_img = new_img
            self._last_ref_path = img_path
        except Exception:
            self.ref_image_label._image = None
            self.ref_image_label._label.configure(image="")
            self.ref_image_label.configure(text="Eroare\nimagine")
            self._ref_ctk_img = None
            self._last_ref_path = None

    # =========================================================================
    # Database Management (Visual List with Thumbnails)
    # =========================================================================
    def _refresh_db_list(self):
        """Rebuild the scrollable list of registered persons and their thumbnails."""
        for widget in self.db_scroll.winfo_children():
            widget.destroy()
        self._db_thumb_refs.clear()
        self._db_row_buttons.clear()
        self.selected_db_person = None

        with self.engine_lock:
            persons = self.engine.list_persons()
            paths = {p: self.engine.get_person_image_path(p) for p in persons}

        self.db_count_label.configure(
            text=f"{len(persons)} {'persoană' if len(persons) == 1 else 'persoane'}"
        )

        if not persons:
            ctk.CTkLabel(
                self.db_scroll,
                text="Baza de date este goală.\nAdaugă o persoană din imaginea curentă.",
                font=ctk.CTkFont(size=12),
                text_color=self.TEXT_MUTED,
            ).pack(pady=24)
            return

        for name in persons:
            thumb_img = None
            img_path = paths.get(name)
            if img_path:
                try:
                    with Image.open(img_path) as im:
                        im_copy = im.convert("RGB").copy()
                    thumb_img = ctk.CTkImage(
                        light_image=im_copy,
                        dark_image=im_copy,
                        size=(self.THUMB_SIZE, self.THUMB_SIZE),
                    )
                    self._db_thumb_refs.append(thumb_img)
                except Exception:
                    thumb_img = None

            btn = ctk.CTkButton(
                self.db_scroll,
                text=f"  {name}",
                image=thumb_img,
                compound="left",
                anchor="w",
                height=44,
                corner_radius=8,
                fg_color="#1E222B",
                hover_color="#2A3142",
                font=ctk.CTkFont(size=13),
                command=lambda n=name: self._select_db_person(n),
            )
            btn.pack(fill="x", padx=4, pady=3)
            self._db_row_buttons[name] = btn

    def _select_db_person(self, name):
        """Highlight the selected database entry and populate the name input field."""
        self.selected_db_person = name
        for person_name, btn in self._db_row_buttons.items():
            btn.configure(fg_color="#1D4ED8" if person_name == name else "#1E222B")

        self.name_entry.delete(0, "end")
        self.name_entry.insert(0, name)

    def add_person(self):
        """Register the primary detected face from the current frame into the database."""
        name = self.name_entry.get().strip()
        with self.state_lock:
            frame = None if self.latest_raw_frame is None else self.latest_raw_frame.copy()

        if frame is None:
            messagebox.showwarning(
                "Lipsă imagine",
                "Pornește webcam-ul sau încarcă o imagine/video înainte de a adăuga o persoană.",
            )
            return

        with self.engine_lock:
            ok, msg = self.engine.add_person(name, frame)

        if ok:
            self._refresh_db_list()
            self.name_entry.delete(0, "end")
            messagebox.showinfo("Succes", msg)
            if self.source_mode == "image":
                self._process_static_image(frame)
        else:
            messagebox.showwarning("Eroare adăugare", msg)

    def delete_person(self):
        """Delete the selected or typed person and their embedding from the database."""
        name = self.name_entry.get().strip() or (self.selected_db_person or "")
        if not name:
            messagebox.showwarning("Eroare", "Selectează o persoană din listă sau scrie numele ei.")
            return

        if not messagebox.askyesno("Confirmare", f"Sigur vrei să ștergi persoana '{name}' din baza de date?"):
            return

        self._set_reference_image(None, "Poză\nBază de Date")

        with self.engine_lock:
            ok, msg = self.engine.delete_person(name)

        if ok:
            self._refresh_db_list()
            self.name_entry.delete(0, "end")
            messagebox.showinfo("Succes", msg)
            if self.source_mode == "image" and self.latest_raw_frame is not None:
                self._process_static_image(self.latest_raw_frame)
        else:
            messagebox.showwarning("Eroare ștergere", msg)

    def on_close(self):
        """Cancel scheduled UI callbacks, stop active streams, and close the window."""
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
        self._stop_stream()
        self.destroy()


if __name__ == "__main__":
    app = FaceRecognitionApp()
    app.mainloop()