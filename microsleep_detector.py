import os
import sys
import warnings

# Menekan spam log dari TensorFlow, MediaPipe, dan OpenCV sebelum memuat modul
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
os.environ["OPENCV_VIDEOIO_DEBUG"] = "0"

# Mengabaikan peringatan deprecation/warning standar Python (seperti protobuf & urllib3)
warnings.filterwarnings("ignore")

import cv2
import mediapipe as mp
import numpy as np
import time
import collections
import threading
import argparse
from audio_generator import generate_alert_wav
from alarm_system import AlarmSystem

# Threshold Konfigurasi
EAR_THRESHOLD = 0.21         # Batas EAR di bawah ini dianggap mata tertutup
MICROSLEEP_DURATION_THRESHOLD = 1.0  # Durasi mata tertutup dalam detik untuk memicu alarm (1.0 - 2.0s)

# Global variables
ear_history = collections.deque(maxlen=100) # Untuk menampilkan grafik
fps_start_time = 0
fps_counter = 0
fps = 0.0

class FaceTracker:
    """
    Melacak koordinat wajah secara persisten antar frame menggunakan algoritma centroid jarak Euclidean.
    Mendukung tracking individu untuk kedipan mata dan microsleep timer masing-masing wajah.
    """
    def __init__(self):
        # Dict: { face_id: {"closed_start_time": float/None, "is_blinking": bool, "blink_count": int, "last_center": (x, y), "last_active": float} }
        self.faces = {}
        self.next_id = 1
        
    def update(self, current_centers):
        now = time.time()
        updated_faces = {}
        assigned_ids = []
        
        for cx, cy in current_centers:
            best_id = None
            min_dist = 180.0  # Batas jarak piksel maksimum untuk mendeteksi wajah yang sama
            
            # Cari wajah terdaftar yang paling dekat koordinatnya
            for fid, state in self.faces.items():
                if fid in updated_faces:
                    continue
                lx, ly = state["last_center"]
                dist = np.hypot(cx - lx, cy - ly)
                if dist < min_dist:
                    min_dist = dist
                    best_id = fid
                    
            if best_id is not None:
                # Update status wajah yang sudah terdaftar
                updated_faces[best_id] = self.faces[best_id]
                updated_faces[best_id]["last_center"] = (cx, cy)
                updated_faces[best_id]["last_active"] = now
                assigned_ids.append(best_id)
            else:
                # Daftarkan wajah baru
                fid = self.next_id
                self.next_id += 1
                updated_faces[fid] = {
                    "closed_start_time": None,
                    "is_blinking": False,
                    "blink_count": 0,
                    "last_center": (cx, cy),
                    "last_active": now
                }
                assigned_ids.append(fid)
                
        # Pertahankan data wajah lama yang sempat absen (misal terhalang tangan sementara) maksimal 3 detik
        for fid, state in self.faces.items():
            if fid not in updated_faces:
                if now - state["last_active"] <= 3.0:
                    updated_faces[fid] = state
                    
        self.faces = updated_faces
        return assigned_ids

def calculate_ear(eye_points):
    """
    Menghitung Eye Aspect Ratio (EAR) menggunakan rumus Euclidean Distance.
    """
    p1, p2, p3, p4, p5, p6 = [np.array(pt) for pt in eye_points]
    
    # Jarak vertikal antara kelopak mata atas dan bawah
    v1 = np.linalg.norm(p2 - p6)
    v2 = np.linalg.norm(p3 - p5)
    
    # Jarak horizontal antara sudut mata kiri dan kanan
    h = np.linalg.norm(p1 - p4)
    
    # Rumus EAR
    ear = (v1 + v2) / (2.0 * h)
    return ear

def draw_glass_panel(img, x, y, w, h, bg_color=(20, 20, 20), alpha=0.6, border_color=(80, 80, 80)):
    """
    Menggambar panel dengan efek Glassmorphism transparan.
    """
    y_start, y_end = max(0, y), min(img.shape[0], y+h)
    x_start, x_end = max(0, x), min(img.shape[1], x+w)
    
    if y_end > y_start and x_end > x_start:
        sub_img = img[y_start:y_end, x_start:x_end]
        rect = np.zeros_like(sub_img, dtype=np.uint8)
        rect[:] = bg_color
        
        # Blend area asli dengan background gelap
        blended = cv2.addWeighted(sub_img, 1.0 - alpha, rect, alpha, 0)
        img[y_start:y_end, x_start:x_end] = blended
        
        # Gambar border luar
        cv2.rectangle(img, (x_start, y_start), (x_end, y_end), border_color, 1, lineType=cv2.LINE_AA)

def draw_ear_graph(img, x, y, w, h, history, threshold, bg_color=(15, 15, 15), alpha=0.75):
    """
    Menggambar grafik fluktuasi EAR real-time yang estetis.
    """
    # Gambar panel background
    draw_glass_panel(img, x, y, w, h, bg_color=bg_color, alpha=alpha, border_color=(50, 50, 50))
    
    # Gambar garis kisi-kisi (Grid Lines)
    for i in range(1, 4):
        gy = int(y + i * (h / 4))
        cv2.line(img, (x + 5, gy), (x + w - 5, gy), (40, 40, 40), 1, lineType=cv2.LINE_AA)
        
    if len(history) < 2:
        return
        
    # Fungsi pembantu untuk memetakan EAR (0.10 sampai 0.35) ke koordinat Y panel
    def ear_to_y(val):
        norm = (val - 0.10) / (0.35 - 0.10)
        norm = np.clip(norm, 0.0, 1.0)
        return int(y + h - 12 - norm * (h - 24))
        
    # Gambar garis Threshold EAR (Merah Neon)
    thresh_y = ear_to_y(threshold)
    cv2.line(img, (x + 10, thresh_y), (x + w - 10, thresh_y), (0, 0, 255), 1, cv2.LINE_8)
    cv2.putText(img, f"THRESH ({threshold:.2f})", (x + 15, thresh_y - 4), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 255), 1, cv2.LINE_AA)
                
    # Petakan titik-titik data EAR
    points = []
    step = (w - 20) / (history.maxlen - 1)
    
    for idx, ear_val in enumerate(history):
        px = int(x + 10 + idx * step)
        py = ear_to_y(ear_val)
        points.append((px, py))
        
    # Hubungkan titik-titik dengan garis warna-warni dinamis
    for i in range(len(points) - 1):
        val = history[i]
        # Transisi warna: Hijau -> Oranye -> Merah
        if val >= threshold:
            color = (0, 255, 0)       # Hijau Neon
        elif val >= threshold - 0.03:
            color = (0, 140, 255)     # Oranye Neon
        else:
            color = (0, 0, 255)       # Merah
            
        cv2.line(img, points[i], points[i+1], color, 2, lineType=cv2.LINE_AA)

def draw_eye_contour(img, pts, color=(0, 255, 0)):
    """
    Menggambar garis neon mengelilingi mata dan titik-titiknya.
    """
    pts_arr = np.array(pts, dtype=np.int32)
    # Gambar garis luar mata
    cv2.polylines(img, [pts_arr], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)
    # Gambar titik landmark
    for pt in pts_arr:
        cv2.circle(img, tuple(pt), 2, color, -1, lineType=cv2.LINE_AA)

def main():
    global fps, fps_counter, fps_start_time
    
    # Parse argumen untuk memilih kamera bawaan laptop atau HP
    parser = argparse.ArgumentParser(description="Antigravity Microsleep Detector")
    parser.add_argument("--camera", type=int, default=0, help="Indeks kamera yang akan digunakan (default: 0)")
    args = parser.parse_args()
    camera_index = args.camera
    
    # 1. Pastikan alarm audio terbuat
    generate_alert_wav("alert.wav")
    
    # Inisialisasi alarm
    alarm = AlarmSystem("alert.wav")
    
    # Inisialisasi tracker wajah
    tracker = FaceTracker()
    
    # 2. Inisialisasi Kamera Webcam
    print(f"Membuka kamera (Indeks: {camera_index})...")
    cap = cv2.VideoCapture(camera_index)
    
    # Coba set resolusi HD (720p) agar HUD terlihat tajam
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Baca satu frame untuk mendapatkan resolusi riil kamera
    ret, test_frame = cap.read()
    if not ret:
        print(f"Error: Tidak dapat mengakses kamera pada indeks {camera_index}.")
        print("Mencoba menggunakan indeks kamera alternatif 0...")
        camera_index = 0
        cap = cv2.VideoCapture(camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        ret, test_frame = cap.read()
        if not ret:
            print("Error: Tidak ada webcam terdeteksi.")
            return
        
    frame_h, frame_w = test_frame.shape[:2]
    print(f"Kamera terhubung dengan resolusi riil: {frame_w}x{frame_h}")
    
    # 3. Inisialisasi MediaPipe Face Mesh dengan dukungan MULTI-FACE (maksimal 4 wajah)
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=4, # <--- Diubah untuk mendeteksi hingga 4 orang sekaligus
        refine_landmarks=True,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )
    
    # Status global & timer
    alarm_active = False
    fps_start_time = time.time()
    
    print("\n=======================================================")
    print("  ANTIGRAVITY MULTI-USER MICROSLEEP RADAR SYSTEM AKTIF  ")
    print("  Mendukung deteksi hingga 4 orang secara real-time!   ")
    print("  Tekan 'c' untuk beralih kamera (Indeks Kamera Baru). ")
    print("  Tekan 'q' di jendela kamera untuk keluar.           ")
    print("=======================================================\n")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Flip secara horizontal untuk efek cermin yang nyaman bagi pengguna
        frame = cv2.flip(frame, 1)
        
        # Ubah BGR ke RGB untuk pemrosesan MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        
        # Inisialisasi state default frame saat ini
        face_detected = False
        any_microsleep = False
        any_drowsing = False
        
        face_data_list = []
        current_centers = []
        
        if results.multi_face_landmarks:
            face_detected = True
            
            # --- TAHAP 1: Kumpulkan Koordinat Semua Wajah yang Terdeteksi ---
            for face_landmarks in results.multi_face_landmarks:
                landmarks = face_landmarks.landmark
                mesh_coords = []
                for lm in landmarks:
                    cx_lm = int(lm.x * frame_w)
                    cy_lm = int(lm.y * frame_h)
                    mesh_coords.append((cx_lm, cy_lm))
                    
                left_eye_indices = [362, 385, 386, 263, 374, 380]
                right_eye_indices = [33, 160, 159, 133, 145, 153]
                
                left_eye_pts = [mesh_coords[i] for i in left_eye_indices]
                right_eye_pts = [mesh_coords[i] for i in right_eye_indices]
                
                # Hitung EAR untuk mata kiri & kanan
                left_ear = calculate_ear(left_eye_pts)
                right_ear = calculate_ear(right_eye_pts)
                avg_ear = (left_ear + right_ear) / 2.0
                
                # Hitung titik tengah mata sebagai penanda wajah (centroid)
                eye_pts = left_eye_pts + right_eye_pts
                fcx = int(np.mean([pt[0] for pt in eye_pts]))
                fcy = int(np.mean([pt[1] for pt in eye_pts]))
                current_centers.append((fcx, fcy))
                
                face_data_list.append({
                    "left_eye_pts": left_eye_pts,
                    "right_eye_pts": right_eye_pts,
                    "center": (fcx, fcy),
                    "ear": avg_ear
                })
                
            # --- TAHAP 2: Update Tracker Wajah Persisten ---
            face_ids = tracker.update(current_centers)
            
            # --- TAHAP 3: Proses Setiap Individu secara Mandiri ---
            for idx, fid in enumerate(face_ids):
                data = face_data_list[idx]
                left_eye_pts = data["left_eye_pts"]
                right_eye_pts = data["right_eye_pts"]
                fcx, fcy = data["center"]
                avg_ear = data["ear"]
                
                # Ambil state khusus wajah ini dari tracker
                state = tracker.faces[fid]
                
                face_status = "AMAN"
                face_color = (0, 255, 0) # Hijau Neon default
                
                if avg_ear < EAR_THRESHOLD:
                    # Mata wajah tertutup
                    if state["closed_start_time"] is None:
                        state["closed_start_time"] = time.time()
                        state["is_blinking"] = True
                    else:
                        closed_duration = time.time() - state["closed_start_time"]
                        
                        if closed_duration >= MICROSLEEP_DURATION_THRESHOLD:
                            face_status = "MICROSLEEP!"
                            face_color = (0, 0, 255) # Merah Neon
                            state["is_blinking"] = False
                            any_microsleep = True
                        else:
                            face_status = "MENGANTUK"
                            face_color = (0, 140, 255) # Oranye Neon
                            any_drowsing = True
                else:
                    # Mata wajah terbuka
                    if state["closed_start_time"] is not None:
                        closed_duration = time.time() - state["closed_start_time"]
                        
                        # Hitung sebagai kedipan normal jika cepat
                        if closed_duration < MICROSLEEP_DURATION_THRESHOLD and state["is_blinking"]:
                            state["blink_count"] += 1
                            
                        state["closed_start_time"] = None
                        state["is_blinking"] = False
                
                # Gambar kontur mata neon spesifik wajah
                draw_eye_contour(frame, left_eye_pts, face_color)
                draw_eye_contour(frame, right_eye_pts, face_color)
                
                # Gambar HUD melayang (Floating Tag) di atas wajah
                # 1. Kotak status transparan mini
                tag_w, tag_h = 135, 34
                tx, ty = fcx - (tag_w // 2), fcy - 60
                draw_glass_panel(frame, tx, ty, tag_w, tag_h, bg_color=(15,15,15), alpha=0.6, border_color=face_color)
                
                # 2. Teks ID & Status
                cv2.putText(frame, f"USER #{fid} | {face_status}", (tx + 8, ty + 14), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, face_color, 1, cv2.LINE_AA)
                cv2.putText(frame, f"EAR: {avg_ear:.2f} | B: {state['blink_count']}", (tx + 8, ty + 27), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 200, 200), 1, cv2.LINE_AA)
                
            # --- TAHAP 4: Atur Jalannya Alarm secara Global ---
            if any_microsleep:
                if not alarm_active:
                    alarm_active = True
                    alarm.start()
            else:
                if alarm_active:
                    alarm_active = False
                    alarm.stop()
                    
            # Tentukan nilai minimum EAR yang terdeteksi di frame untuk diplot ke grafik
            min_ear = min([d["ear"] for d in face_data_list])
            ear_history.append(min_ear)
            
        else:
            # Wajah tidak terdeteksi sama sekali
            if alarm_active:
                alarm_active = False
                alarm.stop()
                
            # Isi history dengan nilai aman agar grafik tidak kosong
            ear_history.append(0.28)
            
        # --- UI OVERLAY & RENDERING HUD ---
        # 1. Peringatan Layar Penuh saat Microsleep (Visual Alert Flashing)
        if any_microsleep:
            # Efek pulsing frame border merah neon
            pulse = int((np.sin(time.time() * 18) + 1.0) * 127) # 0 to 254
            cv2.rectangle(frame, (0, 0), (frame_w, frame_h), (0, 0, pulse), 16)
            
            # Text Peringatan Besar di Tengah Layar
            alert_text = "!!! WARNING: MICROSLEEP DETECTED !!!"
            t_size = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)[0]
            tx = (frame_w - t_size[0]) // 2
            ty = (frame_h + t_size[1]) // 2 - 50
            
            # Panel merah transparan untuk teks alert
            draw_glass_panel(frame, tx - 30, ty - t_size[1] - 30, t_size[0] + 60, t_size[1] + 60, 
                             bg_color=(0, 0, 50), alpha=0.7, border_color=(0, 0, 255))
            cv2.putText(frame, alert_text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3, cv2.LINE_AA)
            
        # 2. Panel Top HUD (Judul dan Status Global)
        draw_glass_panel(frame, 20, 20, frame_w - 40, 50, bg_color=(15, 15, 15), alpha=0.6, border_color=(50, 50, 50))
        
        # Teks Judul
        cv2.putText(frame, "ANTIGRAVITY // MULTI-USER MICROSLEEP RADAR", (40, 52), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
                    
        # FPS Tracker
        fps_counter += 1
        elapsed_time = time.time() - fps_start_time
        if elapsed_time > 1.0:
            fps = fps_counter / elapsed_time
            fps_counter = 0
            fps_start_time = time.time()
            
        cv2.putText(frame, f"FPS: {fps:.1f}", (frame_w - 150, 52), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
                    
        # 3. Panel Telemetry Samping (Status Pengguna & Data EAR)
        # Koordinat: x=20, y=90, lebar=260, tinggi = tinggi layar - 240
        tele_h = frame_h - 240
        draw_glass_panel(frame, 20, 90, 260, tele_h, bg_color=(20, 20, 20), alpha=0.65, border_color=(60, 60, 60))
        
        # Header Telemetry
        cv2.putText(frame, "TELEMETRI MONITOR", (40, 120), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 255, 120), 1, cv2.LINE_AA)
        cv2.line(frame, (35, 130), (245, 130), (50, 50, 50), 1, cv2.LINE_AA)
        
        # Info Jumlah Wajah Aktif
        active_count = len(current_centers)
        cv2.putText(frame, f"WAJAH TERDETEKSI: {active_count}", (40, 155), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255) if active_count > 0 else (120, 120, 120), 1, cv2.LINE_AA)
        
        # Visual Status Radar Global
        global_status = "AMAN"
        global_color = (0, 255, 0)
        if any_microsleep:
            global_status = "MICROSLEEP!"
            global_color = (0, 0, 255)
        elif any_drowsing:
            global_status = "MENGANTUK"
            global_color = (0, 140, 255)
        elif not face_detected:
            global_status = "NO WAJAH"
            global_color = (0, 255, 255)
            
        cv2.putText(frame, "STATUS RADAR:", (40, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(frame, global_status, (155, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.5, global_color, 2, cv2.LINE_AA)
        
        # Divider list pengguna
        cv2.line(frame, (35, 215), (245, 215), (45, 45, 45), 1, cv2.LINE_AA)
        cv2.putText(frame, "DAFTAR USER MELAYANG:", (40, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 255, 120), 1, cv2.LINE_AA)
        
        # Loop untuk menampilkan daftar status & kedipan pengguna yang terdaftar di tracker
        y_offset = 265
        tracked_faces = list(tracker.faces.items())
        
        # Tampilkan maksimal 4 wajah yang terdaftar di side panel agar pas dengan visual layout
        for fid, state in tracked_faces[:4]:
            closed_sec = 0.0
            if state["closed_start_time"] is not None:
                closed_sec = time.time() - state["closed_start_time"]
                
            # Kalkulasi status visual user
            if closed_sec >= MICROSLEEP_DURATION_THRESHOLD:
                u_status = "SLEEP"
                u_color = (0, 0, 255)
            elif closed_sec > 0:
                u_status = "KANTUK"
                u_color = (0, 140, 255)
            else:
                u_status = "OK"
                u_color = (0, 255, 0)
                
            # Render label nama & status list
            cv2.putText(frame, f"User #{fid}:", (40, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1, cv2.LINE_AA)
            cv2.putText(frame, u_status, (110, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.42, u_color, 1, cv2.LINE_AA)
            cv2.putText(frame, f"Kedip: {state['blink_count']}", (175, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)
            
            y_offset += 25
            
        # Footer Telemetry (Indikator Deteksi Wajah)
        sensor_status = "AKTIF" if face_detected else "STANDBY"
        sensor_color = (0, 255, 0) if face_detected else (0, 255, 255)
        cv2.putText(frame, "RADAR MATA:", (40, tele_h + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.circle(frame, (230, tele_h + 60), 5, sensor_color, -1, cv2.LINE_AA)
        cv2.putText(frame, sensor_status, (135, tele_h + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.42, sensor_color, 1, cv2.LINE_AA)
        
        # 4. Panel Grafik EAR Bawah Layar
        # Menampilkan EAR terkecil (orang paling mengantuk) agar grafik responsif mendeteksi bahaya secara instan
        draw_ear_graph(frame, 20, frame_h - 130, frame_w - 40, 110, ear_history, EAR_THRESHOLD)
        
        # Tampilkan frame
        cv2.imshow("ANTIGRAVITY // Microsleep Radar System", frame)
        
        # Penanganan tombol keyboard
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            print("\n[INFO] Mengganti kamera...")
            original_camera_index = camera_index
            
            # Cari kamera alternatif (0, 1, atau 2)
            success = False
            for offset in [1, 2]:
                next_index = (original_camera_index + offset) % 3
                print(f"[INFO] Mencoba membuka kamera indeks {next_index}...")
                
                # Release cap lama terlebih dahulu agar device tidak sibuk
                cap.release()
                cap = cv2.VideoCapture(next_index)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                
                ret, test_frame = cap.read()
                if ret:
                    camera_index = next_index
                    frame_h, frame_w = test_frame.shape[:2]
                    print(f"[INFO] Kamera baru terhubung dengan resolusi riil: {frame_w}x{frame_h}")
                    fps_start_time = time.time()
                    fps_counter = 0
                    success = True
                    break
                else:
                    print(f"[WARNING] Gagal membuka kamera indeks {next_index}.")
            
            # Jika semua kamera alternatif gagal, kembalikan ke kamera semula
            if not success:
                print(f"[WARNING] Tidak ada kamera lain yang terdeteksi. Kembali menggunakan kamera awal (Indeks {original_camera_index})...")
                cap.release()
                cap = cv2.VideoCapture(original_camera_index)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                ret, test_frame = cap.read()
                if ret:
                    frame_h, frame_w = test_frame.shape[:2]
                    fps_start_time = time.time()
                    fps_counter = 0
                else:
                    print("[ERROR] Fatal: Kamera awal pun gagal dibuka kembali.")
            
    # Membersihkan resource setelah selesai
    print("\nMenonaktifkan sensor dan menutup sistem...")
    alarm.stop()
    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    print("Sistem Microsleep Radar berhasil dihentikan. Sampai jumpa!")

if __name__ == "__main__":
    main()
