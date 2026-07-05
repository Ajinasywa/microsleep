import subprocess
import threading
import pygame
import time
import os

class AlarmSystem:
    def __init__(self, sound_path="alert.wav"):
        self.sound_path = sound_path
        self.pygame_enabled = False
        self.channel = None
        self.sound = None
        
        # Coba inisialisasi pygame mixer secara aman
        try:
            pygame.mixer.init()
            if os.path.exists(self.sound_path):
                self.sound = pygame.mixer.Sound(self.sound_path)
                self.pygame_enabled = True
                print("AlarmSystem: Berhasil terinisialisasi menggunakan PyGame Mixer.")
        except Exception as e:
            print(f"AlarmSystem: PyGame Mixer gagal diinisialisasi ({e}). Menggunakan fallback 'afplay' bawaan macOS.")
            
        self.sound_process = None
        self.is_playing = False
        self._lock = threading.Lock()
        
    def start(self):
        with self._lock:
            if self.is_playing:
                return
            
            self.is_playing = True
            
            # Jika pygame Mixer aktif sebelumnya tetapi sound belum ter-load (karena file baru dibuat saat startup)
            if self.pygame_enabled and self.sound is None and os.path.exists(self.sound_path):
                try:
                    self.sound = pygame.mixer.Sound(self.sound_path)
                except Exception as e:
                    print(f"Gagal me-load file sound di PyGame: {e}. Beralih ke fallback.")
                    self.pygame_enabled = False
                    
            if self.pygame_enabled and self.sound:
                try:
                    self.channel = self.sound.play(loops=-1) # Putar berulang tanpa henti (infinite loop)
                except Exception as e:
                    print(f"Error pemutaran PyGame: {e}. Menggunakan fallback afplay...")
                    self._start_afplay_fallback()
            else:
                self._start_afplay_fallback()
                
    def _start_afplay_fallback(self):
        # macOS built-in afplay dijalankan di background thread agar tidak memblokir kamera
        self.thread = threading.Thread(target=self._run_afplay_loop, daemon=True)
        self.thread.start()
                
    def _run_afplay_loop(self):
        while self.is_playing:
            if not os.path.exists(self.sound_path):
                time.sleep(0.1)
                continue
                
            self.sound_process = subprocess.Popen(
                ["afplay", self.sound_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            # Tunggu proses selesai atau sampai ada perintah stop
            while self.sound_process.poll() is None:
                time.sleep(0.05)
                if not self.is_playing:
                    try:
                        self.sound_process.terminate()
                        self.sound_process.wait()
                    except:
                        pass
                    break
                    
    def stop(self):
        with self._lock:
            if not self.is_playing:
                return
            
            self.is_playing = False
            if self.pygame_enabled and self.sound:
                try:
                    self.sound.stop()
                except:
                    pass
            else:
                if self.sound_process:
                    try:
                        self.sound_process.terminate()
                        self.sound_process.wait()
                    except:
                        pass
                    self.sound_process = None
