import wave
import struct
import math
import os

def generate_alert_wav(filepath="alert.wav", duration=1.5, sample_rate=44100):
    """
    Generates a high-tech dual-tone pulsing alert sound in WAV format.
    No external dependencies required (uses built-in wave and struct).
    """
    if os.path.exists(filepath):
        print(f"Alert sound already exists at '{filepath}'")
        return
    
    print(f"Generating new alert sound at '{filepath}'...")
    num_samples = int(duration * sample_rate)
    
    with wave.open(filepath, 'w') as wav_file:
        # Mono channel, 2 bytes (16-bit) depth, sample_rate
        wav_file.setparams((1, 2, sample_rate, num_samples, 'NONE', 'not compressed'))
        
        for i in range(num_samples):
            t = float(i) / sample_rate
            
            # Pulse pattern: 0.15 seconds sound, 0.10 seconds silence
            pulse_period = 0.25
            is_playing = (t % pulse_period) < 0.15
            
            if is_playing:
                # Dual-frequency warning: 2200 Hz and 1800 Hz (very urgent!)
                f1 = 2200.0
                f2 = 1800.0
                
                # Combine two sine waves and normalize amplitude
                val = 0.5 * math.sin(2 * math.pi * f1 * t) + 0.5 * math.sin(2 * math.pi * f2 * t)
                
                # Apply a slight fade-in/fade-out envelope to the pulse to avoid clicks
                pulse_t = t % pulse_period
                envelope = 1.0
                if pulse_t < 0.01:
                    envelope = pulse_t / 0.01  # Fade in
                elif pulse_t > 0.14:
                    envelope = (0.15 - pulse_t) / 0.01  # Fade out
                    
                sample = int(val * envelope * 20000)  # Safe peak amplitude for 16-bit
            else:
                sample = 0
                
            # Pack sample as 16-bit little-endian integer
            data = struct.pack('<h', sample)
            wav_file.writeframesraw(data)
            
    print("Alert sound generated successfully.")

if __name__ == "__main__":
    generate_alert_wav()
