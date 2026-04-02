
import numpy as np
import io
import wave
import pygame

def _tone_wav_bytes(freq=880, seconds=0.7, samplerate=44100, volume=0.5):
    t = np.linspace(0, seconds, int(samplerate*seconds), False)
    tone = (np.sin(2*np.pi*freq*t) * volume * 32767).astype(np.int16)
    # Create WAV in-memory
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(samplerate)
        wf.writeframes(tone.tobytes())
    return buf.getvalue()

def generate_alert_bytes():
    # simple two-beep pattern
    a = _tone_wav_bytes(880, 0.4)
    b = _tone_wav_bytes(660, 0.4)
    return a + b

def play_with_pygame(wav_bytes: bytes):
    # Optional: attempt local playback (may not work in some headless envs)
    try:
        pygame.mixer.init()
        sound = pygame.mixer.Sound(buffer=wav_bytes)
        sound.play()
    except Exception:
        pass  # ignore errors in headless/limited environments
