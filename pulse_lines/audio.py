"""Carga y reproducción opcional de archivos WAV."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygame


@dataclass(frozen=True)
class AudioData:
    """Muestras mono para el analizador y metadatos del archivo."""

    samples: np.ndarray
    sample_rate: int
    duration: float
    label: str


def _decode_pcm(raw: bytes, sample_width: int) -> np.ndarray:
    """Convierte PCM WAV entero de 8, 16, 24 o 32 bits a float32 [-1, 1]."""
    if sample_width == 1:
        # PCM de 8 bits WAV es unsigned, con el silencio en 128.
        values = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        return (values - 128.0) / 128.0
    if sample_width == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if sample_width == 3:
        # wave no ofrece dtype int24; extiende el signo manualmente.
        triples = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        packed = (triples[:, 0].astype(np.int32)
                  | (triples[:, 1].astype(np.int32) << 8)
                  | (triples[:, 2].astype(np.int32) << 16))
        signed = (packed ^ 0x800000) - 0x800000
        return signed.astype(np.float32) / 8388608.0
    if sample_width == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    raise ValueError(f"WAV PCM de {sample_width * 8} bits no compatible.")


def load_wav(path: str | Path) -> AudioData:
    """Lee un WAV PCM y mezcla sus canales para el análisis espectral."""
    file_path = Path(path).expanduser().resolve()
    with wave.open(str(file_path), "rb") as wav:
        if wav.getcomptype() != "NONE":
            raise ValueError("El WAV debe usar PCM sin compresión.")
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        frames = wav.getnframes()
        sample_width = wav.getsampwidth()
        raw = wav.readframes(frames)

    decoded = _decode_pcm(raw, sample_width)
    if channels > 1:
        decoded = decoded.reshape(-1, channels).mean(axis=1)
    decoded = np.ascontiguousarray(decoded, dtype=np.float32)
    if decoded.size == 0 or sample_rate <= 0:
        raise ValueError("El WAV no contiene audio válido.")
    return AudioData(decoded, sample_rate, decoded.size / sample_rate, file_path.name)


class AudioPlayer:
    """Reproduce un WAV opcional y ofrece el tiempo actual al analizador."""

    def __init__(self, audio: AudioData, path: str):
        self.audio = audio
        self._path = path
        self._paused = False
        self._position = 0.0
        self._started_at = 0.0

    @classmethod
    def from_wav(cls, path: str | Path) -> "AudioPlayer":
        audio = load_wav(path)
        return cls(audio, path=str(Path(path).expanduser().resolve()))

    def play(self) -> None:
        """Inicia o reanuda la reproducción en bucle."""
        if self._paused:
            pygame.mixer.music.unpause()
            self._started_at = pygame.time.get_ticks() / 1000.0 - self._position
            self._paused = False
            return
        # El decodificador de pygame reproduce el archivo; wave ya suministró las muestras FFT.
        pygame.mixer.music.load(self._path)
        pygame.mixer.music.play(loops=-1)
        self._position = 0.0
        self._started_at = pygame.time.get_ticks() / 1000.0

    def pause(self) -> None:
        if self._paused:
            return
        self._position = self.current_time()
        pygame.mixer.music.pause()
        self._paused = True

    def current_time(self) -> float:
        if self._paused:
            return self._position
        elapsed = pygame.time.get_ticks() / 1000.0 - self._started_at
        return elapsed % max(self.audio.duration, 1e-6)

    def stop(self) -> None:
        """Detiene la reproducción WAV."""
        pygame.mixer.music.stop()
        self._paused = False

    @property
    def paused(self) -> bool:
        return self._paused
