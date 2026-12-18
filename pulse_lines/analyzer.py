"""Analizador FFT ligero con bandas normalizadas y suavizado de envolvente."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .audio import AudioData


def _smoothstep(edge0: float, edge1: float, value: float) -> float:
    amount = float(np.clip((value - edge0) / max(edge1 - edge0, 1e-9), 0.0, 1.0))
    return amount * amount * (3.0 - 2.0 * amount)


@dataclass(frozen=True)
class AudioBands:
    """Energía percibida de graves, medios y agudos, más transitorios."""

    bass: float
    mids: float
    highs: float
    bass_hit: float
    treble_hit: float
    impact: float = 0.0
    input_rms: float = 0.0
    input_dbfs: float = -120.0
    noise_floor_dbfs: float = -100.0
    audio_active: bool | None = None
    calibrating: bool = False


class SpectrumAnalyzer:
    """Calcula una FFT centrada en la posición actual del audio.

    La ventana Hann reduce los artefactos en los bordes. Una envolvente con ataque
    rápido y liberación lenta evita que la geometría tiemble entre fotogramas.
    """

    CALIBRATION_SECONDS = 1.25
    NOISE_ACTIVATE_MARGIN_DB = 10.0
    NOISE_RELEASE_MARGIN_DB = 6.0
    MIN_ACTIVATE_DBFS = -58.0
    MIN_RELEASE_DBFS = -64.0
    BAND_GATE_MARGIN_DB = 8.0
    BAND_LEAKAGE_REJECTION_DB = 40.0
    BAND_RANGE_DB = 30.0

    def __init__(self, audio: AudioData | None = None, fft_size: int = 4096,
                 sample_rate: int | None = None):
        if audio is None and (sample_rate is None or sample_rate <= 0):
            raise ValueError("Se requiere audio precargado o una frecuencia de muestreo válida.")
        self.samples = audio.samples if audio is not None else None
        self.sample_rate = audio.sample_rate if audio is not None else int(sample_rate)
        self.duration = audio.duration if audio is not None else 0.0
        self.fft_size = fft_size
        self.window = np.hanning(fft_size).astype(np.float32)
        self.window_sum = float(np.sum(self.window))
        self.frequencies = np.fft.rfftfreq(fft_size, 1.0 / self.sample_rate)
        self._bands = np.zeros(3, dtype=np.float32)
        self._previous = np.zeros(3, dtype=np.float32)
        self._noise_db = np.full(3, -100.0, dtype=np.float32)
        self._noise_floor_dbfs = -100.0
        self._calibration_elapsed = 0.0
        self._calibration_rms: list[float] = []
        self._calibration_bands: list[list[float]] = [[], [], []]
        self._calibrating = audio is None
        self._gate_active = False
        self._input_rms = 0.0
        self._input_dbfs = -120.0
        self._last_frame_rms = 0.0
        self._weights = self._make_band_weights()

    def _make_band_weights(self) -> tuple[np.ndarray, ...]:
        # La separación evita que el grave domine la lectura de medios y agudos.
        limits = ((35.0, 180.0), (180.0, 2200.0), (2200.0, min(15000.0, self.sample_rate / 2.0)))
        return tuple((self.frequencies >= low) & (self.frequencies < high) for low, high in limits)

    def _frame(self, time_seconds: float) -> np.ndarray:
        if self.samples is None:
            raise RuntimeError("Este analizador en vivo debe actualizarse con update_samples().")
        center = int((time_seconds % self.duration) * self.sample_rate)
        start = center - self.fft_size // 2
        indices = (np.arange(self.fft_size) + start) % self.samples.size
        raw_frame = self.samples[indices]
        self._last_frame_rms = float(np.sqrt(np.mean(raw_frame * raw_frame)))
        frame = raw_frame * self.window
        return np.abs(np.fft.rfft(frame)) * (2.0 / max(self.window_sum, 1.0))

    @staticmethod
    def _to_dbfs(amplitude: float) -> float:
        return float(20.0 * np.log10(max(float(amplitude), 1e-12)))

    def _finish_calibration(self) -> None:
        if not self._calibration_rms:
            return
        self._noise_floor_dbfs = float(np.clip(
            np.percentile(self._calibration_rms, 25.0), -100.0, -25.0))
        for index, samples in enumerate(self._calibration_bands):
            if samples:
                self._noise_db[index] = float(np.clip(np.percentile(samples, 25.0), -100.0, -25.0))
            samples.clear()
        self._calibration_rms.clear()
        self._calibrating = False

    def _update_gate(self, input_dbfs: float, band_dbfs: list[float], dt: float) -> bool:
        elapsed = min(max(dt, 0.0), 0.1)
        if self._calibrating:
            self._calibration_rms.append(input_dbfs)
            for index, value in enumerate(band_dbfs):
                self._calibration_bands[index].append(value)
            self._calibration_elapsed += elapsed
            if self._calibration_elapsed < self.CALIBRATION_SECONDS:
                return False
            self._finish_calibration()

        # Follow room-noise drift only while closed and near the measured floor.
        # A real signal freezes the estimate instead of being learned as noise.
        noise_target = float(np.clip(input_dbfs, -100.0, -25.0))
        if not self._gate_active and input_dbfs <= self._noise_floor_dbfs + 3.0:
            tau = 1.4 if noise_target < self._noise_floor_dbfs else 8.0
            amount = 1.0 - np.exp(-elapsed / tau) if elapsed else 0.0
            self._noise_floor_dbfs += (noise_target - self._noise_floor_dbfs) * amount
            for index, value in enumerate(band_dbfs):
                if value <= float(self._noise_db[index]) + 3.0:
                    target = float(np.clip(value, -100.0, -25.0))
                    self._noise_db[index] += (target - self._noise_db[index]) * amount

        activate_db = max(self._noise_floor_dbfs + self.NOISE_ACTIVATE_MARGIN_DB,
                          self.MIN_ACTIVATE_DBFS)
        release_db = max(self._noise_floor_dbfs + self.NOISE_RELEASE_MARGIN_DB,
                         self.MIN_RELEASE_DBFS)
        if self._gate_active:
            if input_dbfs < release_db:
                self._gate_active = False
        elif input_dbfs >= activate_db:
            self._gate_active = True
        return self._gate_active

    def _normalise_amplitudes(self, amplitudes: list[float], sensitivity: float,
                              gate_active: bool, input_dbfs: float) -> np.ndarray:
        """Map bands above their calibrated noise floor without lifting noise."""
        levels = np.zeros(3, dtype=np.float32)
        if not gate_active or self._calibrating:
            return levels
        for index, amplitude in enumerate(amplitudes):
            db = self._to_dbfs(amplitude * sensitivity)
            gate_db = max(float(self._noise_db[index]) + self.BAND_GATE_MARGIN_DB,
                          input_dbfs - self.BAND_LEAKAGE_REJECTION_DB)
            levels[index] = _smoothstep(gate_db, gate_db + self.BAND_RANGE_DB, db)

        return levels

    def update(self, time_seconds: float, dt: float) -> AudioBands:
        spectrum = self._frame(time_seconds)
        return self._update_spectrum(spectrum, dt, input_rms=self._last_frame_rms)

    def update_samples(self, samples: np.ndarray, dt: float, sensitivity: float = 1.0) -> AudioBands:
        """Analiza una ventana reciente capturada en vivo, sin bloquear la captura."""
        frame = np.asarray(samples, dtype=np.float32).reshape(-1)
        if frame.size == 0:
            frame = np.zeros(self.fft_size, dtype=np.float32)
        elif frame.size < self.fft_size:
            padded = np.zeros(self.fft_size, dtype=np.float32)
            padded[-frame.size:] = frame
            frame = padded
        elif frame.size > self.fft_size:
            frame = frame[-self.fft_size:]
        input_rms = float(np.sqrt(np.mean(frame * frame)))
        spectrum = np.abs(np.fft.rfft(frame * self.window)) * (2.0 / max(self.window_sum, 1.0))
        return self._update_spectrum(spectrum, dt, sensitivity, input_rms)

    def _update_spectrum(self, spectrum: np.ndarray, dt: float,
                         sensitivity: float = 1.0,
                         input_rms: float | None = None) -> AudioBands:
        amplitudes = []
        for mask in self._weights:
            if np.any(mask):
                # La suma de potencias da una medida similar al RMS de la banda.
                amplitudes.append(float(np.sqrt(np.sum(spectrum[mask] ** 2) * 0.5)))
            else:
                amplitudes.append(0.0)

        if input_rms is None:
            input_rms = float(np.sqrt(np.sum(spectrum ** 2) * 0.5))
        self._input_rms = max(0.0, float(input_rms))
        self._input_dbfs = self._to_dbfs(self._input_rms)
        band_dbfs = [self._to_dbfs(amplitude) for amplitude in amplitudes]
        gate_active = self._update_gate(self._input_dbfs, band_dbfs, dt)
        raw = self._normalise_amplitudes(amplitudes, sensitivity, gate_active, self._input_dbfs)
        if gate_active:
            activate_db = max(self._noise_floor_dbfs + self.NOISE_ACTIVATE_MARGIN_DB,
                              self.MIN_ACTIVATE_DBFS)
            release_db = max(self._noise_floor_dbfs + self.NOISE_RELEASE_MARGIN_DB,
                             self.MIN_RELEASE_DBFS)
            gate_strength = _smoothstep(release_db, activate_db + 12.0, self._input_dbfs)
            raw *= gate_strength
        self._previous[:] = self._bands
        # La escena se encarga de la liberación lenta de los pétalos.
        attack = 1.0 - np.exp(-max(dt, 0.0) / 0.035)
        release = 1.0 - np.exp(-max(dt, 0.0) / 0.140)
        coeff = np.where(raw > self._bands, attack, release)
        self._bands += (raw - self._bands) * coeff
        if not gate_active or self._calibrating:
            self._bands.fill(0.0)

        bass_hit = float(np.clip((self._bands[0] - self._previous[0]) * 5.5, 0.0, 1.0))
        treble_hit = float(np.clip((self._bands[2] - self._previous[2]) * 7.0, 0.0, 1.0))
        energy_rise = max(0.0, float(np.mean(self._bands - self._previous)))
        impact = float(np.clip(max(bass_hit, treble_hit, energy_rise * 4.5), 0.0, 1.0))
        return AudioBands(float(self._bands[0]), float(self._bands[1]), float(self._bands[2]),
                          bass_hit, treble_hit, impact, self._input_rms, self._input_dbfs,
                          self._noise_floor_dbfs, gate_active, self._calibrating)
