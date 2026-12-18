"""Synthetic end-to-end checks for AudioBloom's calibrated audio response."""

from __future__ import annotations

import os
from types import SimpleNamespace
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
from unittest.mock import patch

from pulse_lines.analyzer import SpectrumAnalyzer
from pulse_lines.audio_bloom import AudioBloomVisualizer
from pulse_lines.capture import AudioSource, _sounddevice_sources, discover_audio_sources


RATE = 48_000
FFT_SIZE = 4096
DT = 1.0 / 60.0
STEP = int(RATE * DT)
CALIBRATION_FRAMES = 90


class AudioBloomAudioResponseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        pygame.display.init()
        pygame.display.set_mode((1, 1))

    @classmethod
    def tearDownClass(cls) -> None:
        pygame.display.quit()

    def _scene(self) -> tuple[SpectrumAnalyzer, AudioBloomVisualizer, pygame.Surface]:
        return (SpectrumAnalyzer(sample_rate=RATE, fft_size=FFT_SIZE),
                AudioBloomVisualizer((640, 480), seed=47), pygame.Surface((640, 480)))

    @staticmethod
    def _tone(frequency: float, amplitude: float, frame_number: int) -> np.ndarray:
        samples = np.arange(FFT_SIZE, dtype=np.float32) + frame_number * STEP
        return amplitude * np.sin(2.0 * np.pi * frequency * samples / RATE)

    @staticmethod
    def _white_noise(rng: np.random.Generator, rms: float) -> np.ndarray:
        samples = rng.standard_normal(FFT_SIZE).astype(np.float32)
        samples -= float(np.mean(samples))
        samples *= rms / max(float(np.sqrt(np.mean(samples * samples))), 1e-12)
        return samples

    def _feed(self, analyzer: SpectrumAnalyzer, visual: AudioBloomVisualizer,
              screen: pygame.Surface, frames: int, signal) -> object:
        bands = None
        for frame_number in range(frames):
            samples = signal(frame_number)
            bands = analyzer.update_samples(samples, DT)
            visual.render(screen, bands, DT)
        assert bands is not None
        return bands

    def _calibrate_silence(self, analyzer, visual, screen) -> None:
        zeros = np.zeros(FFT_SIZE, dtype=np.float32)
        self._feed(analyzer, visual, screen, CALIBRATION_FRAMES, lambda _: zeros)

    def test_a_absolute_silence_finishes_closed(self) -> None:
        analyzer, visual, screen = self._scene()
        bands = self._feed(analyzer, visual, screen, CALIBRATION_FRAMES + 210,
                           lambda _: np.zeros(FFT_SIZE, dtype=np.float32))

        self.assertFalse(bands.calibrating)
        self.assertFalse(bands.audio_active)
        self.assertEqual((bands.bass, bands.mids, bands.highs), (0.0, 0.0, 0.0))
        self.assertLess(visual.average_opening, 0.005)
        self.assertEqual(visual.bloom_amount, 0.0)

    def test_b_ambient_noise_is_calibrated_and_weak_signal_stays_closed(self) -> None:
        analyzer, visual, screen = self._scene()
        rng = np.random.default_rng(21)
        ambient_rms = 10.0 ** (-45.7 / 20.0)
        self._feed(analyzer, visual, screen, CALIBRATION_FRAMES,
                   lambda _: self._white_noise(rng, ambient_rms))
        ambient = self._feed(analyzer, visual, screen, 60,
                             lambda _: self._white_noise(rng, ambient_rms))

        self.assertAlmostEqual(ambient.input_rms, ambient_rms, delta=1e-6)
        self.assertAlmostEqual(ambient.input_dbfs, -45.7, delta=0.1)
        self.assertAlmostEqual(ambient.noise_floor_dbfs, -45.7, delta=0.6)
        self.assertFalse(ambient.audio_active)
        self.assertLess(visual.average_opening, 0.005)

        # Add a bass tone only 4 dB above the measured ambient floor.
        weak_rms = ambient_rms * np.sqrt(10.0 ** (4.0 / 10.0) - 1.0)
        def weak_signal(index: int) -> np.ndarray:
            noise = self._white_noise(rng, ambient_rms)
            tone_rms = weak_rms
            tone = self._tone(90.0, float(tone_rms * np.sqrt(2.0)), index + 100)
            return noise + tone

        weak = self._feed(analyzer, visual, screen, 90, weak_signal)
        self.assertFalse(weak.audio_active)
        self.assertLess(visual.average_opening, 0.01)

    def test_c_strong_90_hz_tone_opens_the_flowers(self) -> None:
        analyzer, visual, screen = self._scene()
        self._calibrate_silence(analyzer, visual, screen)
        bands = self._feed(analyzer, visual, screen, 150,
                           lambda index: self._tone(90.0, 0.15, index))

        self.assertTrue(bands.audio_active)
        self.assertGreater(bands.bass, 0.75)
        self.assertLess(bands.mids, 0.15)
        self.assertGreater(visual.bloom_amount, 0.85)
        self.assertGreater(visual.average_opening, 0.50)

    def test_d_900_hz_tone_moves_stems_without_blooming(self) -> None:
        analyzer, visual, screen = self._scene()
        self._calibrate_silence(analyzer, visual, screen)
        bands = self._feed(analyzer, visual, screen, 120,
                           lambda index: self._tone(900.0, 0.15, index))

        self.assertTrue(bands.audio_active)
        self.assertGreater(bands.mids, 0.70)
        self.assertLess(bands.bass, 0.05)
        self.assertLess(visual.bloom_amount, 0.01)
        self.assertLess(visual.average_opening, 0.01)
        self.assertGreater(float(visual.activities[1]), 0.60)

    def test_e_6000_hz_tone_retracts_a_previously_open_bloom(self) -> None:
        analyzer, visual, screen = self._scene()
        self._calibrate_silence(analyzer, visual, screen)
        self._feed(analyzer, visual, screen, 150,
                   lambda index: self._tone(90.0, 0.15, index))
        opened = visual.average_opening
        bands = self._feed(analyzer, visual, screen, 180,
                           lambda index: self._tone(6000.0, 0.15, index + 150))

        self.assertTrue(bands.audio_active)
        self.assertGreater(bands.highs, 0.70)
        self.assertGreater(visual.treble_pressure, 0.80)
        self.assertLess(visual.average_opening, opened - 0.35)

    def test_f_bass_followed_by_silence_closes_within_four_seconds(self) -> None:
        analyzer, visual, screen = self._scene()
        self._calibrate_silence(analyzer, visual, screen)
        self._feed(analyzer, visual, screen, 150,
                   lambda index: self._tone(90.0, 0.15, index))
        self.assertGreater(visual.average_opening, 0.50)
        bands = self._feed(analyzer, visual, screen, 210,
                           lambda _: np.zeros(FFT_SIZE, dtype=np.float32))

        self.assertFalse(bands.audio_active)
        self.assertLess(visual.average_opening, 0.01)
        self.assertEqual(visual.bloom_amount, 0.0)

    def test_g_simultaneous_bass_and_treble_have_a_bounded_balance(self) -> None:
        analyzer, visual, screen = self._scene()
        self._calibrate_silence(analyzer, visual, screen)

        def mixed(index: int) -> np.ndarray:
            return (self._tone(90.0, 0.14, index)
                    + self._tone(6000.0, 0.14, index))

        bands = self._feed(analyzer, visual, screen, 150, mixed)

        self.assertTrue(bands.audio_active)
        self.assertGreater(bands.bass, 0.70)
        self.assertGreater(bands.highs, 0.70)
        self.assertGreater(visual.treble_pressure, 0.25)
        self.assertGreater(visual.bloom_amount, 0.15)
        self.assertLess(visual.bloom_amount, 0.80)

    @patch("pulse_lines.capture._sounddevice_sources", return_value=[])
    @patch("pulse_lines.capture._pulse_sources")
    @patch("pulse_lines.capture._pipewire_sources")
    def test_default_microphone_is_first_when_backend_reports_it(
            self, pipewire_sources, pulse_sources, _sounddevice_sources) -> None:
        pipewire_sources.return_value = [
            AudioSource("mic-default", "Built-in microphone", "microphone", "pipewire", "mic-default"),
            AudioSource("mic-other", "USB microphone", "microphone", "pipewire", "mic-other"),
        ]
        pulse_sources.return_value = [
            AudioSource("mic-default", "Built-in microphone", "microphone", "pulse",
                        "mic-default", is_default=True),
        ]

        sources = discover_audio_sources()

        self.assertEqual(sources[0].name, "mic-default")
        self.assertEqual(sources[0].backend, "pipewire")
        self.assertTrue(sources[0].is_default)

    def test_noise_gate_has_hysteresis_relative_to_calibrated_floor(self) -> None:
        analyzer = SpectrumAnalyzer(sample_rate=RATE, fft_size=FFT_SIZE)
        rng = np.random.default_rng(33)
        floor_rms = 10.0 ** (-45.7 / 20.0)
        for _ in range(CALIBRATION_FRAMES):
            bands = analyzer.update_samples(self._white_noise(rng, floor_rms), DT)
        self.assertFalse(bands.audio_active)

        def at_margin(margin_db: float):
            level = floor_rms * 10.0 ** (margin_db / 20.0)
            return analyzer.update_samples(self._white_noise(rng, level), DT)

        self.assertTrue(at_margin(11.0).audio_active)
        self.assertTrue(at_margin(8.0).audio_active)
        self.assertFalse(at_margin(5.0).audio_active)

    def test_portaudio_default_pair_marks_its_input_device(self) -> None:
        class DefaultPair:
            def __getitem__(self, index: int) -> int:
                return (1, 0)[index]

        fake_sounddevice = SimpleNamespace(
            query_devices=lambda: [
                {"name": "Built-in mic", "max_input_channels": 1,
                 "hostapi": 0, "default_samplerate": RATE},
                {"name": "USB mic", "max_input_channels": 1,
                 "hostapi": 0, "default_samplerate": RATE},
            ],
            query_hostapis=lambda: [{"name": "PortAudio test"}],
            default=SimpleNamespace(device=DefaultPair()),
        )
        with patch("pulse_lines.capture.importlib.import_module", return_value=fake_sounddevice):
            sources = _sounddevice_sources()

        self.assertFalse(sources[0].is_default)
        self.assertTrue(sources[1].is_default)


if __name__ == "__main__":
    unittest.main()
