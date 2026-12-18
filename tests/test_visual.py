"""Pruebas de continuidad, núcleo permanente y redimensionamiento visual."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame

from pulse_lines.analyzer import AudioBands
from pulse_lines.visual import PulseVisual


class PulseVisualCompositionTests(unittest.TestCase):
    @staticmethod
    def _core_pixel_count(screen: pygame.Surface, center: np.ndarray, radius: int) -> int:
        pixels = pygame.surfarray.array3d(screen)
        x, y = (int(value) for value in center)
        region = pixels[max(0, x - radius):x + radius, max(0, y - radius):y + radius]
        return int(np.count_nonzero(np.max(region, axis=2)))

    def test_filaments_form_one_field_rooted_at_the_left_core(self) -> None:
        visual = PulseVisual((640, 480), seed=1)

        self.assertEqual(visual.core_center.tolist(), [112.0, 240.0])
        self.assertGreater(visual.core_radius, 40.0)
        self.assertEqual(visual.curve_x.shape, (visual.filament_count, visual.segment_count))
        self.assertTrue(np.all(np.linalg.norm(visual.p0 - visual.core_center, axis=1)
                               <= visual.core_radius * 1.1))
        self.assertGreater(float(np.max(visual.p3[:, 0])), visual.width * 0.9)
        self.assertTrue(np.isfinite(visual.p0).all())
        self.assertTrue(np.isfinite(visual.p3).all())

    def test_core_remains_visible_in_silence_and_at_multiple_audio_levels(self) -> None:
        for level in (0.0, 0.35, 0.9):
            with self.subTest(level=level):
                visual = PulseVisual((640, 480), seed=2)
                screen = pygame.Surface((640, 480))
                screen.fill((0, 0, 0))
                bands = AudioBands(level, level, level, level, level, level)
                for _ in range(30):
                    visual.render(screen, bands, 1.0 / 60.0)

                visible_pixels = self._core_pixel_count(screen, visual.core_center, 55)
                self.assertGreater(visible_pixels, 100)

    def test_bass_hit_creates_a_pulse_that_decays_over_time(self) -> None:
        visual = PulseVisual((640, 480), seed=4)
        screen = pygame.Surface((640, 480))
        screen.fill((0, 0, 0))
        hit = AudioBands(0.35, 0.12, 0.08, 0.85, 0.0, 0.9)
        silent = AudioBands(0.0, 0.0, 0.0, 0.0, 0.0)

        visual.render(screen, hit, 1.0 / 60.0)
        peak_pulse = visual.pulse_energy
        peak_flow = visual.flow_phase
        for _ in range(20):
            visual.render(screen, silent, 1.0 / 60.0)

        self.assertGreaterEqual(peak_pulse, 0.85)
        self.assertLess(visual.pulse_energy, peak_pulse)
        self.assertGreater(visual.flow_phase, peak_flow)

    def test_each_frequency_band_drives_its_own_visual_activity(self) -> None:
        for band_index in range(3):
            with self.subTest(band_index=band_index):
                visual = PulseVisual((640, 480), seed=5)
                screen = pygame.Surface((640, 480))
                screen.fill((0, 0, 0))
                values = [0.0, 0.0, 0.0]
                values[band_index] = 0.64
                bands = AudioBands(*values, 0.0, 0.0)

                for _ in range(30):
                    visual.render(screen, bands, 1.0 / 60.0)

                self.assertGreater(float(visual.activities[band_index]), 0.75)
                other_indices = [index for index in range(3) if index != band_index]
                self.assertTrue(np.all(visual.activities[other_indices] == 0.0))

    def test_resize_rebuilds_layers_and_keeps_the_core_left_of_center(self) -> None:
        visual = PulseVisual((640, 480), seed=3)
        visual.resize((900, 600))

        self.assertEqual(visual.center.tolist(), [450.0, 300.0])
        self.assertEqual(visual.radius, 300.0)
        self.assertEqual(visual.core_center.tolist(), [157.5, 300.0])
        self.assertEqual(visual.line_layer.get_size(), (900, 600))
        self.assertEqual(visual.glow_layer.get_size(), (900, 600))

        screen = pygame.Surface((900, 600))
        screen.fill((0, 0, 0))
        silent = AudioBands(0.0, 0.0, 0.0, 0.0, 0.0)
        visual.render(screen, silent, 1.0 / 60.0)
        self.assertGreater(self._core_pixel_count(screen, visual.core_center, 70), 100)


if __name__ == "__main__":
    unittest.main()
