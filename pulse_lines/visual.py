"""Composición monocromática y continua de filamentos reactivos al audio."""

from __future__ import annotations

import math

import numpy as np
import pygame

from .analyzer import AudioBands


class PulseVisual:
    """Un núcleo permanente impulsa filamentos y destellos por toda la pantalla."""

    def __init__(self, size: tuple[int, int], seed: int = 23):
        self.rng = np.random.default_rng(seed)
        self.intensity = 1.0
        self.time = 0.0
        self.flow_phase = 0.0
        self.activities = np.zeros(3, dtype=np.float32)
        self.pulse_energy = 0.0
        self.flash_energy = 0.0
        self._create_geometry()
        self.resize(size)

    def _create_geometry(self) -> None:
        # Los trazos parten de distintos puntos del núcleo y terminan repartidos
        # por el lienzo, formando una sola corriente en lugar de franjas por banda.
        self.filament_count = 52
        self.segment_count = 76
        self.u = np.linspace(0.0, 1.0, self.segment_count, dtype=np.float32)
        one_minus = 1.0 - self.u
        self.bezier_weights = (
            one_minus**3,
            3.0 * one_minus**2 * self.u,
            3.0 * one_minus * self.u**2,
            self.u**3,
        )
        self.root_taper = one_minus
        self.envelope = np.sin(np.pi * self.u).astype(np.float32)
        self.root_angles = self.rng.uniform(-math.pi, math.pi, self.filament_count)
        self.root_radii = self.rng.uniform(0.78, 1.08, self.filament_count)
        self.end_x = self.rng.uniform(0.34, 1.06, self.filament_count)
        self.end_y = self.rng.uniform(0.035, 0.965, self.filament_count)
        self.control_1 = self.rng.uniform(0.16, 0.38, self.filament_count)
        self.control_2 = self.rng.uniform(0.62, 0.88, self.filament_count)
        self.bend_1 = self.rng.normal(0.0, 0.20, self.filament_count)
        self.bend_2 = self.rng.normal(0.0, 0.20, self.filament_count)
        self.line_phase = self.rng.uniform(0.0, math.tau, self.filament_count)
        self.line_frequency = self.rng.uniform(0.8, 2.5, self.filament_count)
        self.line_speed = self.rng.uniform(0.12, 0.38, self.filament_count)
        self.line_brightness = self.rng.uniform(0.35, 1.0, self.filament_count)
        self.pulse_line_mask = self.rng.random(self.filament_count) < 0.38

        # Se guardan las curvas actuales para que los destellos recorran los
        # mismos filamentos y queden integrados en la composición.
        self.curve_x = np.zeros((self.filament_count, self.segment_count), dtype=np.float32)
        self.curve_y = np.zeros_like(self.curve_x)
        self.spark_lines = self.rng.integers(0, self.filament_count, 24)
        self.spark_phase = self.rng.uniform(0.0, 1.0, len(self.spark_lines))
        self.spark_speed = self.rng.uniform(0.08, 0.22, len(self.spark_lines))

        # Puntos orbitales del núcleo: mantienen textura y presencia durante el silencio.
        self.mass_angles = self.rng.uniform(0.0, math.tau, 220)
        self.mass_radii = np.sqrt(self.rng.uniform(0.0, 1.0, len(self.mass_angles)))
        self.mass_phase = self.rng.uniform(0.0, math.tau, len(self.mass_angles))

    def resize(self, size: tuple[int, int]) -> None:
        self.width, self.height = max(1, size[0]), max(1, size[1])
        self.center = np.array([self.width * 0.5, self.height * 0.5], dtype=np.float32)
        self.radius = min(self.width, self.height) * 0.5
        self.core_center = np.array([self.width * 0.175, self.height * 0.5], dtype=np.float32)
        self.core_radius = min(self.height * 0.105, self.width * 0.075)
        self.line_layer = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        self.glow_layer = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        self._build_filament_layout()

    def _build_filament_layout(self) -> None:
        cx, cy = self.core_center
        angles = self.root_angles
        roots = np.column_stack((
            cx + np.cos(angles) * self.core_radius * self.root_radii,
            cy + np.sin(angles) * self.core_radius * self.root_radii,
        ))
        ends = np.column_stack((self.width * self.end_x, self.height * self.end_y))
        delta = ends - roots
        self.p0 = roots
        self.p1 = roots + delta * self.control_1[:, None]
        self.p2 = roots + delta * self.control_2[:, None]
        self.p3 = ends
        self.p1[:, 1] += self.bend_1 * self.height
        self.p2[:, 1] += self.bend_2 * self.height

    def adjust_intensity(self, amount: float) -> float:
        self.intensity = float(np.clip(self.intensity + amount, 0.35, 1.8))
        return self.intensity

    def _smooth_activity(self, bands: AudioBands, dt: float) -> None:
        # La curva visual abre señales suaves sin tocar la normalización FFT.
        raw = np.sqrt(np.clip((bands.bass, bands.mids, bands.highs), 0.0, 1.0))
        for index, target in enumerate(raw):
            # La actividad se suaviza, pero nunca controla la existencia del núcleo.
            seconds = 0.055 if target > self.activities[index] else 0.34
            amount = 1.0 - math.exp(-dt / seconds) if dt > 0 else 0.0
            self.activities[index] += (target - self.activities[index]) * amount

    def _draw_filaments(self) -> None:
        bass, mids, highs = (float(value) for value in self.activities)
        weight_0, weight_1, weight_2, weight_3 = self.bezier_weights
        for index in range(self.filament_count):
            phase = self.line_phase[index]
            frequency = self.line_frequency[index]
            speed = 0.8 + self.line_speed[index] * 0.8
            travel = self.flow_phase * speed
            wave = np.sin(self.u * frequency * math.tau - travel + phase)
            wave += 0.34 * np.sin(
                self.u * frequency * 2.2 * math.tau - travel * 0.63 + phase * 1.7)
            fine_wave = np.sin(
                self.u * frequency * 4.2 * math.tau - travel * 1.7
                + self.time * (1.8 + speed * 3.0) + phase * 0.7)

            # Medios abren la curva; agudos añaden vibración fina; graves expanden
            # ligeramente las raíces desde el núcleo.
            mid_bend = self.height * (0.003 + 0.080 * mids + 0.045 * self.pulse_energy)
            high_vibration = self.height * (
                0.0015 + 0.010 * highs + 0.009 * self.flash_energy)
            bass_expansion = self.core_radius * (0.30 * bass + 0.54 * self.pulse_energy)
            root_angle = self.root_angles[index]
            x = (self.p0[index, 0] * weight_0 + self.p1[index, 0] * weight_1
                 + self.p2[index, 0] * weight_2 + self.p3[index, 0] * weight_3)
            y = (self.p0[index, 1] * weight_0 + self.p1[index, 1] * weight_1
                 + self.p2[index, 1] * weight_2 + self.p3[index, 1] * weight_3)
            x += self.envelope * np.sin(self.u * math.tau + phase) * self.width * (0.001 + 0.006 * mids)
            y += self.envelope * (wave * mid_bend + fine_wave * high_vibration)
            if self.pulse_line_mask[index]:
                y += (self.envelope * wave * self.height * 0.045 * self.pulse_energy)
            x += self.root_taper * math.cos(root_angle) * bass_expansion
            y += self.root_taper * math.sin(root_angle) * bass_expansion
            self.curve_x[index] = x
            self.curve_y[index] = y

            points = list(zip(x.astype(np.int32).tolist(), y.astype(np.int32).tolist()))
            brightness = self.line_brightness[index]
            shade = int(np.clip(178 + 72 * brightness + 18 * self.flash_energy, 0, 255))
            alpha = int(np.clip(
                (7 + 9 * brightness + 35 * mids + 22 * highs + 15 * bass
                 + 55 * self.pulse_energy + 24 * self.flash_energy)
                * self.intensity, 0, 185))
            pygame.draw.aalines(self.line_layer, (shade, shade, shade, alpha), False, points)
            if self.pulse_energy > 0.10 and self.pulse_line_mask[index]:
                width = min(3, 1 + int(self.pulse_energy * 2.5))
                pulse_alpha = int(75 * self.pulse_energy * self.intensity)
                pygame.draw.lines(
                    self.glow_layer, (220, 220, 220, pulse_alpha), False, points, width)

    def _draw_core(self) -> None:
        bass, _, highs = (float(value) for value in self.activities)
        cx, cy = (int(value) for value in self.core_center)
        breath = 0.985 + 0.015 * math.sin(self.time * 0.55)
        expansion = 1.0 + 0.36 * bass + 0.48 * self.pulse_energy
        radius = self.core_radius * breath * expansion
        center = (cx, cy)

        # Anillos sin relleno: el núcleo conserva su forma sin cubrir los filamentos.
        ring_alpha = int(np.clip(
            (58 + 52 * bass + 118 * self.pulse_energy + 20 * self.flash_energy)
            * self.intensity, 0, 205))
        for scale, opacity in ((1.0, 1.0), (0.70, 0.62), (1.31, 0.48)):
            pygame.draw.circle(
                self.glow_layer, (205, 205, 205, int(ring_alpha * opacity)), center,
                max(2, int(radius * scale)), 1)

        # Arcos desplazados y partículas orbitales dan volumen incluso en silencio.
        for index, (scale, offset) in enumerate(((0.83, 0.0), (1.16, 1.9), (0.52, 3.8))):
            orbit_radius = radius * scale
            rect = pygame.Rect(
                int(cx - orbit_radius), int(cy - orbit_radius * 0.78),
                max(2, int(orbit_radius * 2)), max(2, int(orbit_radius * 1.56)))
            start = self.time * (0.035 + highs * 0.16) + offset
            pygame.draw.arc(
                self.glow_layer, (190, 190, 190, int(ring_alpha * 0.72)), rect,
                start, start + math.pi * 0.72, 1)

        rotation = self.time * (0.018 + bass * 0.09)
        for index, angle in enumerate(self.mass_angles):
            wobble = 0.94 + 0.06 * math.sin(self.time * 0.6 + self.mass_phase[index])
            distance = radius * (0.34 + 0.66 * self.mass_radii[index]) * wobble
            theta = angle + rotation
            x = int(cx + math.cos(theta) * distance)
            y = int(cy + math.sin(theta) * distance * 0.78)
            alpha = int(np.clip(
                (46 + 52 * bass + 88 * self.pulse_energy + 20 * self.flash_energy)
                * self.intensity, 0, 190))
            shade = int(176 + 75 * self.mass_radii[index])
            pygame.draw.circle(self.glow_layer, (shade, shade, shade, alpha), (x, y), 1)

        # El núcleo emite un halo de puntos tenues, nunca una placa opaca.
        center_alpha = int(np.clip((34 + 24 * bass) * self.intensity, 0, 100))
        pygame.draw.circle(
            self.glow_layer, (165, 165, 165, center_alpha), center,
            max(1, int(radius * 0.10)), 1)

        if self.pulse_energy > 0.015:
            # El anillo de impacto se desplaza hacia fuera mientras pierde intensidad.
            ring_radius = int(radius * (1.20 + 0.70 * (1.0 - self.pulse_energy)))
            ring_alpha = int(112 * self.pulse_energy * self.intensity)
            pygame.draw.circle(
                self.glow_layer, (220, 220, 220, ring_alpha), center,
                max(2, ring_radius), max(1, int(1 + self.pulse_energy * 2.0)))

    def _draw_sparks(self) -> None:
        highs = float(self.activities[2])
        count = min(len(self.spark_lines), int(highs * 24 + self.flash_energy * 12))
        if count <= 0:
            return
        for index in range(count):
            line = self.spark_lines[index]
            position = (self.spark_phase[index] + self.time * self.spark_speed[index]) % 1.0
            segment = min(self.segment_count - 2, int(position * (self.segment_count - 1)))
            x = int(self.curve_x[line, segment])
            y = int(self.curve_y[line, segment])
            next_x = int(self.curve_x[line, segment + 1])
            next_y = int(self.curve_y[line, segment + 1])
            alpha = int(np.clip(
                (48 + highs * 150 + self.flash_energy * 80) * self.intensity, 0, 235))
            color = (230, 230, 230, alpha)
            pygame.draw.aaline(self.glow_layer, color, (x, y), (next_x, next_y))
            pygame.draw.circle(self.glow_layer, color, (x, y), 1 if highs < 0.72 else 2)

    def render(self, screen: pygame.Surface, bands: AudioBands, dt: float) -> None:
        """Dibuja un campo continuo cuyo núcleo permanece visible en silencio."""
        if screen.get_size() != (self.width, self.height):
            self.resize(screen.get_size())
        dt = min(max(dt, 0.0), 0.05)
        self.time += dt
        self._smooth_activity(bands, dt)
        pulse_trigger = max(float(bands.bass_hit), float(bands.impact) * 0.68)
        flash_trigger = max(float(bands.treble_hit), float(bands.impact) * 0.42)
        self.pulse_energy = max(pulse_trigger, self.pulse_energy * math.exp(-dt / 0.34))
        self.flash_energy = max(flash_trigger, self.flash_energy * math.exp(-dt / 0.15))
        bass, mids = (float(value) for value in self.activities[:2])
        flow_rate = 0.18 + 1.15 * mids + 0.48 * bass + 1.55 * self.pulse_energy
        self.flow_phase += dt * flow_rate

        fade = int(np.clip(255.0 * math.exp(-dt * 1.65), 0.0, 255.0))
        screen.fill((fade, fade, fade), special_flags=pygame.BLEND_RGB_MULT)
        self.line_layer.fill((0, 0, 0, 0))
        self.glow_layer.fill((0, 0, 0, 0))

        self._draw_filaments()
        self._draw_core()
        self._draw_sparks()
        screen.blit(self.line_layer, (0, 0))
        screen.blit(self.glow_layer, (0, 0))
