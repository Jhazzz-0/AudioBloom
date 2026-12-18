"""Composición botánica flotante que florece con el análisis FFT existente."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import pygame

from .analyzer import AudioBands


Color = tuple[int, int, int]
Point = tuple[float, float]


@dataclass
class BotanicalGroup:
    """Ancla y movimiento lento de un pequeño collage vegetal suspendido."""

    x: float
    y: float
    scale: float
    rotation: float
    phase: float
    depth: float


@dataclass
class Branch:
    """Tallo curvo conectado a un grupo o a otra rama."""

    group: int
    parent: int | None
    attach: float
    root: Point
    length: float
    angle: float
    bend: float
    thickness: float
    phase: float
    depth: float
    points: list[Point] = field(default_factory=list)


@dataclass
class Leaf:
    branch: int
    position: float
    side: float
    size: float
    phase: float


@dataclass
class Blossom:
    branch: int
    position: float
    size: float
    species: str
    palette: tuple[Color, Color, Color]
    petal_count: int
    delay: float
    phase: float
    opening: float = 0.0
    pulse: float = 0.0
    shed_cooldown: float = 0.0
    open_sprites: tuple[pygame.Surface, ...] = field(default_factory=tuple, repr=False)
    scaled_sprites: dict[tuple[int, int], pygame.Surface] = field(default_factory=dict, repr=False)


@dataclass
class DetachedPetal:
    x: float
    y: float
    vx: float
    vy: float
    angle: float
    spin: float
    size: float
    life: float
    duration: float
    color: Color
    species: str
    phase: float


PALETTES: tuple[tuple[Color, Color, Color], ...] = (
    ((213, 71, 133), (246, 154, 185), (255, 217, 222)),  # fucsia y rosa
    ((230, 158, 169), (255, 218, 211), (255, 241, 228)),  # rosa pálido
    ((223, 197, 157), (255, 244, 218), (255, 253, 236)),  # blanco cálido
    ((224, 161, 30), (255, 215, 66), (255, 242, 161)),  # amarillo
    ((139, 99, 163), (197, 157, 212), (241, 218, 238)),  # violeta
    ((183, 72, 126), (232, 127, 166), (255, 202, 214)),  # magenta suave
)

SPECIES = ("poppy", "daisy", "ray", "orchid", "small")


def _smoothstep(edge0: float, edge1: float, value: float) -> float:
    t = float(np.clip((value - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _cubic(a: Point, b: Point, c: Point, d: Point, t: float) -> Point:
    u = 1.0 - t
    return (u**3 * a[0] + 3 * u**2 * t * b[0] + 3 * u * t**2 * c[0] + t**3 * d[0],
            u**3 * a[1] + 3 * u**2 * t * b[1] + 3 * u * t**2 * c[1] + t**3 * d[1])


def _mix_color(a: Color, b: Color, amount: float) -> Color:
    t = float(np.clip(amount, 0.0, 1.0))
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))  # type: ignore[return-value]


def _petal_shape(length: float, width: float, variant: float, points: int = 20,
                 species: str = "daisy") -> list[Point]:
    """Bezier petal with a subtly varied, species-specific edge."""
    shoulder = 0.46 + 0.09 * variant
    tip_x = 0.97 + 0.025 * variant
    segments = (
        ((0.0, 0.0), (0.11, -0.35), (0.34, -0.58), (0.60, -shoulder)),
        ((0.60, -shoulder), (0.82, -0.58), (tip_x, -0.30), (tip_x, 0.0)),
        ((tip_x, 0.0), (tip_x, 0.30), (0.82, 0.58), (0.60, shoulder)),
        ((0.60, shoulder), (0.34, 0.58), (0.11, 0.35), (0.0, 0.0)),
    )
    result: list[Point] = []
    per_curve = max(4, points // 4)
    for curve in segments:
        controls = tuple((length * x, width * y) for x, y in curve)
        for step in range(per_curve):
            result.append(_cubic(*controls, step / per_curve))
    edge_wave = {"poppy": 0.072, "daisy": 0.025, "ray": 0.018,
                 "orchid": 0.052, "small": 0.034}.get(species, 0.025)
    waved: list[Point] = []
    for x, y in result:
        t = float(np.clip(x / max(length, 1.0), 0.0, 1.0))
        envelope = math.sin(math.pi * t) ** 0.65
        wave = edge_wave * width * envelope * math.sin(t * math.tau * 2.0 + variant * 2.4)
        camber = width * 0.045 * variant * math.sin(math.pi * t)
        waved.append((x + length * 0.006 * variant * envelope,
                      y + math.copysign(1.0, y or 1.0) * wave + camber))
    return waved


def _leaf_shape(length: float, width: float) -> list[Point]:
    """Lanceolate leaf with a narrow attachment and a softly pointed tip."""
    left = [(0.0, 0.0), (length * 0.23, -width * 0.28),
            (length * 0.60, -width * 0.47), (length, 0.0)]
    right = [(length, 0.0), (length * 0.68, width * 0.48),
             (length * 0.27, width * 0.35), (0.0, 0.0)]
    result: list[Point] = []
    for controls in (left, right):
        for step in range(13):
            t = step / 12
            result.append(_cubic(*controls, t))
    return result


class AudioBloomVisualizer:
    """Floral collage suspended in black space, driven by bass, mids and treble."""

    # Adjust these values to tune how the FFT bands shape the garden.
    BASS_GATE = (0.15, 0.52)
    TREBLE_GATE = (0.17, 0.54)
    TREBLE_DOMINANCE = (0.38, 0.72)
    TREBLE_CLOSING_STRENGTH = 0.94
    ACTIVITY_ATTACK = 0.08
    ACTIVITY_RELEASE = 0.22
    BLOOM_ATTACK = 0.20
    BLOOM_RELEASE = 0.48
    WAVE_DELAY = (0.0, 0.82)
    BASS_HISTORY_SECONDS = 2.3
    FLOWER_RADIUS = 0.32
    MID_GROUP_SWAY = 0.075
    MID_STEM_SWAY = 0.055
    MID_LEAF_SWAY = 0.10
    HIGH_LEAF_TREMOR = 0.014
    MAX_DETACHED_PETALS = 26

    def __init__(self, size: tuple[int, int], seed: int = 47):
        self.rng = np.random.default_rng(seed)
        self.intensity = 1.0
        self.time = 0.0
        self.activities = np.zeros(3, dtype=np.float32)
        self._petal_grids: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self.bloom_amount = 0.0
        self.treble_pressure = 0.0
        self.bloom_pulse = 0.0
        self._bass_history: list[tuple[float, float, float]] = []
        self._petals: list[DetachedPetal] = []
        self._create_layout()
        self.resize(size)
        self._build_flower_sprites()
        self._build_glow_sprites()

    def _create_layout(self) -> None:
        # Deliberately scattered anchors: none touches a common baseline or ground.
        anchors = (
            (0.18, 0.21, 0.22, -0.52), (0.36, 0.19, 0.19, 0.23),
            (0.66, 0.20, 0.23, -0.18), (0.80, 0.38, 0.19, 0.48),
            (0.28, 0.43, 0.22, 0.32), (0.50, 0.48, 0.25, -0.08),
            (0.59, 0.56, 0.23, -0.30), (0.20, 0.69, 0.19, -0.24),
            (0.70, 0.74, 0.23, 0.38),
        )
        self.groups = [BotanicalGroup(x, y, scale, rotation,
            float(self.rng.uniform(0.0, math.tau)), float(self.rng.uniform(0.62, 1.0)))
            for x, y, scale, rotation in anchors]
        self.branches: list[Branch] = []
        self.leaves: list[Leaf] = []
        self.blossoms: list[Blossom] = []

        for group_id, group in enumerate(self.groups):
            local_scale = group.scale
            group_branches: list[int] = []
            primary_count = 3 if group_id == 5 else int(self.rng.integers(2, 4))
            # Each group has a different visual rhythm and branching silhouette.
            for primary in range(primary_count):
                angle = float(self.rng.uniform(-math.pi, math.pi))
                root = (float(self.rng.uniform(-0.20, 0.20)),
                        float(self.rng.uniform(-0.20, 0.20)))
                length = local_scale * float(self.rng.uniform(0.90, 1.46))
                primary_id = self._add_branch(Branch(group_id, None, 0.0, root, length,
                    angle, float(self.rng.uniform(-0.27, 0.27)),
                    float(self.rng.uniform(0.014, 0.022)),
                    float(self.rng.uniform(0.0, math.tau)), group.depth))
                group_branches.append(primary_id)
                self._add_leaves(primary_id, int(self.rng.integers(2, 5)))

                # Side twigs leave the parent at irregular positions and angles.
                for _ in range(int(self.rng.integers(1, 3))):
                    attach = float(self.rng.uniform(0.38, 0.82))
                    side = -1.0 if self.rng.random() < 0.5 else 1.0
                    child_angle = angle + side * float(self.rng.uniform(0.42, 1.30))
                    child_id = self._add_branch(Branch(group_id, primary_id, attach,
                        (0.0, 0.0), length * float(self.rng.uniform(0.38, 0.64)),
                        child_angle, float(self.rng.uniform(-0.22, 0.22)),
                        float(self.rng.uniform(0.010, 0.016)),
                        float(self.rng.uniform(0.0, math.tau)), group.depth))
                    self._add_leaves(child_id, int(self.rng.integers(1, 4)))
                    if self.rng.random() < 0.42:
                        second_side = -side
                        twig_angle = child_angle + second_side * float(self.rng.uniform(0.65, 1.38))
                        twig_id = self._add_branch(Branch(group_id, child_id,
                            float(self.rng.uniform(0.44, 0.76)), (0.0, 0.0),
                            length * float(self.rng.uniform(0.24, 0.43)), twig_angle,
                            float(self.rng.uniform(-0.18, 0.18)),
                            float(self.rng.uniform(0.008, 0.013)),
                            float(self.rng.uniform(0.0, math.tau)), group.depth))
                        self._add_leaves(twig_id, int(self.rng.integers(1, 3)))

            # Uneven flower counts and sizes create collage-like clusters.
            flower_count = 3 if group_id == 5 else int(self.rng.integers(1, 3))
            for flower_index in range(flower_count):
                branch_id = group_branches[flower_index % len(group_branches)]
                self._add_blossom(branch_id, float(self.rng.uniform(0.69, 1.02)),
                    float(self.rng.uniform(1.00, 1.58) if group_id == 5
                          else self.rng.uniform(0.84, 1.45)), group.depth)
            # A few small blooms are placed along secondary twigs, not at every tip.
            child_ids = [i for i, branch in enumerate(self.branches)
                         if branch.group == group_id and branch.parent is not None]
            for branch_id in child_ids:
                if self.rng.random() < 0.20:
                    self._add_blossom(branch_id, float(self.rng.uniform(0.78, 1.02)),
                        float(self.rng.uniform(0.36, 0.70)), group.depth)

    def _add_branch(self, branch: Branch) -> int:
        self.branches.append(branch)
        return len(self.branches) - 1

    def _add_leaves(self, branch_id: int, count: int) -> None:
        for _ in range(count):
            self.leaves.append(Leaf(branch_id,
                float(self.rng.uniform(0.18, 0.91)),
                -1.0 if self.rng.random() < 0.5 else 1.0,
                float(self.rng.uniform(0.20, 0.37)),
                float(self.rng.uniform(0.0, math.tau))))

    def _add_blossom(self, branch_id: int, position: float, size: float, depth: float) -> None:
        species = str(self.rng.choice(SPECIES, p=(0.27, 0.24, 0.20, 0.13, 0.16)))
        petal_count = {"poppy": int(self.rng.integers(5, 7)),
                       "daisy": int(self.rng.integers(8, 12)),
                       "ray": int(self.rng.integers(13, 18)),
                       "orchid": int(self.rng.integers(5, 7)),
                       "small": int(self.rng.integers(5, 8))}[species]
        palette = PALETTES[int(self.rng.integers(0, len(PALETTES)))]
        blossom = Blossom(branch_id, position, size, species, palette,
            petal_count, float(self.rng.uniform(*self.WAVE_DELAY)),
            float(self.rng.uniform(0.0, math.tau)))
        self.blossoms.append(blossom)

    def _build_flower_sprites(self) -> None:
        """Rasterize detailed flower stages once; the live loop only scales and blends."""
        canvas_size = 224
        center = (canvas_size * 0.5, canvas_size * 0.5)
        base_radius = 72.0
        for blossom in self.blossoms:
            depth = self.groups[self.branches[blossom.branch].group].depth
            frames = []
            for stage in (0.16, 0.34, 0.54, 0.76, 1.0):
                surface = pygame.Surface((canvas_size, canvas_size), pygame.SRCALPHA)
                self._draw_open_blossom(blossom, center, base_radius, blossom.phase,
                    stage, depth, target=surface, include_glow=False)
                frames.append(surface)
            blossom.open_sprites = tuple(frames)

    def _build_glow_sprites(self) -> None:
        size = 128
        axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
        xx, yy = np.meshgrid(axis, axis, indexing="ij")
        distance = np.sqrt(xx * xx + yy * yy)
        alpha = (34.0 * np.clip(1.0 - distance, 0.0, 1.0) ** 2.6).astype(np.uint8)
        self._glow_sprites = []
        for _, middle, _ in PALETTES:
            surface = pygame.Surface((size, size), pygame.SRCALPHA)
            rgb = pygame.surfarray.pixels3d(surface)
            rgb[:] = middle
            del rgb
            alpha_pixels = pygame.surfarray.pixels_alpha(surface)
            alpha_pixels[:] = alpha
            del alpha_pixels
            self._glow_sprites.append(surface)

    def resize(self, size: tuple[int, int]) -> None:
        self.width, self.height = max(1, size[0]), max(1, size[1])
        self.unit = float(min(self.width, self.height))
        self.branch_layer = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        self.flower_layer = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        self.glow_layer = pygame.Surface((self.width, self.height), pygame.SRCALPHA)

    def adjust_intensity(self, amount: float) -> float:
        self.intensity = float(np.clip(self.intensity + amount, 0.35, 1.8))
        return self.intensity

    @property
    def average_opening(self) -> float:
        if not self.blossoms:
            return 0.0
        return float(np.mean([blossom.opening for blossom in self.blossoms]))

    def _update_audio(self, bands: AudioBands, dt: float) -> None:
        gate_active = bands.audio_active is not False and not bands.calibrating
        values = np.clip((bands.bass, bands.mids, bands.highs), 0.0, 1.0)
        if not gate_active:
            values = np.zeros(3, dtype=np.float32)
        for index, target in enumerate(values):
            tau = self.ACTIVITY_ATTACK if target > self.activities[index] else self.ACTIVITY_RELEASE
            amount = 1.0 - math.exp(-dt / tau) if dt > 0.0 else 0.0
            self.activities[index] += (target - self.activities[index]) * amount

        bass, mids, highs = (float(value) for value in self.activities)
        bass_gate = _smoothstep(*self.BASS_GATE, bass)
        high_gate = _smoothstep(*self.TREBLE_GATE, highs)
        ratio = highs / (highs + bass + 1e-4)
        # Highs begin to fold the petals at parity and take over when dominant.
        pressure_target = high_gate * _smoothstep(*self.TREBLE_DOMINANCE, ratio)
        tau = 0.28 if pressure_target > self.treble_pressure else 0.72
        amount = 1.0 - math.exp(-dt / tau) if dt > 0.0 else 0.0
        self.treble_pressure += (pressure_target - self.treble_pressure) * amount
        self.bloom_amount = (bass_gate * (1.0 - self.TREBLE_CLOSING_STRENGTH * self.treble_pressure)
                             if gate_active else 0.0)
        # `impact` also includes treble transients in the analyzer; only bass hits
        # are allowed to pulse the bloom open.
        hit = float(bands.bass_hit) if gate_active else 0.0
        self.bloom_pulse = max(hit, self.bloom_pulse * math.exp(-dt / 0.36)) if gate_active else 0.0
        if not gate_active:
            self._bass_history.clear()
        self._bass_history.append((self.time, self.bloom_amount, self.bloom_pulse))
        cutoff = self.time - self.BASS_HISTORY_SECONDS
        while self._bass_history and self._bass_history[0][0] < cutoff:
            self._bass_history.pop(0)

    def _delayed_bloom(self, delay: float) -> tuple[float, float]:
        wanted = self.time - delay
        for when, level, pulse in reversed(self._bass_history):
            if when <= wanted:
                return level, pulse
        return 0.0, 0.0

    def _group_pose(self, group_id: int) -> tuple[float, float, float, float]:
        group = self.groups[group_id]
        bass, mids = float(self.activities[0]), float(self.activities[1])
        phase = self.time * (0.20 + 0.12 * group.depth) + group.phase
        sway = math.sin(phase) * 0.035 + math.sin(phase * 0.47 + 1.8) * 0.018
        rotation = group.rotation + sway + (mids * self.MID_GROUP_SWAY + bass * 0.018) * math.sin(phase * 0.62)
        breath = 1.0 + 0.012 * math.sin(phase * 0.72) + 0.012 * bass
        return group.x * self.width, group.y * self.height, group.scale * self.unit * breath, rotation

    def _update_branches(self) -> None:
        mids = float(self.activities[1])
        for branch in self.branches:
            cx, cy, scale, rotation = self._group_pose(branch.group)
            if branch.parent is None:
                origin = (cx + (branch.root[0] * scale * math.cos(rotation)
                              - branch.root[1] * scale * math.sin(rotation)),
                          cy + (branch.root[0] * scale * math.sin(rotation)
                              + branch.root[1] * scale * math.cos(rotation)))
            else:
                parent_points = self.branches[branch.parent].points
                index = int(np.clip(branch.attach, 0.0, 1.0) * (len(parent_points) - 1))
                origin = parent_points[index]
            phase = self.time * (0.48 + branch.depth * 0.18) + branch.phase
            angle = branch.angle + rotation + 0.035 * mids * math.sin(phase)
            length = branch.length * self.unit * (1.0 + 0.018 * mids * math.sin(phase * 0.67))
            dx, dy = math.cos(angle) * length, math.sin(angle) * length
            normal_x, normal_y = -math.sin(angle), math.cos(angle)
            bend = branch.bend * length + length * (0.018 + self.MID_STEM_SWAY * mids) * math.sin(phase)
            p0 = origin
            p3 = (origin[0] + dx, origin[1] + dy)
            p1 = (origin[0] + dx * 0.32 + normal_x * bend,
                  origin[1] + dy * 0.32 + normal_y * bend)
            p2 = (origin[0] + dx * 0.70 - normal_x * bend * 0.42,
                  origin[1] + dy * 0.70 - normal_y * bend * 0.42)
            branch.points = [_cubic(p0, p1, p2, p3, index / 12) for index in range(13)]

    def _draw_leaf(self, leaf: Leaf) -> None:
        branch = self.branches[leaf.branch]
        position = int(np.clip(leaf.position, 0.0, 1.0) * (len(branch.points) - 1))
        x, y = branch.points[position]
        ahead = branch.points[min(position + 1, len(branch.points) - 1)]
        behind = branch.points[max(position - 1, 0)]
        tangent = math.atan2(ahead[1] - behind[1], ahead[0] - behind[0])
        mids, highs = float(self.activities[1]), float(self.activities[2])
        sway = self.MID_LEAF_SWAY * mids * math.sin(self.time * 1.4 + leaf.phase)
        sway += self.HIGH_LEAF_TREMOR * highs * math.sin(self.time * 2.1 + leaf.phase * 1.4)
        angle = tangent + leaf.side * (0.68 + sway)
        _, _, scale, _ = self._group_pose(branch.group)
        length = leaf.size * scale * (0.94 + 0.06 * math.sin(self.time * 0.8 + leaf.phase))
        points = []
        for lx, ly in _leaf_shape(length, length * 0.35):
            points.append((int(x + lx * math.cos(angle) - ly * math.sin(angle)),
                           int(y + lx * math.sin(angle) + ly * math.cos(angle))))
        depth = branch.depth
        alpha = int(125 + 75 * depth)
        pygame.draw.polygon(self.branch_layer, (103, 119, 63, alpha), points)
        pygame.draw.aalines(self.branch_layer, (165, 168, 103, int(alpha * 0.82)), True, points)
        mid = (int(x + length * 0.49 * math.cos(angle)),
               int(y + length * 0.49 * math.sin(angle)))
        pygame.draw.aaline(self.branch_layer, (181, 178, 117, int(alpha * 0.76)), (int(x), int(y)), mid)

    @staticmethod
    def _transform_petal(x: float, y: float, center: Point, angle: float) -> Point:
        return (center[0] + x * math.cos(angle) - y * math.sin(angle),
                center[1] + x * math.sin(angle) + y * math.cos(angle))

    def _draw_gradient_petal(self, target: pygame.Surface, points: list[Point],
                             center: Point, angle: float, length: float, width: float,
                             base: Color, middle: Color, highlight: Color,
                             opacity: float) -> None:
        target_width, target_height = target.get_size()
        left = max(0, math.floor(min(x for x, _ in points)) - 2)
        top = max(0, math.floor(min(y for _, y in points)) - 2)
        right = min(target_width, math.ceil(max(x for x, _ in points)) + 3)
        bottom = min(target_height, math.ceil(max(y for _, y in points)) + 3)
        size = (right - left, bottom - top)
        if size[0] <= 0 or size[1] <= 0:
            return
        polygon = [(int(round(x - left)), int(round(y - top))) for x, y in points]
        grid = self._petal_grids.get(size)
        if grid is None:
            x_axis = np.arange(size[0], dtype=np.float32)[:, None]
            y_axis = np.arange(size[1], dtype=np.float32)[None, :]
            grid = np.broadcast_to(x_axis, size), np.broadcast_to(y_axis, size)
            self._petal_grids[size] = grid
        xx, yy = grid
        mask_surface = pygame.Surface(size, pygame.SRCALPHA)
        pygame.draw.polygon(mask_surface, (255, 255, 255, 255), polygon)
        mask = pygame.surfarray.array_alpha(mask_surface).astype(np.float32) / 255.0
        local_center = (center[0] - left, center[1] - top)
        dx, dy = xx - local_center[0], yy - local_center[1]
        cosine, sine = math.cos(angle), math.sin(angle)
        along = (dx * cosine + dy * sine) / max(1.0, length)
        across = (-dx * sine + dy * cosine) / max(1.0, width * 0.55)
        first_mix = np.clip(along / 0.66, 0.0, 1.0)[..., None]
        second_mix = np.clip((along - 0.54) / 0.46, 0.0, 1.0)[..., None]
        base_rgb = np.asarray(base, dtype=np.float32)
        mid_rgb = np.asarray(middle, dtype=np.float32)
        highlight_rgb = np.asarray(highlight, dtype=np.float32)
        colors = base_rgb + (mid_rgb - base_rgb) * first_mix
        colors += (highlight_rgb - mid_rgb) * second_mix
        edge = np.clip((np.abs(across) - 0.55) / 0.45, 0.0, 1.0)
        satin = np.exp(-((along - 0.63) / 0.28) ** 2 - ((across + 0.30) / 0.22) ** 2)
        colors = np.clip(colors * (1.0 - 0.15 * edge[..., None])
                         + satin[..., None] * 15.0, 0.0, 255.0)
        texture = pygame.Surface(size, pygame.SRCALPHA)
        rgb = pygame.surfarray.pixels3d(texture)
        rgb[:] = colors.astype(np.uint8)
        del rgb
        alpha = pygame.surfarray.pixels_alpha(texture)
        alpha[:] = np.clip(mask * opacity, 0.0, 255.0).astype(np.uint8)
        del alpha
        target.blit(texture, (left, top))
        vein_alpha = min(46, int(opacity * 0.20))
        forward = (math.cos(angle), math.sin(angle))
        normal = (-forward[1], forward[0])
        root = (center[0] + forward[0] * length * 0.08,
                center[1] + forward[1] * length * 0.08)
        midrib_tip = (center[0] + forward[0] * length * 0.76,
                      center[1] + forward[1] * length * 0.76)
        pygame.draw.aaline(target, (*highlight, vein_alpha), root, midrib_tip)
        for side in (-1.0, 1.0):
            vein_start = (center[0] + forward[0] * length * 0.35,
                          center[1] + forward[1] * length * 0.35)
            vein_end = (center[0] + forward[0] * length * 0.56 + normal[0] * width * side * 0.17,
                        center[1] + forward[1] * length * 0.56 + normal[1] * width * side * 0.17)
            pygame.draw.aaline(target, (*middle, vein_alpha // 2), vein_start, vein_end)

    def _draw_closed_bud(self, center: Point, radius: float, angle: float,
                         palette: tuple[Color, Color, Color], depth: float,
                         amount: float = 1.0, species: str = "small") -> None:
        # Three overlapping, cupped petals make the sleeping flower read as a bud.
        bud_length, bud_width = radius * (0.45 + 1.17 * amount), radius * (0.24 + 0.36 * amount)
        for index, offset in enumerate((-0.34, 0.0, 0.31)):
            petal_angle = angle + offset
            scale = 0.82 if index != 1 else 1.0
            length, width = bud_length * scale, bud_width * (0.86 if index != 1 else 1.0)
            shape = _petal_shape(length, width, math.sin(index * 1.7 + angle),
                                 points=28, species=species)
            polygon = [self._transform_petal(x, y, center, petal_angle) for x, y in shape]
            integer_polygon = [(int(x), int(y)) for x, y in polygon]
            alpha = int((142 + 70 * depth) * amount)
            base = palette[1] if index == 1 else palette[0]
            pygame.draw.polygon(self.flower_layer, (*base, alpha), integer_polygon)
            pygame.draw.aalines(self.flower_layer,
                (*palette[2], int(alpha * 0.72)), True, integer_polygon)
            inner = [self._transform_petal(x * 0.73 + length * 0.08, y * 0.68,
                                            center, petal_angle) for x, y in shape]
            pygame.draw.polygon(self.flower_layer,
                (*palette[1], int(alpha * 0.64)), [(int(x), int(y)) for x, y in inner])
            direction = (math.cos(petal_angle), math.sin(petal_angle))
            pygame.draw.aaline(self.flower_layer,
                (*palette[2], int(alpha * 0.48)),
                (int(center[0] + direction[0] * length * 0.12),
                 int(center[1] + direction[1] * length * 0.12)),
                (int(center[0] + direction[0] * length * 0.75),
                 int(center[1] + direction[1] * length * 0.75)))

        # Curved olive sepals cradle the bud and connect it visually to the branch.
        green = (94, 116, 63, int((150 + 55 * depth) * amount))
        for side in (-1.0, 0.0, 1.0):
            sepal_angle = angle + math.pi + side * 0.76
            sepal = _leaf_shape(radius * (0.78 if side else 0.56), radius * 0.22)
            points = [self._transform_petal(x, y, center, sepal_angle) for x, y in sepal]
            pygame.draw.polygon(self.flower_layer, green, [(int(x), int(y)) for x, y in points])
            pygame.draw.aalines(self.flower_layer,
                (151, 157, 91, int(green[3] * 0.62)), True, points)

    def _draw_open_blossom(self, blossom: Blossom, center: Point, radius: float,
                           facing: float, opening: float, depth: float,
                           target: pygame.Surface | None = None,
                           include_glow: bool = True) -> None:
        surface = target if target is not None else self.flower_layer
        species = blossom.species
        base_color, petal_color, highlight = blossom.palette
        # The petals begin gathered, then lengthen and fan outward as the bud opens.
        spread = 0.10 + 0.90 * opening
        length_factor = 0.28 + 0.78 * opening
        if species == "poppy":
            petal_length, width_factor = radius * 1.34, 0.83
        elif species == "ray":
            petal_length, width_factor = radius * 1.38, 0.31
        elif species == "daisy":
            petal_length, width_factor = radius * 1.22, 0.48
        elif species == "orchid":
            petal_length, width_factor = radius * 1.36, 0.67
        else:
            petal_length, width_factor = radius * 1.10, 0.50

        layer_count = 2
        for layer in range(layer_count - 1, -1, -1):
            if layer == 0:
                count = blossom.petal_count
            elif species == "daisy":
                count = max(5, blossom.petal_count // 2)
            elif species == "orchid":
                count = 3
            elif species == "ray":
                count = max(6, blossom.petal_count // 2)
            else:
                count = max(4, blossom.petal_count // 2)
            layer_scale = 1.0 if layer == 0 else 0.68
            offset = 0.0 if layer == 0 else math.pi / max(4, count)
            for index in range(count):
                angle = facing - math.pi * spread * 0.5 + offset + math.tau * index / count * spread
                angle += math.sin(blossom.phase + index * 1.77) * (0.13 + 0.04 * (1.0 - opening))
                length = petal_length * length_factor * layer_scale * (0.74 + 0.38 * math.sin(index * 2.31 + blossom.phase))
                width = radius * width_factor * layer_scale * (0.70 + 0.38 * math.cos(index * 1.63 + blossom.phase))
                shape = _petal_shape(length, width,
                    math.sin(index * 2.07 + blossom.phase), species=species)
                root_shift = math.sin(index * 1.91 + blossom.phase) * radius * 0.035
                petal_center = (center[0] + math.cos(angle) * radius * 0.04 - math.sin(angle) * root_shift,
                                center[1] + math.sin(angle) * radius * 0.04 + math.cos(angle) * root_shift)
                full = [self._transform_petal(px, py, petal_center, angle) for px, py in shape]
                alpha = int((154 + 76 * depth) * self.intensity * (0.38 + 0.62 * opening))
                petal_base = _mix_color(base_color, petal_color,
                    0.12 + 0.10 * math.sin(index * 1.43 + blossom.phase))
                self._draw_gradient_petal(surface, full, petal_center, angle, length, width,
                    petal_base, _mix_color(petal_color, base_color, 0.12), highlight,
                    float(np.clip(alpha, 0.0, 255.0)))

        # Species-specific centers: dark poppy heart, golden pollen, or orchid lip.
        cx, cy = int(center[0]), int(center[1])
        disk = max(2, int(radius * (0.20 if species == "ray" else 0.24)))
        if species == "poppy":
            pygame.draw.circle(surface, (76, 42, 49, 235), (cx, cy), disk)
            pygame.draw.circle(surface, (224, 187, 111, 220), (cx, cy), max(1, disk // 2), 2)
            pygame.draw.circle(surface, (181, 126, 70, 220), (cx, cy), max(1, disk // 4))
            seed_count, seed_color = 24, (245, 212, 150, 230)
        elif species == "orchid":
            pygame.draw.circle(surface, (*_mix_color(base_color, (104, 62, 104), 0.55), 228), (cx, cy), disk)
            lip_curves = (
                ((cx - disk * 0.74, cy - disk * 0.06), (cx - disk * 0.60, cy + disk * 0.70),
                 (cx + disk * 0.16, cy + disk * 1.04), (cx + disk * 0.72, cy + disk * 0.16)),
                ((cx + disk * 0.72, cy + disk * 0.16), (cx + disk * 0.52, cy - disk * 0.48),
                 (cx - disk * 0.18, cy - disk * 0.52), (cx - disk * 0.74, cy - disk * 0.06)),
            )
            lip = []
            for curve in lip_curves:
                lip.extend(_cubic(*curve, step / 8) for step in range(8))
            pygame.draw.polygon(surface, (*highlight, 236),
                                [(int(x), int(y)) for x, y in lip])
            pygame.draw.aalines(surface, (*base_color, 210), True, lip)
            seed_count, seed_color = 10, (*base_color, 230)
        else:
            pygame.draw.circle(surface, (116, 79, 42, 225), (cx, cy), disk)
            pygame.draw.circle(surface, (217, 167, 74, 242), (cx, cy), max(1, disk * 2 // 3))
            pygame.draw.circle(surface, (255, 229, 137, 238), (cx, cy), max(1, disk // 3))
            pygame.draw.circle(surface, (255, 246, 205, 200), (cx, cy), max(1, disk // 6))
            seed_count, seed_color = 20 if species == "ray" else 14, (255, 238, 166, 235)
        for index in range(seed_count):
            theta = index * math.tau / seed_count + blossom.phase
            rr = disk * (0.36 + 0.48 * ((index * 7) % seed_count) / max(1, seed_count))
            px, py = int(cx + math.cos(theta) * rr), int(cy + math.sin(theta) * rr)
            pygame.draw.circle(surface, seed_color, (px, py), max(1, int(round(disk * 0.055))))

        if include_glow and blossom.pulse > 0.02:
            glow_alpha = int(25 * blossom.pulse * self.intensity)
            pygame.draw.circle(self.glow_layer, (*highlight, glow_alpha), (cx, cy), max(2, disk * 3))

    def _spawn_petal(self, blossom: Blossom, center: Point, radius: float, facing: float) -> None:
        if len(self._petals) >= self.MAX_DETACHED_PETALS:
            return
        angle = facing + float(self.rng.uniform(0.0, math.tau))
        speed = float(self.rng.uniform(7.0, 25.0)) * self.unit / 800.0
        self._petals.append(DetachedPetal(center[0], center[1],
            math.cos(angle) * speed, math.sin(angle) * speed - self.unit * 0.004,
            angle, float(self.rng.uniform(-1.0, 1.0)), radius * float(self.rng.uniform(0.20, 0.36)),
            0.0, float(self.rng.uniform(2.0, 3.4)), blossom.palette[1],
            blossom.species, float(self.rng.uniform(0.0, math.tau))))

    def _update_detached_petals(self, dt: float) -> None:
        alive: list[DetachedPetal] = []
        for petal in self._petals:
            petal.life += dt
            if petal.life >= petal.duration:
                continue
            petal.vx += math.sin(self.time * 0.7 + petal.phase) * self.unit * 0.0008 * dt
            petal.vy += math.cos(self.time * 0.6 + petal.phase) * self.unit * 0.0006 * dt
            petal.vx *= math.exp(-dt * 0.22)
            petal.vy *= math.exp(-dt * 0.22)
            petal.x += petal.vx * dt
            petal.y += petal.vy * dt
            petal.angle += petal.spin * dt * 0.42
            fade = 1.0 - petal.life / petal.duration
            length = petal.size * (0.78 + 0.12 * math.sin(self.time + petal.phase))
            width = length * (0.30 if petal.species == "ray" else 0.48)
            shape = _petal_shape(length, width, math.sin(petal.phase), species=petal.species)
            points = [self._transform_petal(x, y, (petal.x, petal.y), petal.angle) for x, y in shape]
            alpha = int(125 * fade)
            pygame.draw.polygon(self.flower_layer, (*petal.color, alpha),
                [(int(x), int(y)) for x, y in points])
            alive.append(petal)
        self._petals = alive

    def render(self, screen: pygame.Surface, bands: AudioBands, dt: float) -> None:
        """Advance plant motion and draw the suspended botanical collage."""
        if screen.get_size() != (self.width, self.height):
            self.resize(screen.get_size())
        dt = min(max(dt, 0.0), 0.05)
        self.time += dt
        self._update_audio(bands, dt)
        self._update_branches()
        screen.fill((0, 0, 0))
        self.branch_layer.fill((0, 0, 0, 0))
        self.flower_layer.fill((0, 0, 0, 0))
        self.glow_layer.fill((0, 0, 0, 0))

        # Back-to-front branches, then foliage; flower tips are rendered above both.
        for branch in sorted(self.branches, key=lambda item: item.depth):
            self._draw_branches_for_one(branch)
        for leaf in self.leaves:
            self._draw_leaf(leaf)
        for blossom in self.blossoms:
            self._update_one_blossom(blossom, dt)
        self._update_detached_petals(dt)
        screen.blit(self.glow_layer, (0, 0))
        screen.blit(self.branch_layer, (0, 0))
        screen.blit(self.flower_layer, (0, 0))

    def _draw_branches_for_one(self, branch: Branch) -> None:
        alpha = int(150 + 85 * branch.depth)
        shade = int(78 + 31 * branch.depth + float(self.activities[1]) * 8)
        color = (shade + 18, shade + 15, max(30, shade - 24), alpha)
        points = [(int(x), int(y)) for x, y in branch.points]
        width = max(1, round(branch.thickness * self.groups[branch.group].scale
                             * self.unit * branch.depth))
        pygame.draw.lines(self.branch_layer, color, False, points, width)
        pygame.draw.aalines(self.branch_layer, (color[0] + 8, color[1] + 9,
            color[2] + 9, min(245, alpha + 15)), False, points)

    def _blit_open_blossom(self, blossom: Blossom, center: Point,
                           radius: float, opening: float, opacity: float) -> None:
        glow = self._glow_sprites[PALETTES.index(blossom.palette)]
        glow_size = max(12, int(radius * 5.2))
        scaled_glow = pygame.transform.smoothscale(glow, (glow_size, glow_size))
        scaled_glow.set_alpha(int(np.clip(255 * opacity, 0, 255)))
        glow_rect = scaled_glow.get_rect(center=(int(center[0]), int(center[1])))
        self.glow_layer.blit(scaled_glow, glow_rect)
        if not blossom.open_sprites:
            return
        stage_position = float(np.clip((opening - 0.16) / 0.84 * 4.0, 0.0, 4.0))
        lower = int(stage_position)
        upper = min(4, lower + 1)
        blend = stage_position - lower
        raw_dimension = 224 * radius / 72.0 * (0.72 + 0.28 * opening)
        dimension = max(8, int(round(raw_dimension / 4.0) * 4))
        rect = pygame.Rect(0, 0, dimension, dimension)
        rect.center = (int(center[0]), int(center[1]))
        for frame_index, weight in ((lower, 1.0 - blend), (upper, blend)):
            if weight <= 0.005:
                continue
            key = (dimension, frame_index)
            sprite = blossom.scaled_sprites.get(key)
            if sprite is None:
                sprite = pygame.transform.smoothscale(
                    blossom.open_sprites[frame_index], (dimension, dimension))
                blossom.scaled_sprites[key] = sprite
                if len(blossom.scaled_sprites) > 12:
                    blossom.scaled_sprites.pop(next(iter(blossom.scaled_sprites)))
            sprite.set_alpha(int(np.clip(255.0 * opacity * weight * self.intensity, 0, 255)))
            self.flower_layer.blit(sprite, rect)

        if blossom.pulse > 0.04:
            alpha = int(24 * blossom.pulse * self.intensity)
            glow_radius = max(3, int(radius * (0.40 + 0.35 * opening)))
            color = blossom.palette[2]
            pygame.draw.circle(self.glow_layer, (*color, alpha), rect.center, glow_radius)

    def _update_one_blossom(self, blossom: Blossom, dt: float) -> None:
        delayed_bass, delayed_pulse = self._delayed_bloom(blossom.delay)
        target = float(np.clip(delayed_bass + delayed_pulse * 0.18, 0.0, 1.0))
        tau = self.BLOOM_ATTACK if target > blossom.opening else self.BLOOM_RELEASE
        amount = 1.0 - math.exp(-dt / tau) if dt > 0.0 else 0.0
        previous_opening = blossom.opening
        blossom.opening += (target - blossom.opening) * amount
        if target <= 0.0 and blossom.opening < 0.005:
            blossom.opening = 0.0
        blossom.pulse = max(delayed_pulse, blossom.pulse * math.exp(-dt / 0.55))
        blossom.shed_cooldown = max(0.0, blossom.shed_cooldown - dt)
        branch = self.branches[blossom.branch]
        point_index = int(np.clip(blossom.position, 0.0, 1.0) * (len(branch.points) - 1))
        center = branch.points[point_index]
        _, _, group_scale, _ = self._group_pose(branch.group)
        radius = max(5.0, group_scale * self.FLOWER_RADIUS * blossom.size)
        endpoint = branch.points[-1]
        facing = math.atan2(endpoint[1] - center[1], endpoint[0] - center[0])
        facing += 0.035 * math.sin(self.time * 0.24 + blossom.phase)
        depth = self.groups[branch.group].depth
        if blossom.opening < 0.30:
            closed_mix = 1.0 - _smoothstep(0.08, 0.36, blossom.opening)
            if closed_mix > 0.01:
                self._draw_closed_bud(center, radius, facing, blossom.palette, depth,
                                      closed_mix, blossom.species)
        open_mix = _smoothstep(0.08, 0.42, blossom.opening)
        if open_mix > 0.01:
            self._blit_open_blossom(blossom, center, radius, blossom.opening, open_mix)
        closing = blossom.opening < previous_opening - 0.001
        if (closing and self.treble_pressure > 0.48 and blossom.opening > 0.34
                and blossom.shed_cooldown <= 0.0):
            probability = min(1.0, dt * (0.24 + 0.70 * self.treble_pressure))
            if self.rng.random() < probability:
                self._spawn_petal(blossom, center, radius, facing)
                blossom.shed_cooldown = float(self.rng.uniform(0.35, 0.90))
