"""Punto de entrada de AudioBloom y Pulse Lines."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import pygame

from pulse_lines.analyzer import AudioBands, SpectrumAnalyzer
from pulse_lines.audio import AudioPlayer
from pulse_lines.audio_bloom import AudioBloomVisualizer
from pulse_lines.capture import AudioCaptureManager, AudioSource, SAMPLE_RATE
from pulse_lines.visual import PulseVisual


WINDOW_SIZE = (1280, 800)
FPS = 60


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualización de audio en vivo: AudioBloom o Pulse Lines."
    )
    parser.add_argument("--audio", type=Path,
                        help="reproducir y analizar manualmente un WAV PCM en vez de usar una entrada en vivo")
    parser.add_argument("--source", choices=("microphone", "system"), default="microphone",
                        help="fuente inicial de audio (predeterminado: microphone)")
    parser.add_argument("--device", help="nombre o índice de la entrada de audio inicial")
    parser.add_argument("--visualizer", choices=("audio_bloom", "pulse_lines"),
                        default="audio_bloom",
                        help="escena visual inicial (predeterminado: audio_bloom)")
    return parser.parse_args()


def _source_label(source: AudioSource | None, manager: AudioCaptureManager) -> str:
    if source is None:
        return "SIN FUENTE DE AUDIO"
    matches = [item for item in manager.sources if item.kind == manager.source_kind]
    position = manager.selected_index + 1 if matches else 0
    default_label = " · PREDET." if source.is_default else ""
    return f"{source.label}  [{position}/{len(matches)}]{default_label}"


def _wrap_error(text: str, font: pygame.font.Font, max_width: int,
                max_lines: int = 3) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and font.size(candidate)[0] > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    if len(lines) <= max_lines:
        return lines
    lines = lines[:max_lines]
    last = lines[-1]
    while last and font.size(last + "…")[0] > max_width:
        last = last[:-1]
    lines[-1] = last.rstrip() + "…"
    return lines


def draw_hud(screen: pygame.Surface, small_font: pygame.font.Font, source_label: str,
             source_kind: str, capture_state: str, input_level: float,
             error_text: str, bands: AudioBands, target_opening: float = 0.0,
             average_opening: float = 0.0) -> None:
    """HUD de diagnóstico para la captura, el gate y la respuesta de AudioBloom."""
    panel_width = min(600, screen.get_width() - 32)
    panel_height = 150 if capture_state in ("ERROR", "TIMEOUT") and error_text else 120
    panel = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
    panel.fill((0, 0, 0, 190))
    pygame.draw.rect(panel, (65, 65, 65, 150), panel.get_rect(), width=1, border_radius=5)
    screen.blit(panel, (16, 16))

    mode = {"system": "SISTEMA", "wav": "WAV"}.get(source_kind, "MIC")
    source = f"{mode}  ·  {source_label}"
    source_limit = panel_width - 175
    while source and small_font.size(source)[0] > source_limit:
        source = source[:-2].rstrip() + "…"
    screen.blit(small_font.render(source, True, (190, 190, 190)), (26, 23))
    state = small_font.render(capture_state, True, (220, 220, 220))
    screen.blit(state, (panel_width - state.get_width() - 23, 23))

    level_db = 20.0 * np.log10(max(input_level, 1e-6))
    noise_text = "CALIBRANDO" if bands.calibrating else f"{bands.noise_floor_dbfs:5.1f} dBFS"
    line = f"RMS {level_db:5.1f} dBFS    PISO {noise_text}"
    screen.blit(small_font.render(line, True, (160, 160, 160)), (26, 43))

    bands_data = (("GRAVES", bands.bass), ("MEDIOS", bands.mids), ("AGUDOS", bands.highs))
    start_x, column_width, bar_width = 26, 186, 145
    for index, (name, value) in enumerate(bands_data):
        x = start_x + index * column_width
        screen.blit(small_font.render(f"{name} {value:.2f}", True, (145, 145, 145)), (x, 61))
        pygame.draw.rect(screen, (38, 38, 38), (x, 78, bar_width, 4), border_radius=2)
        pygame.draw.rect(screen, (205, 205, 205),
                         (x, 78, int(bar_width * float(np.clip(value, 0.0, 1.0))), 4),
                         border_radius=2)
    response = (f"OBJETIVO {target_opening:.2f}    APERTURA MEDIA {average_opening:.2f}"
                f"    {'GATE ABIERTO' if bands.audio_active else 'GATE CERRADO'}")
    screen.blit(small_font.render(response, True, (190, 190, 190)), (26, 92))
    if capture_state in ("ERROR", "TIMEOUT") and error_text:
        for line_number, line in enumerate(_wrap_error(error_text, small_font, panel_width - 24)):
            screen.blit(small_font.render(line, True, (170, 170, 170)),
                        (26, 106 + line_number * 14))


def _make_analyzer(source: AudioSource | None) -> SpectrumAnalyzer:
    rate = source.sample_rate if source is not None else SAMPLE_RATE
    return SpectrumAnalyzer(sample_rate=rate, fft_size=4096)


def _wav_level(audio_player: AudioPlayer) -> float:
    audio = audio_player.audio
    center = int(audio_player.current_time() * audio.sample_rate)
    size = min(2048, audio.samples.size)
    indices = (np.arange(size) + center - size // 2) % audio.samples.size
    return float(np.sqrt(np.mean(audio.samples[indices] ** 2)))


def _capture_status(manager: AudioCaptureManager, elapsed_ms: int) -> tuple[str, str]:
    if manager.status_error:
        return "ERROR", manager.status_error
    capture = manager.capture
    if capture is None or not capture.active:
        return "ERROR", "No se inició la captura de audio. Pulsa R para reintentar."
    if not capture.has_samples and elapsed_ms > 2500:
        return "TIMEOUT", capture.timeout_message()
    if capture.has_samples and not capture.has_recent_samples:
        return "TIMEOUT", capture.timeout_message()
    if not capture.has_samples:
        return "CALIBRANDO", ""
    return "CAPTURANDO", ""


def main() -> int:
    args = parse_args()
    pygame.init()
    screen = pygame.display.set_mode(WINDOW_SIZE, pygame.RESIZABLE)
    screen.fill((0, 0, 0))
    clock = pygame.time.Clock()
    small_font = pygame.font.SysFont("dejavusans", 12)
    visuals = {
        "audio_bloom": AudioBloomVisualizer(screen.get_size()),
        "pulse_lines": PulseVisual(screen.get_size()),
    }
    visualizer_name = args.visualizer
    visual = visuals[visualizer_name]
    visualizer_title = "AudioBloom" if visualizer_name == "audio_bloom" else "Pulse Lines"
    pygame.display.set_caption(f"{visualizer_title} · audio en vivo")

    audio_player: AudioPlayer | None = None
    capture_manager: AudioCaptureManager | None = None
    live_analyzer: SpectrumAnalyzer | None = None
    source_kind = "wav"
    source_label = ""
    sensitivity = 1.0
    startup_status = ""

    if args.audio:
        try:
            pygame.mixer.pre_init(44100, -16, 2, 512)
            pygame.mixer.init(44100, -16, 2, 512)
            pygame.mixer.set_num_channels(8)
            audio_player = AudioPlayer.from_wav(args.audio)
            source_label = audio_player.audio.label
            live_analyzer = SpectrumAnalyzer(audio_player.audio)
            audio_player.play()
        except (OSError, ValueError, pygame.error) as error:
            print(f"No se pudo iniciar la reproducción WAV: {error}", file=sys.stderr)
            pygame.quit()
            return 2
    else:
        capture_manager = AudioCaptureManager(frame_size=4096)
        if args.source == "system":
            capture_manager.select_kind("system")
        if args.device:
            if not capture_manager.select_device(args.device):
                startup_status = capture_manager.error
        selected = capture_manager.current_source
        live_analyzer = _make_analyzer(selected)
        source_kind = capture_manager.source_kind
        source_label = _source_label(selected, capture_manager)

    running = True
    paused = False
    hud_visible = True
    fullscreen = False
    windowed_size = WINDOW_SIZE
    last_bands = AudioBands(0.0, 0.0, 0.0, 0.0, 0.0)
    input_level = 0.0
    capture_started_at = pygame.time.get_ticks()
    last_status = startup_status
    status_until = pygame.time.get_ticks() + 5000 if startup_status else 0
    reported_capture_errors: set[str] = set()

    while running:
        dt = min(clock.tick(FPS) / 1000.0, 0.05)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE and not fullscreen:
                screen = pygame.display.set_mode((max(640, event.w), max(420, event.h)), pygame.RESIZABLE)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_v:
                    visualizer_name = "pulse_lines" if visualizer_name == "audio_bloom" else "audio_bloom"
                    visual = visuals[visualizer_name]
                    visualizer_title = "AudioBloom" if visualizer_name == "audio_bloom" else "Pulse Lines"
                    pygame.display.set_caption(f"{visualizer_title} · audio en vivo")
                    last_status = f"Escena: {visualizer_title}"
                    status_until = pygame.time.get_ticks() + 1800
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                    if audio_player is not None:
                        if paused:
                            audio_player.pause()
                        else:
                            audio_player.play()
                elif event.key == pygame.K_t and capture_manager is not None:
                    if capture_manager.toggle_kind():
                        live_analyzer = _make_analyzer(capture_manager.current_source)
                        source_kind = capture_manager.source_kind
                        source_label = _source_label(capture_manager.current_source, capture_manager)
                        capture_started_at = pygame.time.get_ticks()
                        last_bands = AudioBands(0.0, 0.0, 0.0, 0.0, 0.0)
                    else:
                        last_status = capture_manager.error
                        status_until = pygame.time.get_ticks() + 3000
                elif event.key == pygame.K_d and capture_manager is not None:
                    if capture_manager.cycle_device():
                        live_analyzer = _make_analyzer(capture_manager.current_source)
                        source_label = _source_label(capture_manager.current_source, capture_manager)
                        capture_started_at = pygame.time.get_ticks()
                        last_bands = AudioBands(0.0, 0.0, 0.0, 0.0, 0.0)
                    elif capture_manager.error:
                        last_status = capture_manager.error
                        status_until = pygame.time.get_ticks() + 3000
                elif event.key == pygame.K_r and capture_manager is not None:
                    capture_manager.retry()
                    live_analyzer = _make_analyzer(capture_manager.current_source)
                    source_label = _source_label(capture_manager.current_source, capture_manager)
                    capture_started_at = pygame.time.get_ticks()
                    last_bands = AudioBands(0.0, 0.0, 0.0, 0.0, 0.0)
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    visual.adjust_intensity(0.1)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    visual.adjust_intensity(-0.1)
                elif event.key == pygame.K_COMMA:
                    sensitivity = max(0.3, sensitivity - 0.1)
                elif event.key == pygame.K_PERIOD:
                    sensitivity = min(4.0, sensitivity + 0.1)
                elif event.key == pygame.K_h:
                    hud_visible = not hud_visible
                elif event.key == pygame.K_s:
                    screenshot_dir = Path("screenshots")
                    screenshot_dir.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                    screenshot_path = screenshot_dir / f"{visualizer_name}-{stamp}.png"
                    pygame.image.save(screen, str(screenshot_path))
                    last_status = f"Captura guardada: {screenshot_path}"
                    status_until = pygame.time.get_ticks() + 2500
                elif event.key == pygame.K_F11:
                    if fullscreen:
                        screen = pygame.display.set_mode(windowed_size, pygame.RESIZABLE)
                    else:
                        windowed_size = screen.get_size()
                        desktop = pygame.display.get_desktop_sizes()[0]
                        screen = pygame.display.set_mode(desktop, pygame.FULLSCREEN)
                    fullscreen = not fullscreen

        if not running:
            break

        if capture_manager is not None:
            frame = capture_manager.frame()
            capture_state, capture_error = _capture_status(
                capture_manager, pygame.time.get_ticks() - capture_started_at)
            if capture_state in ("ERROR", "TIMEOUT") and capture_error:
                if capture_error not in reported_capture_errors:
                    print(f"[AudioBloom captura] {capture_error}", file=sys.stderr)
                    reported_capture_errors.add(capture_error)
            if capture_state in ("ERROR", "TIMEOUT"):
                frame = np.zeros_like(frame)
                input_level = 0.0
            else:
                input_level = float(np.sqrt(np.mean(frame * frame)))
            if not paused and live_analyzer is not None:
                last_bands = live_analyzer.update_samples(frame, dt, sensitivity)
            if capture_state == "CAPTURANDO":
                capture_state = ("CALIBRANDO" if last_bands.calibrating else
                                 "AUDIO ACTIVO" if last_bands.audio_active else "SILENCIO")
        else:
            capture_state, capture_error = ("PAUSADO" if paused else "CAPTURANDO"), ""
            if not paused and audio_player is not None and live_analyzer is not None:
                last_bands = live_analyzer.update(audio_player.current_time(), dt)
            if capture_state == "CAPTURANDO":
                capture_state = ("CALIBRANDO" if last_bands.calibrating else
                                 "AUDIO ACTIVO" if last_bands.audio_active else "SILENCIO")
            if audio_player is not None:
                input_level = _wav_level(audio_player)

        if not paused:
            visual.render(screen, last_bands, dt)

        if hud_visible:
            draw_hud(screen, small_font, source_label, source_kind, capture_state,
                     input_level, capture_error, last_bands,
                     float(getattr(visual, "bloom_amount", 0.0)),
                     float(getattr(visual, "average_opening", 0.0)))
        if hud_visible and pygame.time.get_ticks() < status_until:
            status = small_font.render(last_status[:90], True, (165, 165, 165))
            screen.blit(status, (24, screen.get_height() - 26))
        pygame.display.flip()

    if audio_player is not None:
        audio_player.stop()
    if capture_manager is not None:
        capture_manager.close()
    pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
