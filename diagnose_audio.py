"""Lista entradas válidas y mide tres segundos sin abrir la ventana gráfica."""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

from pulse_lines.capture import AudioCapture, AudioSource, discover_audio_sources_with_errors


def _print_sources(sources: list[AudioSource], errors: list[str]) -> None:
    microphones = [source for source in sources if source.kind == "microphone"]
    print("Entradas de micrófono disponibles:")
    if not microphones:
        print("  (ninguna)")
    for index, source in enumerate(microphones):
        default = " · PREDETERMINADA" if source.is_default else ""
        print(f"  [{index}] {source.label} · API {source.backend} · "
              f"{source.channels} canal(es) · {source.sample_rate} Hz{default}")
    for error in errors:
        print(f"API no disponible: {error}")


def _select_source(sources: list[AudioSource], selector: str | None) -> AudioSource | None:
    microphones = [source for source in sources if source.kind == "microphone"]
    if not microphones:
        return None
    if selector is None:
        return next((source for source in microphones if source.is_default), microphones[0])
    if selector.isdigit():
        index = int(selector)
        return microphones[index] if index < len(microphones) else None
    return next((source for source in microphones
                 if selector in (source.name, source.label)), None)


def _record(source: AudioSource, seconds: float) -> tuple[np.ndarray, int, str, float]:
    capture = AudioCapture(source, frame_size=4096)
    blocks: list[np.ndarray] = []
    started = time.monotonic()
    deadline = started + seconds
    try:
        if capture.error:
            return np.empty(0, dtype=np.float32), 0, capture.error, 0.0
        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            block = capture.read_block(timeout=min(0.1, max(0.0, remaining)))
            if block is not None:
                blocks.append(block)
            elif capture.error:
                break
        elapsed = time.monotonic() - started
        samples = np.concatenate(blocks) if blocks else np.empty(0, dtype=np.float32)
        detail = capture.error
        if capture.callback_status:
            warning = f"estado del callback: {capture.callback_status}"
            detail = f"{detail}; {warning}" if detail else warning
        return samples, capture.sample_blocks_received, detail, elapsed
    finally:
        capture.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Lista entradas y calcula el RMS de una captura de micrófono de tres segundos."
    )
    parser.add_argument("--device", help="índice, nombre o etiqueta de una entrada de micrófono")
    parser.add_argument("--seconds", type=float, default=3.0,
                        help="duración de prueba en segundos (predeterminado: 3)")
    parser.add_argument("--list", action="store_true", help="solo listar entradas válidas")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds debe ser mayor que cero")

    sources, errors = discover_audio_sources_with_errors()
    microphones = [source for source in sources if source.kind == "microphone"]
    _print_sources(sources, errors)
    if args.list:
        return 0 if microphones else 1

    source = _select_source(sources, args.device)
    if source is None:
        if args.device:
            print(f"No se encontró una entrada de micrófono válida para {args.device!r}.",
                  file=sys.stderr)
        else:
            print("No se encontró una entrada de micrófono. Revisa PipeWire y los permisos.",
                  file=sys.stderr)
        return 2

    print(f"\nCapturando {args.seconds:.1f} s desde {source.label} …", flush=True)
    samples, blocks, error, elapsed = _record(source, args.seconds)
    if samples.size:
        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
        dbfs = 20.0 * math.log10(max(rms, 1e-12))
        print(f"Muestras recibidas: {samples.size} · bloques recibidos: {blocks}")
        print(f"RMS: {rms:.7f} · {dbfs:.1f} dBFS · duración {elapsed:.2f} s")
    else:
        print(f"Muestras recibidas: 0 · bloques: {blocks} · RMS: 0 · −120.0 dBFS")
        print(f"TIMEOUT: no se recibieron datos en {elapsed:.2f} s.")
    if error:
        print(f"Error concreto del backend: {error}")
    return 0 if samples.size else 3


if __name__ == "__main__":
    raise SystemExit(main())
