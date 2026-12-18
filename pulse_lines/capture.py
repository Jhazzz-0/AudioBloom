"""Captura de audio en vivo desde PipeWire, PulseAudio o PortAudio."""

from __future__ import annotations

from dataclasses import dataclass, replace
import importlib
import queue
import re
import shutil
import subprocess
import threading
import time

import numpy as np


SAMPLE_RATE = 48_000
_NODE_START = re.compile(r"^\s*id\s+(\d+),\s+type PipeWire:Interface:Node", re.MULTILINE)
_PROPERTY = re.compile(r'^\s*([\w.]+)\s*=\s*"(.*)"\s*$', re.MULTILINE)


@dataclass(frozen=True)
class AudioSource:
    """Una entrada de audio concreta visible para la aplicación."""

    name: str
    label: str
    kind: str  # "microphone" o "system"
    backend: str  # "pipewire", "pulse" o "sounddevice"
    device: str | int
    sample_rate: int = SAMPLE_RATE
    channels: int = 1
    is_default: bool = False


def _run_text(command: list[str], timeout: float = 2.0) -> str:
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout


def _pipewire_default_source() -> str:
    if not shutil.which("wpctl"):
        return ""
    output = _run_text(["wpctl", "inspect", "@DEFAULT_AUDIO_SOURCE@"])
    match = re.search(r'^\s*\*?\s*node\.name\s*=\s*"([^"]+)"', output, re.MULTILINE)
    return match.group(1) if match else ""


def _pipewire_sample_rate(node_id: str) -> int:
    output = _run_text(["pw-cli", "enum-params", node_id, "EnumFormat"], timeout=1.0)
    match = re.search(r"Audio:rate.*?Int\s+(\d+)", output, re.DOTALL)
    return int(match.group(1)) if match else SAMPLE_RATE


def _pipewire_sources() -> list[AudioSource]:
    if not shutil.which("pw-cli") or not shutil.which("pw-record"):
        return []
    output = _run_text(["pw-cli", "ls", "Node"])
    if not output:
        return []

    sources: list[AudioSource] = []
    nodes = list(_NODE_START.finditer(output))
    default_source = _pipewire_default_source()
    for index, match in enumerate(nodes):
        start = match.start()
        end = nodes[index + 1].start() if index + 1 < len(nodes) else len(output)
        properties = dict(_PROPERTY.findall(output[start:end]))
        if properties.get("media.class") != "Audio/Source":
            continue
        name = properties.get("node.name", "").strip()
        if not name:
            continue
        description = properties.get("node.description", name).strip()
        monitor = "monitor" in f"{name} {description}".lower()
        try:
            channels = max(1, int(properties.get("audio.channels", "1")))
        except ValueError:
            channels = 1
        rate = _pipewire_sample_rate(match.group(1))
        sources.append(AudioSource(name, f"{description} · PipeWire",
                                   "system" if monitor else "microphone", "pipewire", name,
                                   rate, channels, is_default=name == default_source))
    return sources


def _pulse_sources() -> list[AudioSource]:
    if not shutil.which("pactl"):
        return []
    default_source = _run_text(["pactl", "get-default-source"]).strip()
    output = _run_text(["pactl", "list", "short", "sources"])
    detail_output = _run_text(["pactl", "list", "sources"])
    specifications: dict[str, tuple[int, int]] = {}
    for block in re.split(r"(?=^Source #\d+)", detail_output, flags=re.MULTILINE):
        name_match = re.search(r"^\s*Name:\s*(\S+)", block, re.MULTILINE)
        spec_match = re.search(
            r"Sample Specification:\s*\S+\s+(\d+)ch\s+(\d+)Hz", block
        )
        if name_match and spec_match:
            specifications[name_match.group(1)] = (
                int(spec_match.group(2)), int(spec_match.group(1))
            )
    sources: list[AudioSource] = []
    for line in output.splitlines():
        columns = line.split("\t")
        if len(columns) < 2:
            columns = line.split()
        if len(columns) < 2:
            continue
        name = columns[1].strip()
        monitor = "monitor" in name.lower()
        backend = "pulse" if shutil.which("parec") else "pipewire"
        rate, channels = specifications.get(name, (SAMPLE_RATE, 1))
        sources.append(AudioSource(name, f"{name} · {backend}",
                                   "system" if monitor else "microphone", backend,
                                   name, rate, channels, is_default=name == default_source))
    return sources


def _sounddevice_sources(errors: list[str] | None = None) -> list[AudioSource]:
    try:
        sd = importlib.import_module("sounddevice")
        devices = sd.query_devices()
        host_apis = sd.query_hostapis()
    except Exception as error:
        if errors is not None:
            errors.append(f"PortAudio/sounddevice: {type(error).__name__}: {error}")
        return []

    sources: list[AudioSource] = []
    for index, device in enumerate(devices):
        if int(device.get("max_input_channels", 0)) <= 0:
            continue
        name = str(device.get("name", f"Entrada {index}"))
        monitor = "monitor" in name.lower()
        host_index = int(device.get("hostapi", 0))
        host_name = str(host_apis[host_index].get("name", "PortAudio")) if host_apis else "PortAudio"
        label = f"{name} · {host_name}"
        channels = min(2, int(device["max_input_channels"]))
        rate = int(float(device.get("default_samplerate", SAMPLE_RATE)))
        default_device = getattr(sd.default, "device", (-1, -1))
        try:
            default_input = default_device[0]
        except (IndexError, KeyError, TypeError):
            default_input = default_device
        if isinstance(default_input, str):
            is_default = default_input == name or default_input == str(index)
        else:
            is_default = default_input is not None and int(default_input) == index
        sources.append(AudioSource(name, label, "system" if monitor else "microphone",
                                   "sounddevice", index, rate, channels,
                                   is_default=is_default))
    return sources


def discover_audio_sources() -> list[AudioSource]:
    """Enumera entradas disponibles; los monitores se mantienen separados de micrófonos."""
    return discover_audio_sources_with_errors()[0]


def discover_audio_sources_with_errors() -> tuple[list[AudioSource], list[str]]:
    """Enumera entradas y conserva excepciones de APIs que no se pudieron consultar."""
    errors: list[str] = []
    found = _pipewire_sources() + _pulse_sources() + _sounddevice_sources(errors)
    unique: dict[tuple[str, str, str, str], AudioSource] = {}
    for source in found:
        key = (source.kind, source.name, source.backend, str(source.device))
        previous = unique.get(key)
        if previous is None:
            unique[key] = source
            continue
        if source.is_default and not previous.is_default:
            unique[key] = replace(source, is_default=True)
    return sorted(unique.values(), key=lambda source: (
        source.kind != "microphone", not source.is_default,
        source.name.casefold(), source.backend,
    )), errors


class AudioCapture:
    """Lee continuamente en segundo plano; el hilo de pygame solo toma el último cuadro."""

    def __init__(self, source: AudioSource, frame_size: int = 4096):
        self.source = source
        self.frame_size = frame_size
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=32)
        self._buffer = np.zeros(frame_size, dtype=np.float32)
        self._write_position = 0
        self._filled = 0
        self._lock = threading.Lock()
        self._active = False
        self._closed = False
        self._error = ""
        self._stderr_tail = ""
        self._callback_status = ""
        self._sample_blocks_received = 0
        self._sample_count_received = 0
        self._process: subprocess.Popen[bytes] | None = None
        self._reader: threading.Thread | None = None
        self._stderr_reader: threading.Thread | None = None
        self._stream = None
        self._last_sample_at = 0.0
        self._start()

    @property
    def active(self) -> bool:
        return self._active and not self._closed and not self.error

    @property
    def error(self) -> str:
        if self._error:
            return self._error
        if self._process is not None and self._process.poll() is not None and not self._closed:
            detail = self._stderr_tail.strip()
            suffix = f": {detail}" if detail else ""
            return (f"{self.source.backend} terminó con código "
                    f"{self._process.returncode}{suffix}")
        return ""

    @property
    def has_samples(self) -> bool:
        return self._sample_count_received > 0

    @property
    def sample_blocks_received(self) -> int:
        return self._sample_blocks_received

    @property
    def sample_count_received(self) -> int:
        return self._sample_count_received

    @property
    def callback_status(self) -> str:
        return self._callback_status

    @property
    def sample_age(self) -> float:
        if self._last_sample_at <= 0.0:
            return float("inf")
        return max(0.0, time.monotonic() - self._last_sample_at)

    @property
    def has_recent_samples(self) -> bool:
        return self.sample_age <= 0.5

    def timeout_message(self) -> str:
        if self.error:
            return self.error
        source = f"{self.source.label} ({self.source.backend}, {self.source.channels} canal(es), " \
                 f"{self.source.sample_rate} Hz)"
        if self.has_samples:
            message = f"TIMEOUT: {source} dejó de enviar muestras hace {self.sample_age:.1f} s."
        else:
            message = f"TIMEOUT: no llegaron bloques de {source} en 2,5 s."
        if self._stderr_tail.strip():
            message += f" stderr: {self._stderr_tail.strip()}"
        if self.callback_status:
            message += f" callback: {self.callback_status}"
        return message

    def _start(self) -> None:
        try:
            if self.source.backend == "pipewire":
                self._start_process([
                    shutil.which("pw-record") or "pw-record", "--raw", "--format", "f32",
                    "--rate", str(self.source.sample_rate), "--channels", "1",
                    "--target", str(self.source.device), "--latency", "40ms", "-",
                ], floating_point=True)
            elif self.source.backend == "pulse":
                self._start_process([
                    shutil.which("parec") or "parec", "--raw", "--device", str(self.source.device),
                    "--format=s16le", f"--rate={self.source.sample_rate}", "--channels=1", "-",
                ], floating_point=False)
            elif self.source.backend == "sounddevice":
                self._start_sounddevice()
            else:
                raise RuntimeError(f"Backend de audio desconocido: {self.source.backend}")
            self._active = True
        except Exception as error:
            self._error = f"{type(error).__name__}: {error}"
            self._active = False

    def _start_process(self, command: list[str], floating_point: bool) -> None:
        self._floating_point = floating_point
        self._process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         bufsize=0)
        self._reader = threading.Thread(target=self._read_process, name="pulse-lines-audio", daemon=True)
        self._reader.start()
        self._stderr_reader = threading.Thread(target=self._read_stderr, name="pulse-lines-audio-error",
                                               daemon=True)
        self._stderr_reader.start()

    def _start_sounddevice(self) -> None:
        try:
            sd = importlib.import_module("sounddevice")
            channels = max(1, min(2, self.source.channels))

            def callback(indata, frames, time_info, status) -> None:
                if status:
                    self._callback_status = str(status)
                data = np.asarray(indata, dtype=np.float32)
                mono = data[:, 0] if data.ndim == 1 else np.mean(data, axis=1)
                self._push(mono)

            self._stream = sd.InputStream(device=self.source.device, samplerate=self.source.sample_rate,
                                          channels=channels, dtype="float32", blocksize=512,
                                          callback=callback)
            self._stream.start()
            if not self._stream.active:
                raise RuntimeError("PortAudio abrió la entrada, pero el stream quedó inactivo.")
        except Exception as error:
            raise RuntimeError(
                f"No se pudo abrir '{self.source.label}' vía sounddevice/PortAudio "
                f"({type(error).__name__}): {error}"
            ) from error

    def _read_stderr(self) -> None:
        assert self._process is not None and self._process.stderr is not None
        try:
            for raw_line in iter(self._process.stderr.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").strip()
                lowered = line.lower()
                is_error = any(token in lowered for token in (
                    "error", "failed", "cannot", "no such", "not found", "permission denied",
                ))
                if line:
                    self._stderr_tail = "\n".join((self._stderr_tail + "\n" + line).splitlines()[-8:])
                if line and is_error and not self._error:
                    self._error = f"{self.source.backend}: {line}"
        except OSError:
            pass

    def _read_process(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        pending = bytearray()
        bytes_per_sample = 4 if self._floating_point else 2
        block_bytes = 1024 * bytes_per_sample
        try:
            while not self._closed:
                chunk = self._process.stdout.read(block_bytes)
                if not chunk:
                    break
                pending.extend(chunk)
                usable = len(pending) - (len(pending) % bytes_per_sample)
                if usable == 0:
                    continue
                raw = bytes(pending[:usable])
                del pending[:usable]
                if self._floating_point:
                    samples = np.frombuffer(raw, dtype="<f4").copy()
                else:
                    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                self._push(samples)
        except (OSError, ValueError) as error:
            if not self._closed:
                self._error = str(error)

    def _push(self, samples: np.ndarray) -> None:
        if samples.size == 0:
            return
        data = np.ascontiguousarray(samples, dtype=np.float32)
        self._last_sample_at = time.monotonic()
        self._sample_blocks_received += 1
        self._sample_count_received += int(data.size)
        try:
            self._queue.put_nowait(data)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(data)
            except queue.Full:
                pass

    def frame(self) -> np.ndarray:
        """Devuelve una ventana FFT en orden temporal con las muestras más recientes."""
        while True:
            try:
                samples = self._queue.get_nowait()
            except queue.Empty:
                break
            with self._lock:
                if samples.size >= self.frame_size:
                    self._buffer[:] = samples[-self.frame_size:]
                    self._write_position = 0
                    self._filled = self.frame_size
                else:
                    first = min(samples.size, self.frame_size - self._write_position)
                    self._buffer[self._write_position:self._write_position + first] = samples[:first]
                    second = samples.size - first
                    if second:
                        self._buffer[:second] = samples[first:]
                    self._write_position = (self._write_position + samples.size) % self.frame_size
                    self._filled = min(self.frame_size, self._filled + samples.size)
        if not self.has_recent_samples:
            return np.zeros(self.frame_size, dtype=np.float32)

        with self._lock:
            if self._filled < self.frame_size:
                result = np.zeros(self.frame_size, dtype=np.float32)
                if self._filled:
                    result[-self._filled:] = self._buffer[:self._filled]
                return result
            if self._write_position == 0:
                return self._buffer.copy()
            return np.concatenate((self._buffer[self._write_position:], self._buffer[:self._write_position]))

    def read_block(self, timeout: float = 0.0) -> np.ndarray | None:
        """Lee un bloque crudo, usado por el diagnóstico independiente de captura."""
        try:
            if timeout > 0.0:
                return self._queue.get(timeout=timeout)
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def close(self) -> None:
        self._closed = True
        self._active = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except (OSError, RuntimeError):
                pass
            self._stream = None
        if self._process is not None:
            if self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=0.7)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait(timeout=0.7)
            for pipe in (self._process.stdout, self._process.stderr):
                if pipe is not None:
                    pipe.close()
            self._process = None
        for thread in (self._reader, self._stderr_reader):
            if thread is not None and thread.is_alive():
                thread.join(timeout=0.2)


class AudioCaptureManager:
    """Administra selección de fuente y recrea el flujo al cambiar dispositivo."""

    def __init__(self, frame_size: int = 4096):
        self.frame_size = frame_size
        self.sources, self.discovery_errors = discover_audio_sources_with_errors()
        self.source_kind = "microphone"
        self.selected_index = 0
        self.capture: AudioCapture | None = None
        self.error = ""
        self._select_first("microphone")

    def _of_kind(self, kind: str) -> list[AudioSource]:
        return [source for source in self.sources if source.kind == kind]

    def _select_first(self, kind: str) -> bool:
        matches = self._of_kind(kind)
        if not matches:
            if self.capture is not None:
                self.capture.close()
                self.capture = None
            self.source_kind = kind
            self.error = f"No hay fuentes de {'monitoreo del sistema' if kind == 'system' else 'micrófono'} disponibles."
            if self.discovery_errors:
                self.error += " " + " | ".join(self.discovery_errors)
            return False
        self.source_kind = kind
        self.selected_index = 0
        self._open_selected()
        return self.capture is not None and self.capture.active

    def _open_selected(self) -> None:
        if self.capture is not None:
            self.capture.close()
        matches = self._of_kind(self.source_kind)
        if not matches:
            self.capture = None
            self.error = f"No hay fuentes de {'monitoreo del sistema' if self.source_kind == 'system' else 'micrófono'} disponibles."
            return
        source = matches[self.selected_index % len(matches)]
        self.capture = AudioCapture(source, self.frame_size)
        self.error = self.capture.error

    @property
    def current_source(self) -> AudioSource | None:
        matches = self._of_kind(self.source_kind)
        if not matches:
            return None
        return matches[self.selected_index % len(matches)]

    @property
    def status_error(self) -> str:
        if self.capture is not None:
            # Un intento fallido de cambiar dispositivo no invalida una captura
            # que sigue activa desde la entrada anterior.
            return self.capture.error if not self.capture.active else ""
        return self.error

    def frame(self) -> np.ndarray:
        if self.capture is None or not self.capture.active:
            return np.zeros(self.frame_size, dtype=np.float32)
        # Drena la cola continuamente; una comprobación previa puede bloquear el primer bloque.
        return self.capture.frame()

    def select_kind(self, kind: str) -> bool:
        return self._select_first(kind)

    def toggle_kind(self) -> bool:
        target = "system" if self.source_kind == "microphone" else "microphone"
        if not self._of_kind(target):
            self.error = f"No se encontró monitor del sistema. Verifica PipeWire/PulseAudio y vuelve a intentar."
            return False
        return self._select_first(target)

    def cycle_device(self) -> bool:
        matches = self._of_kind(self.source_kind)
        if len(matches) < 2:
            return False
        self.selected_index = (self.selected_index + 1) % len(matches)
        self._open_selected()
        return self.capture is not None and self.capture.active

    def select_device(self, selector: str) -> bool:
        matches = self._of_kind(self.source_kind)
        selected = next((index for index, source in enumerate(matches)
                         if selector == source.name or selector == source.label), None)
        if selected is None and selector.isdigit():
            numeric = int(selector)
            if 0 <= numeric < len(matches):
                selected = numeric
        if selected is None:
            self.error = f"No se encontró el dispositivo de entrada '{selector}'."
            return False
        self.selected_index = selected
        self._open_selected()
        return self.capture is not None and self.capture.active

    def retry(self) -> bool:
        self.sources, self.discovery_errors = discover_audio_sources_with_errors()
        return self._select_first(self.source_kind)

    def close(self) -> None:
        if self.capture is not None:
            self.capture.close()
            self.capture = None
