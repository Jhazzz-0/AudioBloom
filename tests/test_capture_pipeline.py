"""Capture discovery and queue-consumption regressions for the live audio path."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from diagnose_audio import _select_source
from pulse_lines.capture import (
    AudioCapture,
    AudioCaptureManager,
    AudioSource,
    _pipewire_default_source,
    _pipewire_sources,
    _pulse_sources,
    _sounddevice_sources,
    discover_audio_sources_with_errors,
)


class CapturePipelineTests(unittest.TestCase):
    def test_manager_consumes_queue_before_checking_sample_recency(self) -> None:
        class PendingCapture:
            active = True
            has_recent_samples = False

            @staticmethod
            def frame() -> np.ndarray:
                return np.array([0.1, -0.1, 0.2, -0.2], dtype=np.float32)

        manager = AudioCaptureManager.__new__(AudioCaptureManager)
        manager.frame_size = 4
        manager.capture = PendingCapture()

        result = manager.frame()

        np.testing.assert_allclose(result, [0.1, -0.1, 0.2, -0.2], atol=1e-7)

    def test_portaudio_import_error_is_retained_during_discovery(self) -> None:
        with patch("pulse_lines.capture.importlib.import_module",
                   side_effect=OSError("PortAudio library not found")):
            sources = _sounddevice_sources(errors := [])

        self.assertEqual(sources, [])
        self.assertIn("OSError: PortAudio library not found", errors[0])

    def test_portaudio_stream_error_keeps_exception_class_and_text(self) -> None:
        source = AudioSource("USB mic", "USB mic · PortAudio", "microphone",
                             "sounddevice", 0, sample_rate=48_000)
        with patch("pulse_lines.capture.importlib.import_module",
                   side_effect=OSError("PortAudio library not found")):
            capture = AudioCapture(source)

        self.assertFalse(capture.active)
        self.assertIn("OSError", capture.error)
        self.assertIn("PortAudio library not found", capture.error)
        capture.close()

    def test_portaudio_listing_excludes_outputs_and_marks_monitors_separately(self) -> None:
        fake_sd = SimpleNamespace(
            query_devices=lambda: [
                {"name": "USB mic", "max_input_channels": 1, "hostapi": 0,
                 "default_samplerate": 48_000},
                {"name": "USB speakers", "max_input_channels": 0, "hostapi": 0,
                 "default_samplerate": 48_000},
                {"name": "Monitor of USB speakers", "max_input_channels": 2, "hostapi": 0,
                 "default_samplerate": 48_000},
            ],
            query_hostapis=lambda: [{"name": "PulseAudio"}],
            default=SimpleNamespace(device=(0, 1)),
        )
        with patch("pulse_lines.capture.importlib.import_module", return_value=fake_sd):
            sources = _sounddevice_sources()

        self.assertEqual([source.name for source in sources],
                         ["USB mic", "Monitor of USB speakers"])
        self.assertEqual([source.kind for source in sources], ["microphone", "system"])

    def test_discovery_preserves_backends_as_selectable_alternatives(self) -> None:
        pipewire = AudioSource("usb-mic", "USB mic · PipeWire", "microphone",
                               "pipewire", "usb-mic", is_default=True)
        portaudio = AudioSource("usb-mic", "USB mic · ALSA", "microphone",
                                "sounddevice", 0, is_default=True)
        with (patch("pulse_lines.capture._pipewire_sources", return_value=[pipewire]),
              patch("pulse_lines.capture._pulse_sources", return_value=[]),
              patch("pulse_lines.capture._sounddevice_sources", return_value=[portaudio])):
            sources, errors = discover_audio_sources_with_errors()

        self.assertEqual([source.backend for source in sources], ["pipewire", "sounddevice"])
        self.assertEqual(errors, [])
        selected = _select_source(sources, "1")
        self.assertEqual(selected.backend, "sounddevice")

    def test_default_source_is_selected_before_other_microphones(self) -> None:
        sources = [
            AudioSource("other", "Other mic", "microphone", "pipewire", "other"),
            AudioSource("default", "USB mic", "microphone", "pipewire", "default",
                        is_default=True),
            AudioSource("monitor", "Output monitor", "system", "pipewire", "monitor",
                        is_default=True),
        ]

        selected = _select_source(sources, None)

        self.assertEqual(selected.name, "default")
        self.assertEqual(selected.kind, "microphone")

    def test_pipewire_default_source_parses_wpctl_inspect_marker(self) -> None:
        with (patch("pulse_lines.capture.shutil.which", return_value="/usr/bin/wpctl"),
              patch("pulse_lines.capture._run_text",
                    return_value='id 47, type PipeWire:Interface:Node\n'
                                 '  * node.name = "usb-input"\n')):
            name = _pipewire_default_source()

        self.assertEqual(name, "usb-input")

    def test_pipewire_source_uses_reported_channels_rate_and_default(self) -> None:
        node_list = (
            'id 47, type PipeWire:Interface:Node/3\n'
            '  node.name = "usb-input"\n'
            '  node.description = "USB microphone Mono"\n'
            '  media.class = "Audio/Source"\n'
            '  audio.channels = "1"\n'
        )

        def run_text(command, timeout=2.0):
            if command[1:3] == ["ls", "Node"]:
                return node_list
            if command[0] == "wpctl":
                return '  * node.name = "usb-input"\n'
            return ('Prop: key Spa:Pod:Object:Param:Format:Audio:rate\n'
                    '        Int 48000\n')

        with (patch("pulse_lines.capture.shutil.which", return_value="/usr/bin/pw-cli"),
              patch("pulse_lines.capture._run_text", side_effect=run_text)):
            sources = _pipewire_sources()

        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0].sample_rate, 48_000)
        self.assertEqual(sources[0].channels, 1)
        self.assertTrue(sources[0].is_default)

    def test_pulseaudio_source_uses_reported_sample_specification(self) -> None:
        def run_text(command, timeout=2.0):
            if command == ["pactl", "get-default-source"]:
                return "usb-input\n"
            if command == ["pactl", "list", "short", "sources"]:
                return "47\tusb-input\tmodule-alsa-card.c\ts16le 2ch 44100Hz\tRUNNING\n"
            if command == ["pactl", "list", "sources"]:
                return ("Source #47\n    Name: usb-input\n"
                        "    Sample Specification: s16le 2ch 44100Hz\n")
            return ""

        def which(command):
            return f"/usr/bin/{command}" if command in ("pactl", "parec") else None

        with (patch("pulse_lines.capture.shutil.which", side_effect=which),
              patch("pulse_lines.capture._run_text", side_effect=run_text)):
            sources = _pulse_sources()

        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0].sample_rate, 44_100)
        self.assertEqual(sources[0].channels, 2)
        self.assertTrue(sources[0].is_default)


if __name__ == "__main__":
    unittest.main()
