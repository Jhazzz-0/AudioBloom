# AudioBloom

**A Python-powered botanical visualizer that turns sound into growth.**

AudioBloom is a generative desktop composition of flowers, branches, and leaves. It makes audio frequency content visible through blooming, plant movement, and drifting petals. The application defaults to a microphone input, can use a system-audio monitor when one is available, and can optionally play and analyze a local PCM WAV file. Audio samples are processed in memory; AudioBloom does not save recordings.

## About AudioBloom

AudioBloom explores the relationship between sound and natural forms. Its procedural garden responds to separate frequency bands, so a low tone, a mid-range sound, and strong treble produce different visual behavior. A second, monochrome scene called Pulse Lines is also included.

## Preview

![AudioBloom's garden with blossoms fully opened by a bass test signal](assets/screenshots/bass-bloom.png)

*This supplied capture is labeled as a synthetic signal in the HUD; it does not claim a live microphone test.*

## Features

- **Bass (35–180 Hz):** opens and enlarges blossoms. Bass transients add a brief pulse, and per-flower delays create a staggered blooming wave.
- **Mids (180–2,200 Hz):** sway plant groups and move stems and leaves.
- **Treble (2,200 Hz to the lower of 15 kHz or the Nyquist frequency):** adds closing pressure as treble grows strong relative to bass. A few petals can detach as flowers close.
- **Silence:** after the input gate closes, the flowers return toward a closed state while branches and leaves remain visible.
- **Mixed frequencies:** bass opening and treble closing pressure are balanced continuously.
- **Two visual scenes:** AudioBloom is the default. Press `V` to switch to the secondary monochrome Pulse Lines visualizer.
- **Live input HUD:** shows the selected source, input level, noise floor, gate state, and normalized band activity.
- **Optional WAV playback:** pass an uncompressed PCM WAV file to play it in a loop and analyze it.

## How It Works

```text
Microphone / system-audio monitor / optional WAV
                    ↓
          Audio samples in memory
                    ↓
       4,096-sample Hann-windowed FFT
                    ↓
         Bass · mids · treble bands
                    ↓
       Noise gate and smoothed envelopes
                    ↓
     Flower opening, plant motion, petals
```

Audio capture runs in a background reader or input stream. `SpectrumAnalyzer` applies a Hann window to each 4,096-sample frame, calculates the FFT, separates energy into three frequency bands, and smooths the envelopes before the active visual scene renders them. For live input, the analyzer estimates the noise floor during an initial 1.25-second calibration; a quiet start helps distinguish sound from ambient noise.

| Band | Frequency range | Implemented visual response |
| --- | --- | --- |
| Bass | 35–180 Hz | Blossom opening, staggered bloom wave, and short bass-hit pulses |
| Mids | 180–2,200 Hz | Group sway, stem bending, and leaf motion |
| Treble | 2,200 Hz–min(15 kHz, sample-rate Nyquist) | Closing pressure when strong relative to bass; occasional detached petals during closure |

## Technologies

The application imports the following third-party Python libraries, declared in `requirements.txt`:

| Dependency | Use |
| --- | --- |
| [pygame-ce](https://pypi.org/project/pygame-ce/) `>=2.5.2` | Window, drawing, keyboard input, and optional WAV playback; imported as `pygame` |
| [NumPy](https://pypi.org/project/numpy/) `>=1.24` | Audio arrays, FFT calculations, and visual geometry |
| [sounddevice](https://pypi.org/project/sounddevice/) `>=0.5.2` | PortAudio input discovery and capture backend |

Python's standard library provides command-line parsing, WAV decoding, threading, and subprocess access. Optional Ubuntu command-line utilities support PipeWire and PulseAudio capture backends.

## Installation

Use Ubuntu with Python 3.10 or newer. Python 3.10 is the minimum required by the source syntax. `libportaudio2` provides the PortAudio library used by the `sounddevice` backend. PipeWire and PulseAudio tools are optional and are needed only when using those audio-server backends.

```bash
sudo apt update
sudo apt install python3 python3-venv python3-pip libportaudio2

# Optional: PipeWire capture and source discovery
sudo apt install pipewire-bin

# Optional: PulseAudio-compatible capture and source discovery
sudo apt install pulseaudio-utils

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`pipewire-bin` provides `pw-cli` and `pw-record`; `pulseaudio-utils` provides `pactl` and `parec`. They connect to the audio services in the active desktop session. Installing these tools does not create a system-audio monitor.

## Usage

From the project root, activate the virtual environment and launch the default AudioBloom scene:

```bash
source .venv/bin/activate
python main.py
```

AudioBloom attempts to use the default microphone input. Available options include:

```bash
python main.py --source system
python main.py --device 0
python main.py --device "USB microphone"
python main.py --visualizer pulse_lines
python main.py --audio path/to/audio.wav
```

`--source system` requires a system-audio monitor exposed by the active audio server. `--device` accepts an input index or device name. `--audio` replaces live capture with a local, uncompressed PCM WAV file. To list microphone inputs or run a short capture diagnostic without opening the visualizer:

```bash
python diagnose_audio.py --list
python diagnose_audio.py
```

### Controls

| Key | Action |
| --- | --- |
| `T` | Toggle between microphone and system audio when a monitor is available |
| `D` | Select the next device for the current source type |
| `R` | Rediscover devices and retry capture |
| `,` / `.` | Decrease / increase audio sensitivity |
| `-` / `+` | Decrease / increase visual intensity |
| `Space` | Pause / resume the visualization; also pauses WAV playback |
| `S` | Save a PNG capture in `screenshots/` |
| `F11` | Toggle fullscreen |
| `H` | Hide / show the HUD |
| `V` | Switch between AudioBloom and Pulse Lines |
| `Esc` | Quit |

## Gallery

These PNGs are captures of AudioBloom itself using synthetic test signals, as identified in the HUD. They illustrate separate visual states; they are not evidence of a physical microphone test. There is no GIF in the project at this time.

| Partial bloom | Treble response | Silence |
| --- | --- | --- |
| ![AudioBloom during a partial bass-driven bloom](assets/screenshots/partial-bloom.png) | ![AudioBloom responding to a synthetic treble signal](assets/screenshots/treble-response.png) | ![AudioBloom with the input gate closed during silence](assets/screenshots/silence.png) |

## Project Structure

```text
.
├── assets/
│   └── screenshots/           # selected README images
├── main.py                    # application entry point, window, controls, and HUD
├── diagnose_audio.py          # input discovery and short in-memory capture diagnostic
├── requirements.txt           # Python runtime dependencies
├── pulse_lines/               # internal package name for both visual scenes
│   ├── analyzer.py            # FFT, frequency bands, noise floor, and smoothing
│   ├── audio.py               # PCM WAV loading and optional playback
│   ├── audio_bloom.py         # procedural botanical composition and animation
│   ├── capture.py             # PipeWire, PulseAudio, and PortAudio capture
│   └── visual.py              # monochrome Pulse Lines scene
├── screenshots/               # runtime PNG output; ignored by Git
└── tests/
    ├── test_audio_response.py
    ├── test_capture_pipeline.py
    └── test_visual.py
```

The project and default visualizer are named **AudioBloom**. `pulse_lines/` is the internal Python package name and also contains the optional Pulse Lines scene.

## Known Limitations

- The included screenshots use synthetic test signals. Microphone availability and successful capture depend on the audio device, permissions, and active Ubuntu audio session; the screenshots do not verify a live microphone.
- System-audio capture works only when the active audio server exposes a monitor source. AudioBloom does not create one.
- Leave the room quiet during the initial 1.25-second noise-floor calibration for more reliable gating.
- The optional WAV input must be uncompressed PCM.
- Dependency versions in `requirements.txt` are minimums rather than a fully pinned environment; no lockfile is included.
- The in-app HUD labels are currently in Spanish.
- Automated tests cover synthetic audio response, visuals, and mocked capture paths; they do not verify a particular physical audio device. Run them with `SDL_VIDEODRIVER=dummy python -m unittest discover -s tests`.
