# VoiceBridge architecture

## Runtime flow

```text
sounddevice callback
  -> bounded in-memory audio ingress + RMS meter
  -> 512-sample frames at 16 kHz
  -> Silero VAD (CPU, one thread) and Segmenter
  -> one inference worker
       confirmed FIFO jobs / latest-wins previews
  -> thread-safe event queue
  -> Tk event polling, diagnostics, and in-memory transcript buffer
```

The callback only copies the current block, tags manual-recording ownership, updates the level meter, and enqueues it. It does not call Tk or run VAD/ASR. The capture thread owns VAD state and segmentation. The single inference worker keeps the ONNX model resident and prioritizes confirmed speech while replacing stale previews. Tk polls the event queue and discards stale segment revisions.

## Manual recording

Manual recording is copied from the same callback stream into a bounded memory buffer. While recording, VAD segmentation is bypassed. Stopping retains audio but does not start recognition; the explicit recognition action queues one manual ASR job. Manual results are transcription only and cannot trigger voice commands. Discard clears audio while leaving the transcript buffer intact.

## External backend and models

VoiceBridge does not contain or vendor Haas-ASR source or weights. `runtime.load_external_transcriber_class()` imports `ondevice.onnx.run.OnnxTranscriber` from the checkout named by `HAAS_ASR_BACKEND_PATH`. `HAAS_ASR_MODEL_DIR` points to `Haas-ja-v1.5-int8`. Both are external runtime dependencies. `VOICEBRIDGE_VAD_MODEL` can select a separately downloaded Silero VAD ONNX file; by default the app uses `models/silero_vad.onnx` inside this checkout. The VAD file is ignored by Git.

The setup script downloads only the pinned Silero VAD ONNX file, verifies its SHA-256, and does not retrieve Haas-ASR or Haas weights. The launcher detects a sibling `Haas-ASR` checkout when present and sets the external backend/model paths for that process.

## Persistence and network

Captured audio, recognition text, and transcript history remain in memory and are not logged to disk. User settings are saved under `%APPDATA%\VoiceBridge\settings.json`. Runtime inference and UI use no network. Setup may fetch the Silero VAD file once.

## Packaging status

`pyproject.toml` records project metadata and dependencies for development. No wheel or source distribution has been built. pykakasi is GPL-3.0-or-later and pystray is LGPLv3; the Windows soundfile wheel uses LGPL-licensed libsndfile. Redistribution and compatibility have not been cleared. Do not build or publish a VoiceBridge distribution until the licensing review in [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md) is complete.
