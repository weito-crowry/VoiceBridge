from __future__ import annotations

import os
from pathlib import Path

import soundfile as sf

from voicebridge.runtime import load_external_transcriber_class


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    model_dir = Path(
        os.environ.get(
            "HAAS_ASR_MODEL_DIR", str(root / "models" / "Haas-ja-v1.5-int8")
        )
    )
    audio_path = Path(os.environ.get("VOICEBRIDGE_TEST_AUDIO", str(root / "audio.wav")))
    if not model_dir.is_dir():
        raise FileNotFoundError(f"ONNX モデルが見つかりません: {model_dir}")
    if not audio_path.is_file():
        raise FileNotFoundError(f"スモークテスト音声が見つかりません: {audio_path}")
    audio, sample_rate = sf.read(audio_path, dtype="float32")
    if sample_rate != 16_000:
        raise ValueError(f"audio.wav は 16 kHz が必要です (actual={sample_rate})")
    if audio.ndim != 1:
        raise ValueError("audio.wav は mono が必要です")

    OnnxTranscriber = load_external_transcriber_class()
    transcriber = OnnxTranscriber(model_dir, provider="cpu", threads=2)
    transcriber._get_encoder()
    text = transcriber.transcribe(audio)
    if not text.strip():
        raise RuntimeError("実モデル認識が空文字でした")
    print(f"SMOKE_OK: seconds={audio.size / sample_rate:.1f}, characters={len(text)}")


if __name__ == "__main__":
    main()
