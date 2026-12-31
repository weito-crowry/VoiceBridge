from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

class SileroVad:
    """Stateful 16 kHz Silero VAD with its required 64-sample ONNX context."""

    FRAME_SAMPLES = 512
    CONTEXT_SAMPLES = 64
    SAMPLE_RATE = 16_000

    def __init__(self, model_path: Path) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Silero VAD model is missing: {path}. Run voicebridge\\setup.ps1 once."
            )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(self.CONTEXT_SAMPLES, dtype=np.float32)
        self._input_names = {item.name for item in self.session.get_inputs()}

    def reset(self) -> None:
        self._state.fill(0)
        self._context.fill(0)

    def probability(self, samples: np.ndarray) -> float:
        frame = np.asarray(samples, dtype=np.float32).reshape(-1)
        if frame.size != self.FRAME_SAMPLES:
            raise ValueError(f"Silero VAD expects {self.FRAME_SAMPLES} samples, got {frame.size}")
        model_frame = np.concatenate((self._context, frame))
        feed: dict[str, np.ndarray] = {
            "input": model_frame[None, :],
            "state": self._state,
            "sr": np.asarray(self.SAMPLE_RATE, dtype=np.int64),
        }
        if self._input_names != set(feed):
            feed = {name: value for name, value in feed.items() if name in self._input_names}
        output, self._state = self.session.run(None, feed)
        self._context[:] = frame[-self.CONTEXT_SAMPLES :]
        return float(np.asarray(output).reshape(-1)[0])
