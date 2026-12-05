"""sherpa-onnx 新旧 VAD front 返回类型兼容测试。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_control.asr_engine import VadSegmenter


class FakeVad:
    def __init__(self, segments):
        self._segments = list(segments)
        self.front = None

    def accept_waveform(self, _samples):
        pass

    def flush(self):
        pass

    def empty(self):
        if self._segments:
            self.front = self._segments.pop(0)
        return self.front is None

    def pop(self):
        self.front = None


def test_vad_supports_array_and_speech_segment():
    raw = np.array([0.0, 0.25], dtype=np.float32)
    wrapped = SimpleNamespace(samples=np.array([0.5, -0.5], dtype=np.float32))
    vad = VadSegmenter.__new__(VadSegmenter)
    vad._vad = FakeVad([raw])
    actual = vad.feed(np.zeros(2, dtype=np.float32))
    assert len(actual) == 1 and np.array_equal(actual[0], raw)

    vad._vad = FakeVad([wrapped])
    actual = vad.flush()
    assert len(actual) == 1 and np.array_equal(actual[0], wrapped.samples)
    assert actual[0].dtype == np.float32
