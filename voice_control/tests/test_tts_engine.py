"""VITS 配置与 WAV 写入测试，不加载真实模型。"""

import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_control.tts_engine import TTSConfig, TTSEngine


def test_default_tts_config_is_offline_and_does_not_play():
    cfg = TTSConfig.from_yaml()
    assert cfg.provider == "cpu"
    assert cfg.play is False
    assert cfg.model_path == "models/vits-zh-hf-fanchen-C"


def test_save_wav_writes_mono_pcm16(tmp_path):
    output = TTSEngine(TTSConfig()).save_wav(
        tmp_path / "reply.wav", np.array([0.0, 0.5, -0.5]), 16000)
    with wave.open(str(output), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 16000
        assert len(wav.readframes(3)) == 6


def test_empty_tts_input_is_rejected():
    with pytest.raises(ValueError):
        TTSEngine(TTSConfig()).synthesize("  ")


def test_ros_tts_node_is_importable_without_ros():
    from voice_control.nodes.tts_node import main
    assert callable(main)
