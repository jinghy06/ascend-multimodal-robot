"""基于 sherpa-onnx VITS 的离线中文语音合成。"""

from __future__ import annotations

import time
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

TTS_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "tts.yaml"


@dataclass
class TTSConfig:
    model_path: str = "models/vits-zh-hf-fanchen-C"
    provider: str = "cpu"
    num_threads: int = 2
    speed: float = 1.0
    sid: int = 0
    play: bool = False
    output_dir: str = "outputs/tts"

    @classmethod
    def from_yaml(cls, path: Path | str = TTS_CONFIG_PATH) -> "TTSConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        fields = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**fields)


class TTSEngine:
    def __init__(self, config: TTSConfig | None = None):
        self.config = config or TTSConfig.from_yaml()
        self._tts = None

    def _resolve(self, value: str) -> Path:
        path = Path(value)
        if not path.is_absolute() and not path.exists():
            path = Path(__file__).resolve().parent.parent / path
        return path

    def _load(self):
        if self._tts is not None:
            return
        import sherpa_onnx

        model_dir = self._resolve(self.config.model_path)
        model = model_dir / "vits-zh-hf-fanchen-C.onnx"
        required = [model, model_dir / "lexicon.txt", model_dir / "tokens.txt"]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"VITS 模型文件缺失: {missing}")
        rules = [
            model_dir / name
            for name in ("phone.fst", "date.fst", "number.fst", "new_heteronym.fst")
            if (model_dir / name).exists()
        ]
        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(model),
                    lexicon=str(model_dir / "lexicon.txt"),
                    tokens=str(model_dir / "tokens.txt"),
                ),
                provider=self.config.provider,
                num_threads=self.config.num_threads,
            ),
            rule_fsts=",".join(str(path) for path in rules),
            max_num_sentences=1,
        )
        if not config.validate():
            raise ValueError("VITS 配置校验失败")
        self._tts = sherpa_onnx.OfflineTts(config)

    def synthesize(self, text: str):
        if not text.strip():
            raise ValueError("TTS 输入不能为空")
        self._load()
        import sherpa_onnx

        generation = sherpa_onnx.GenerationConfig()
        generation.sid = self.config.sid
        generation.speed = self.config.speed
        generation.silence_scale = 0.2
        audio = self._tts.generate(text, generation)
        if not len(audio.samples):
            raise RuntimeError("VITS 未生成音频")
        return audio

    def save_wav(self, path: str | Path, samples, sample_rate: int) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(str(output), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(pcm.tobytes())
        return output

    def speak(self, text: str, output_path: str | Path | None = None) -> Path:
        audio = self.synthesize(text)
        if output_path is None:
            output_dir = self._resolve(self.config.output_dir)
            name = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.wav"
            output_path = output_dir / name
        path = self.save_wav(output_path, audio.samples, audio.sample_rate)
        if self.config.play:
            import sounddevice as sd

            sd.play(np.asarray(audio.samples, dtype=np.float32), audio.sample_rate)
            sd.wait()
        return path
