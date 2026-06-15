from __future__ import annotations

import json
import shutil
import wave
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "vosk-model-small-cn-0.22"

_MODEL = None


def model_ready(model_dir: str | Path = DEFAULT_MODEL_DIR) -> bool:
    model_path = Path(model_dir)
    return model_path.exists() and (model_path / "conf").exists()


def transcribe_wav(wav_path: str | Path, model_dir: str | Path = DEFAULT_MODEL_DIR) -> str:
    model_path = Path(model_dir)
    if not model_ready(model_path):
        raise RuntimeError(f"离线中文语音模型不存在：{model_path}")

    try:
        from vosk import KaldiRecognizer, Model, SetLogLevel
    except ImportError as exc:
        raise RuntimeError("缺少 vosk 依赖，请先安装 requirements.txt") from exc

    with wave.open(str(wav_path), "rb") as wav_file:
        if wav_file.getnchannels() != 1:
            raise RuntimeError("音频必须是单声道 WAV")
        if wav_file.getsampwidth() != 2:
            raise RuntimeError("音频必须是 16 位 PCM WAV")
        sample_rate = wav_file.getframerate()
        SetLogLevel(-1)
        recognizer = KaldiRecognizer(_load_model(model_path), sample_rate)

        pieces: list[str] = []
        while True:
            data = wav_file.readframes(4000)
            if not data:
                break
            if recognizer.AcceptWaveform(data):
                result = json.loads(recognizer.Result())
                pieces.append(result.get("text", ""))
        final_result = json.loads(recognizer.FinalResult())
        pieces.append(final_result.get("text", ""))

    return "".join(piece.replace(" ", "") for piece in pieces).strip()


def _load_model(model_path: Path):
    global _MODEL
    if _MODEL is None:
        from vosk import Model

        _MODEL = Model(str(_runtime_model_path(model_path)))
    return _MODEL


def _runtime_model_path(model_path: Path) -> Path:
    if str(model_path).isascii():
        return model_path
    cache_path = Path.home() / ".voice_ai_models" / model_path.name
    if not (cache_path / "conf").exists():
        if cache_path.exists():
            shutil.rmtree(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(model_path, cache_path)
    return cache_path
