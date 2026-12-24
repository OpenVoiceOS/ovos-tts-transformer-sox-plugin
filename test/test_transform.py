"""The plugin with the real sox program."""
import json
import math
import struct
import subprocess
import wave

import pytest
from ovos_plugin_manager.transformer_services import TTSTransformersService

from ovos_tts_transformer_sox import SoxTTSTransformer

RATE = 16000


@pytest.fixture
def wav_file(tmp_path):
    """One second of a 440 Hz tone."""
    path = tmp_path / "speech.wav"
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(b"".join(
            struct.pack("<h", int(9000 * math.sin(2 * math.pi * 440 * i / RATE)))
            for i in range(RATE)))
    return str(path)


def seconds(path):
    with wave.open(path, "rb") as f:
        return f.getnframes() / f.getframerate()


def test_an_effect_of_the_config_changes_the_audio(wav_file):
    plugin = SoxTTSTransformer(config={"default_effects": {"speed": {"factor": 2}}})
    result, _ = plugin.transform(wav_file)
    assert result != wav_file
    assert seconds(result) == pytest.approx(0.5, abs=0.01)
    assert seconds(wav_file) == 1


def test_the_effects_of_the_config_apply_when_the_context_names_none(wav_file):
    plugin = SoxTTSTransformer(config={"default_effects": {"speed": {"factor": 2}}})
    context = {"session": "default"}
    result, returned = plugin.transform(wav_file, context=context)
    assert seconds(result) == pytest.approx(0.5, abs=0.01)
    assert returned == context


def test_the_effects_of_the_context_win(wav_file):
    plugin = SoxTTSTransformer(config={"default_effects": {"speed": {"factor": 2}}})
    result, _ = plugin.transform(
        wav_file, context={"effects": {"tempo": {"factor": 0.5}}})
    assert seconds(result) == pytest.approx(2, abs=0.05)


def test_no_effect_gives_the_same_file(wav_file):
    assert SoxTTSTransformer(config={"a": 1}).transform(wav_file)[0] == wav_file


def test_a_failure_of_sox_gives_the_same_file(tmp_path):
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"no audio")
    plugin = SoxTTSTransformer(config={"default_effects": {"reverse": {}}})
    assert plugin.transform(str(broken))[0] == str(broken)


def test_without_sox_the_load_fails(monkeypatch):
    monkeypatch.setenv("PATH", "")
    with pytest.raises(ImportError):
        SoxTTSTransformer(config={"default_effects": {"reverse": {}}})


@pytest.mark.parametrize("effect, params", [
    ("pitch", {"n_semitones": 2}), ("phaser", {}), ("flanger", {}),
    ("reverb", {}), ("tempo", {"factor": 1.2}), ("treble", {"gain_db": 5}),
    ("tremolo", {}), ("reverse", {}), ("speed", {"factor": 1.2}),
    ("chorus", {}), ("echo", {}),
    ("bend", {"n_bends": 1, "start_times": [0.1], "end_times": [0.5], "cents": [100]}),
    ("stretch", {"factor": 1.05}), ("overdrive", {}), ("bass", {"gain_db": 5}),
    ("allpass", {"frequency": 1000}), ("bandpass", {"frequency": 1000}),
    ("bandreject", {"frequency": 1000}), ("compand", {}),
    ("compand", {"tf_points": [[-70, -70], [-60, -20], [0, 0]]}),
    ("contrast", {}),
    ("equalizer", {"frequency": 1000, "width_q": 2, "gain_db": 3}),
    ("gain", {"gain_db": -3}), ("highpass", {"frequency": 300}),
    ("lowpass", {"frequency": 3000}), ("loudness", {}),
])
def test_every_effect_works(wav_file, effect, params):
    # the parameters come from a JSON file
    config = json.loads(json.dumps({"default_effects": {effect: params}}))
    result, _ = SoxTTSTransformer(config=config).transform(wav_file)
    assert result != wav_file
    assert seconds(result) > 0
    with open(result, "rb") as changed, open(wav_file, "rb") as source:
        assert changed.read() != source.read()


def test_noisered(wav_file, tmp_path):
    profile = str(tmp_path / "noise.prof")
    subprocess.run(["sox", wav_file, "-n", "noiseprof", profile], check=True)
    config = {"default_effects": {"noisered": {"profile_path": profile}}}
    result, _ = SoxTTSTransformer(config=config).transform(wav_file)
    assert result != wav_file


def test_ovos_loads_the_plugin_and_uses_its_file(wav_file, monkeypatch):
    name = "ovos-tts-transformer-sox-plugin"
    monkeypatch.setattr(TTSTransformersService, "find_plugins",
                        classmethod(lambda cls: {name: SoxTTSTransformer}.items()))
    service = TTSTransformersService(config={
        "tts_transformers": {name: {"default_effects": {"speed": {"factor": 2}}}}})
    result, _ = service.transform(wav_file, {"lang": "en-US"})
    assert seconds(result) == pytest.approx(0.5, abs=0.01)
