import numpy as np
import pretty_midi
import pytest
import soundfile as sf

from liszten.instruments import (
    CHECKPOINT_PATH,
    MODEL_ENV_VAR,
    instrument_checkpoint,
    transcribe_instruments,
)
from liszten.transcribe import PLUCKED_FADE_DB, keep_main_instruments, median_fade

SAMPLE_RATE = 44100


def tone(pitch: int, seconds: float, fade_per_second: float = 0.0) -> np.ndarray:
    """A note with a few overtones, fading by fade_per_second decibels each second."""
    times = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    frequency = pretty_midi.note_number_to_hz(pitch)
    wave = sum(np.sin(2 * np.pi * frequency * k * times) / k for k in range(1, 5))
    return 0.2 * wave * 10 ** (-fade_per_second * times / 20)


def track(program: int, note_count: int) -> pretty_midi.Instrument:
    instrument = pretty_midi.Instrument(program=program)
    instrument.notes = [pretty_midi.Note(100, 60, i, i + 0.5) for i in range(note_count)]
    return instrument


def test_keep_main_instruments_drops_bass_and_mixed_up_notes():
    strings, sax, trumpet, bass = track(48, 500), track(64, 90), track(56, 10), track(33, 60)
    # Trumpet has 10 of 660 notes (1.5%); the bass has its own track.
    assert keep_main_instruments([sax, trumpet, bass, strings]) == [strings, sax]


def test_median_fade_tells_plucked_notes_from_held_ones(tmp_path):
    pitches = [60, 64, 67, 72]
    notes = [
        pretty_midi.Note(100, pitch, i * 0.5, i * 0.5 + 0.4) for i, pitch in enumerate(pitches)
    ]
    plucked = np.concatenate([tone(pitch, 0.5, fade_per_second=60) for pitch in pitches])
    held = np.concatenate([tone(pitch, 0.5) for pitch in pitches])
    sf.write(tmp_path / "plucked.wav", plucked, SAMPLE_RATE)
    sf.write(tmp_path / "held.wav", held, SAMPLE_RATE)

    assert median_fade(tmp_path / "plucked.wav", notes) >= PLUCKED_FADE_DB
    assert median_fade(tmp_path / "held.wav", notes) < PLUCKED_FADE_DB


@pytest.mark.skipif(
    not CHECKPOINT_PATH.is_file(), reason="the instrument model downloads on Liszten's first run"
)
def test_transcribe_instruments_hears_the_notes_played(tmp_path):
    # Plucked A4 (MIDI 69) and C5 (MIDI 72) taking turns for four seconds. The
    # model hears nothing in two seconds of steady tones: too unlike music.
    path = tmp_path / "tones.wav"
    melody = [tone(pitch, 0.5, fade_per_second=30) for pitch in [69, 72] * 4]
    sf.write(path, np.concatenate(melody), SAMPLE_RATE)

    heard = transcribe_instruments(path, progress=lambda line: None)
    pitches = {note.pitch for notes in heard.values() for note in notes}
    assert {69, 72} <= pitches
    assert all(0 <= program < 128 for program in heard)


def test_instrument_checkpoint_uses_fine_tuned_weights_when_named(tmp_path, monkeypatch):
    weights = tmp_path / "finetuned.ckpt"
    weights.write_bytes(b"")
    monkeypatch.setenv(MODEL_ENV_VAR, str(weights))
    lines = []

    assert instrument_checkpoint(lines.append) == weights
    assert lines == ["Hearing instruments with fine-tuned weights: finetuned.ckpt"]


def test_instrument_checkpoint_refuses_a_missing_file(tmp_path, monkeypatch):
    monkeypatch.setenv(MODEL_ENV_VAR, str(tmp_path / "missing.ckpt"))

    with pytest.raises(FileNotFoundError, match="isn't a file"):
        instrument_checkpoint(print)
