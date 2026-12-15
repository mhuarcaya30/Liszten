import json

import numpy as np
import pytest
import soundfile as sf
import torch

from liszten.finetune import (
    freeze_listening_parts,
    load_song,
    split_songs,
    start_training_step,
)
from liszten.instruments import segment_seconds, task_manager, tokens_to_notes

SAMPLE_RATE = 16000


def write_song(folder, seconds, notes_by_program):
    folder.mkdir()
    sf.write(
        folder / "other.wav", np.zeros(int(seconds * SAMPLE_RATE), dtype="float32"), SAMPLE_RATE
    )
    labels = {"notes": {str(program): notes for program, notes in notes_by_program.items()}}
    (folder / "labels.json").write_text(json.dumps(labels))


def test_load_song_gives_each_segment_its_own_notes(tmp_path):
    # 5 seconds is three segments of about 2.05 s; a note in the first and
    # one in the third (Flute is program 73).
    write_song(tmp_path / "song", 5.0, {73: [[72, 0.5, 1.0], [76, 4.5, 4.9]]})

    song = load_song(tmp_path / "song")

    length = round(segment_seconds() * SAMPLE_RATE)
    assert song.segments.shape == (3, 1, length)
    assert song.tokens.shape[:2] == (3, 1)
    heard = tokens_to_notes([song.tokens.numpy()], 3)
    flute = task_manager().tokenizer.codec.inverse_vocab_program.get(73, 73)
    assert [(n.pitch, round(n.start, 2)) for n in heard[flute]] == [(72, 0.5), (76, 4.5)]


def test_split_songs_holds_out_the_last_songs_by_name(tmp_path):
    folders = [tmp_path / f"train-{n}" for n in (1003, 1000, 1002, 1001)]

    train, held_out = split_songs(folders, held_out=2)

    assert [f.name for f in train] == ["train-1000", "train-1001"]
    assert [f.name for f in held_out] == ["train-1002", "train-1003"]
    with pytest.raises(ValueError):
        split_songs(folders[:2], held_out=2)


class TinyModel(torch.nn.Module):
    """Named like YourMT3+'s halves: the listening parts and the note-writing parts."""

    def __init__(self):
        super().__init__()
        self.spectrogram = torch.nn.Linear(4, 4)
        self.encoder = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.5))
        self.decoder = torch.nn.Linear(4, 3)
        self.lm_head = torch.nn.Linear(3, 2)


def test_freeze_listening_parts_trains_only_the_note_writing_half():
    model = TinyModel()

    learning = freeze_listening_parts(model)
    start_training_step(model, decoder_only=True)

    assert learning == (4 * 3 + 3) + (3 * 2 + 2)  # decoder and lm_head weights
    assert not any(w.requires_grad for w in model.encoder.parameters())
    assert not any(w.requires_grad for w in model.spectrogram.parameters())
    assert all(w.requires_grad for w in model.decoder.parameters())
    assert not model.encoder.training  # hears as in Liszten: no dropout
    assert model.decoder.training
