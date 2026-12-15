"""Hear which instrument plays each note, with the YourMT3+ model.

Basic Pitch writes every note in a recording onto one track. YourMT3+ (see
vendor/yourmt3/README.md) also names the instrument playing each note, from 34
instruments such as String Ensemble, Oboe, and Trumpet, so a stem holding
several instruments can be split into one track per instrument.
"""

import contextlib
import functools
import hashlib
import io
import os
import sys
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
import torch

YOURMT3_DIR = Path(__file__).parent / "vendor" / "yourmt3"
# The YMT3+ model, pinned to one revision of the authors' Space so the file
# can't change under us; its checksum is checked after downloading.
CHECKPOINT_URL = (
    "https://huggingface.co/spaces/mimbres/YourMT3/resolve/"
    "5e66c1ea173a8186e0d20432b841d3180cc015b5/amt/logs/2024/"
    "notask_all_cross_v6_xk2_amp0811_gm_ext_plus_nops_b72/checkpoints/model.ckpt"
)
CHECKPOINT_SHA256 = "76673d4289aae1a66984b3fee59157d484cda8fdf9b56279251b137321d448e6"
CHECKPOINT_PATH = Path.home() / ".cache" / "liszten" / "yourmt3-plus.ckpt"
# Set to a fine-tuned checkpoint (from liszten-finetune) to hear instruments with
# it instead of the original model, so the two can be scored side by side.
MODEL_ENV_VAR = "LISZTEN_INSTRUMENT_MODEL"
TASK = "mt3_full_plus"  # 34 instruments, plus singing and drums
BATCH_SIZE = 8  # audio segments decoded at once
NOTE_VELOCITY = 100  # YourMT3+ hears whether a note plays, not how loudly
# The CPU, not the Mac's GPU: this PyTorch version can't run the model's
# spectrogram on the GPU, the CPU takes about 12 seconds for a 2-minute stem,
# and it gives exactly the same notes every run.
DEVICE = "cpu"
# YourMT3+ writes each of its 34 instruments as the first General MIDI program
# of its group (all saxes as 64, Soprano Sax), so its programs play in FL as
# they are, except singing, which General MIDI has no program for.
SUNG_PROGRAMS = {100: 53, 101: 52}  # Singing Voice -> Voice Oohs, chorus -> Choir Aahs


def instrument_checkpoint(progress: Callable[[str], None]) -> Path:
    """The weights to hear instruments with: a fine-tuned file if MODEL_ENV_VAR names one."""
    chosen = os.environ.get(MODEL_ENV_VAR, "").strip()
    if not chosen:
        return download_checkpoint(progress)
    path = Path(chosen).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{MODEL_ENV_VAR} names {path}, which isn't a file")
    progress(f"Hearing instruments with fine-tuned weights: {path.name}")
    return path


def download_checkpoint(progress: Callable[[str], None]) -> Path:
    """Download the model on first use, and check it's the expected file."""
    if CHECKPOINT_PATH.is_file():
        return CHECKPOINT_PATH
    progress("Downloading the instrument model (540 MB, first run only)...")
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    partial = CHECKPOINT_PATH.with_suffix(".part")
    urllib.request.urlretrieve(CHECKPOINT_URL, partial)
    digest = hashlib.sha256()
    with open(partial, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        partial.unlink()
        raise RuntimeError("The instrument model download was corrupted. Try again.")
    partial.rename(CHECKPOINT_PATH)
    return CHECKPOINT_PATH


def import_yourmt3() -> None:
    """Let Python find YourMT3's code, which uses top-level names like `model`."""
    if str(YOURMT3_DIR) not in sys.path:
        sys.path.append(str(YOURMT3_DIR))


def segment_seconds() -> float:
    """How much audio YMT3+ listens to at a time (about 2.05 seconds)."""
    import_yourmt3()
    from config.config import audio_cfg

    return audio_cfg["input_frames"] / audio_cfg["sample_rate"]


def max_shift_steps() -> int:
    """The tokenizer's longest time step within a segment, as YourMT3's own loader sets it."""
    import_yourmt3()
    from config.config import shared_cfg

    seconds_per_step = shared_cfg["TOKENIZER"]["shift_step_ms"] / 1000
    return int(segment_seconds() // seconds_per_step + 2)


@functools.cache
def task_manager():
    """YMT3+'s tokenizer settings: how notes turn into the tokens the model reads and writes."""
    import_yourmt3()
    from utils.task_manager import TaskManager

    return TaskManager(task_name=TASK, max_shift_steps=max_shift_steps())


@functools.cache
def load_model(checkpoint: Path):
    """The YMT3+ model, ready to transcribe. Kept in memory for the next song."""
    import_yourmt3()
    from config.config import audio_cfg, model_cfg, shared_cfg
    from model.ymt3 import YourMT3

    # The settings YourMT3's own loader (model_helper.py) uses for YMT3+.
    shared_cfg = deepcopy(shared_cfg)
    shared_cfg["TOKENIZER"]["max_shift_steps"] = max_shift_steps()
    model_cfg = deepcopy(model_cfg)
    model_cfg["use_task_conditional_encoder"] = True
    model_cfg["use_task_conditional_decoder"] = True

    # YourMT3 prints all of its settings while it is built.
    with contextlib.redirect_stdout(io.StringIO()):
        model = YourMT3(
            audio_cfg=audio_cfg,
            model_cfg=model_cfg,
            shared_cfg=shared_cfg,
            optimizer=None,
            task_manager=task_manager(),
            eval_subtask_key="default",
            write_output_dir=None,
        )
    # The original checkpoint also stores its training settings as Python
    # objects, so it needs weights_only=False: safe only because its checksum
    # was verified. A fine-tuned file holds only weights and numbers, so it is
    # read with weights_only=True and can't run code.
    original = checkpoint == CHECKPOINT_PATH
    state = torch.load(checkpoint, map_location=DEVICE, weights_only=not original)["state_dict"]
    # The pitch-shift layer is a training-time augmentation, not part of the model.
    state = {key: value for key, value in state.items() if "pitchshift" not in key}
    missing, _ = model.load_state_dict(state, strict=False)
    missing = [key for key in missing if "pitchshift" not in key]
    if missing:
        raise RuntimeError(f"The instrument model is missing {len(missing)} weights")
    return model.eval()


def transcribe_instruments(
    audio_path: Path, progress: Callable[[str], None] = print
) -> dict[int, list[pretty_midi.Note]]:
    """The pitched notes in a recording, grouped by the instrument YourMT3+ hears.

    Each instrument is keyed by its General MIDI program. Drums are left out:
    Liszten finds drum hits on the drum stem.
    """
    model = load_model(instrument_checkpoint(progress))
    import_yourmt3()
    from utils.audio import slice_padded_array

    # The model listens to a few seconds at a time, in mono at its own rate.
    sample_rate = model.audio_cfg["sample_rate"]
    segment_length = model.audio_cfg["input_frames"]
    audio, _ = librosa.load(audio_path, sr=sample_rate, mono=True)
    segments = slice_padded_array(audio[None], segment_length, segment_length)
    segments = torch.from_numpy(segments.astype("float32")).unsqueeze(1).to(DEVICE)
    with torch.no_grad():
        tokens, _ = model.inference_file(bsz=BATCH_SIZE, audio_segments=segments)
    return tokens_to_notes(tokens, len(segments))


def tokens_to_notes(
    tokens: list[np.ndarray], segment_count: int
) -> dict[int, list[pretty_midi.Note]]:
    """Turn YMT3+ tokens, in batches of (segments, channels, length), back into notes.

    A note held across the end of a segment is joined to its continuation in
    the next one. Drums are left out.
    """
    import_yourmt3()
    from utils.event2note import merge_zipped_note_events_and_ties_to_notes

    manager = task_manager()
    segment_starts = [i * segment_seconds() for i in range(segment_count)]
    by_instrument = defaultdict(list)
    for channel in range(manager.num_decoding_channels):
        events = manager.detokenize_list_batches(
            [batch[:, channel, :] for batch in tokens], segment_starts, return_events=True
        )[0]
        notes, _ = merge_zipped_note_events_and_ties_to_notes(events)
        for note in notes:
            if not note.is_drum and note.offset > note.onset:
                program = SUNG_PROGRAMS.get(note.program, note.program)
                by_instrument[program].append(
                    pretty_midi.Note(NOTE_VELOCITY, note.pitch, note.onset, note.offset)
                )
    for notes in by_instrument.values():
        notes.sort(key=lambda note: (note.start, note.pitch))
    return dict(by_instrument)


def notes_to_tokens(
    notes_by_program: dict[int, list[pretty_midi.Note]], segment_count: int
) -> np.ndarray:
    """The tokens YMT3+ should write for these notes, one row per segment: (segments, 1, length).

    The training labels. Notes are trimmed where they overlap a later note of
    the same pitch and program, as YourMT3's own training data is, and each
    segment carries the notes still held from the one before it.
    """
    import_yourmt3()
    from utils.note2event import (
        note2note_event,
        slice_multiple_note_events_and_ties_to_bundle,
        trim_overlapping_notes,
        validate_notes,
    )
    from utils.note_event_dataclasses import Note

    notes = [
        Note(
            is_drum=False,
            program=program,
            onset=note.start,
            offset=note.end,
            pitch=note.pitch,
            velocity=1,  # YMT3+ only hears whether a note plays
        )
        for program, program_notes in notes_by_program.items()
        for note in program_notes
    ]
    notes = trim_overlapping_notes(validate_notes(notes))
    events = note2note_event(notes)
    starts = [i * segment_seconds() for i in range(segment_count)]
    segments = slice_multiple_note_events_and_ties_to_bundle(events, starts, segment_seconds())
    return task_manager().tokenize_note_events_batch(segments)
