"""Training songs for fine-tuning YourMT3+: Demucs Other stems with exact note labels.

Each song is written as MIDI with the bench's part writers, with new seeds and
instruments drawn from the ones YourMT3+ knows, rendered with one of several
General MIDI soundfonts that ship with FL Studio, mixed, and split by Demucs
exactly as Liszten splits a real song. YourMT3+ hears the Other stem inside
Liszten, so that is what is saved, next to the notes that belong on it.

The bench's songs, seeds, and soundfont (TimGM6mb) are never used here, so the
bench stays a fair test of the fine-tuned model.
"""

import argparse
import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
import soundfile as sf

from liszten import bench
from liszten import transcribe as liszten
from liszten.instruments import notes_to_tokens, segment_seconds, task_manager, tokens_to_notes

FL_SOUNDFONTS = Path(
    "/Applications/FL Studio 2026.app/Contents/Resources/FL/Data/Patches/Soundfonts"
)
SHANS_ARCHIVE = FL_SOUNDFONTS / "The ULTIMATE Shans General Midi Archive v2"
# Several General MIDI soundfonts, so the model learns instruments rather than
# one soundfont's sounds. The first is the one challenge was made with.
SOUNDFONTS = [
    FL_SOUNDFONTS / "SGM-v2.01-NicePianosGuitarsBass-V1.2.sf2",
    SHANS_ARCHIVE / "SGM-128 v1.17.sf2",
    SHANS_ARCHIVE / "SGM-150 1.3.sf2",
    SHANS_ARCHIVE / "SGM-180 v1.5.sf2",
    SHANS_ARCHIVE / "Shan SGM-X28 v1.0.SF2",
]
DEFAULT_OUT = Path.home() / ".cache" / "liszten" / "training-data"
FIRST_SEED = 1000  # the bench uses seeds 1 to 3
MODEL_SAMPLE_RATE = 16000  # what YMT3+ listens at
# A label note comes back from the tokenizer within one of its time steps.
TOKEN_STEP_SECONDS = 0.01

# Instruments for the Other stem, all among YMT3+'s 34, with a range each
# plays in: (General MIDI program, name, lowest pitch, highest pitch + 1).
LEADS = [
    (73, "Flute", 72, 91),
    (71, "Clarinet", 55, 80),
    (68, "Oboe", 62, 84),
    (65, "Alto Sax", 55, 77),
    (56, "Trumpet", 58, 80),
    (40, "Violin", 60, 88),
    (80, "Square Lead", 60, 84),
    (27, "Electric Guitar (clean)", 52, 76),
]
PADS = [
    (48, "String Ensemble", 48, 60),
    (89, "Warm Pad", 48, 60),
    (19, "Church Organ", 48, 60),
    (52, "Choir Aahs", 55, 67),
    (61, "Brass Section", 50, 62),
]
PLUCKS = [
    (45, "Pizzicato Strings", 55, 67),
    (24, "Acoustic Guitar (nylon)", 52, 64),
    (46, "Orchestral Harp", 55, 67),
    (12, "Marimba", 60, 72),
]
BASS_CHANCE, DRUMS_CHANCE, PIANO_CHANCE = 0.7, 0.7, 0.35
SECOND_LEAD_CHANCE = 0.3  # two tunes at once: the hardest case to keep apart
BPM_RANGE = (70, 170)


def make_training_song(seed: int) -> bench.Song:
    """A made-up song with one to four Other parts, and maybe bass, drums, and piano."""
    rng = np.random.default_rng(seed)
    key = int(rng.integers(12))
    bpm = float(rng.integers(*BPM_RANGE))
    tracks = []
    if rng.random() < BASS_CHANCE:
        tracks.append(bench.bass_line(rng, key, bpm))
    if rng.random() < PIANO_CHANCE:
        writer = bench.piano_chords if rng.random() < 0.5 else bench.piano_arpeggio
        tracks.append(writer(rng, key, bpm))

    def pick(choices):
        return choices[rng.integers(len(choices))]

    leads = [pick(LEADS)]
    if rng.random() < SECOND_LEAD_CHANCE:
        leads.append(pick([lead for lead in LEADS if lead != leads[0]]))
    for program, name, low, high in leads:
        tracks.append(bench.melody(rng, key, bpm, program, name, low, high))
    if rng.random() < 0.6:
        tracks.append(bench.pad(rng, key, bpm, *pick(PADS)))
    if rng.random() < 0.5:
        tracks.append(bench.pizzicato(rng, key, bpm, *pick(PLUCKS)))
    if rng.random() < DRUMS_CHANCE:
        tracks.append(bench.drum_kit(rng, key, bpm))
    return bench.Song(f"train-{seed}", bpm, key, tracks)


def label_notes(song: bench.Song) -> dict[int, list[pretty_midi.Note]]:
    """The notes YMT3+ should hear on the Other stem: every pitched part but the bass.

    Pianos are included: Demucs puts part of a piano on Other, and Liszten
    folds what YMT3+ hears there into the Piano track.
    """
    labels: dict[int, list[pretty_midi.Note]] = {}
    for track in song.tracks:
        if not track.is_drum and bench.destination(track) != "Bass":
            labels.setdefault(track.program, []).extend(track.notes)
    return labels


def segment_count(audio_samples: int) -> int:
    return math.ceil(audio_samples / round(segment_seconds() * MODEL_SAMPLE_RATE))


@dataclass
class RoundTrip:
    expected: int
    matched: int

    @property
    def exact(self) -> bool:
        return self.matched == self.expected


def check_round_trip(labels: dict[int, list[pretty_midi.Note]], segments: int) -> RoundTrip:
    """Turn the labels into tokens and back, and count the notes that come back the same.

    The same means the same instrument group (the tokenizer writes each group
    as its first program), the same pitch, and a start and end within one
    tokenizer time step. A note cut short where a later note of its pitch
    starts counts with its shortened end, as the tokenizer is given it.
    """
    group = task_manager().tokenizer.codec.inverse_vocab_program
    expected = []
    for program, notes in labels.items():
        ordered = sorted(notes, key=lambda note: note.start)
        for index, note in enumerate(ordered):
            later = [n.start for n in ordered[index + 1 :] if n.pitch == note.pitch]
            end = min([note.end, *later])
            expected.append((group.get(program, program), note.pitch, note.start, end))
    returned = tokens_to_notes([notes_to_tokens(labels, segments)], segments)
    remaining = [
        (program, note.pitch, note.start, note.end)
        for program, notes in returned.items()
        for note in notes
    ]
    matched = 0
    for program, pitch, start, end in expected:
        for candidate in remaining:
            if (
                candidate[:2] == (program, pitch)
                and abs(candidate[2] - start) <= TOKEN_STEP_SECONDS
                and abs(candidate[3] - end) <= TOKEN_STEP_SECONDS
            ):
                remaining.remove(candidate)
                matched += 1
                break
    return RoundTrip(len(expected), matched)


def other_stem(song: bench.Song, soundfont: Path) -> np.ndarray:
    """The song's Demucs Other stem (other, guitar, and vocals together), mono at 16 kHz."""
    mix, _ = bench.render_parts(song, song.tracks, soundfont)
    with tempfile.TemporaryDirectory() as folder:
        mix_path = Path(folder) / "mix.wav"
        sf.write(mix_path, mix.T, bench.SAMPLE_RATE)
        stems, sample_rate = liszten.separate(mix_path)
    other = librosa.to_mono(sum(stems[name] for name in liszten.OTHER_STEMS))
    return librosa.resample(other, orig_sr=sample_rate, target_sr=MODEL_SAMPLE_RATE)


def write_song(song: bench.Song, soundfont: Path, folder: Path) -> RoundTrip:
    """Save one training song: its Other stem, its labels, and its full MIDI."""
    folder.mkdir(parents=True, exist_ok=True)
    audio = other_stem(song, soundfont)
    sf.write(folder / "other.wav", audio, MODEL_SAMPLE_RATE)
    song.midi().write(str(folder / "song.mid"))
    labels = label_notes(song)
    (folder / "labels.json").write_text(
        json.dumps(
            {
                "soundfont": soundfont.name,
                "bpm": song.bpm,
                "parts": [track.name for track in song.tracks],
                "notes": {
                    str(program): [[note.pitch, note.start, note.end] for note in notes]
                    for program, notes in labels.items()
                },
            },
            indent=1,
        )
    )
    return check_round_trip(labels, segment_count(len(audio)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Make training songs for fine-tuning YourMT3+.")
    parser.add_argument("--songs", type=int, default=20, help="how many songs (default 20)")
    parser.add_argument("--first", type=int, default=0, help="first song number (default 0)")
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help=f"where (default {DEFAULT_OUT})"
    )
    args = parser.parse_args()
    missing = [path for path in SOUNDFONTS if not path.is_file()]
    if missing:
        parser.error(
            "soundfont not found (is FL Studio installed?): " + ", ".join(map(str, missing))
        )

    failures = 0
    for number in range(args.first, args.first + args.songs):
        song = make_training_song(FIRST_SEED + number)
        soundfont = SOUNDFONTS[number % len(SOUNDFONTS)]
        result = write_song(song, soundfont, args.out / song.name)
        failures += not result.exact
        print(
            f"{song.name}: {len(song.tracks)} parts ({', '.join(t.name for t in song.tracks)}), "
            f"{soundfont.name}; labels round trip {result.matched}/{result.expected}"
            + ("" if result.exact else "  NOT EXACT")
        )
    print(
        f"\n{args.songs} songs in {args.out}; {failures} with labels that don't round-trip exactly"
    )
