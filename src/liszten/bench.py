"""A test bench: made-up songs with known parts, run through Liszten and scored step by step.

Each song is written as MIDI, so its answer key is exact, and every part is
rendered to audio on its own with FluidSynth, so the bench can hear each part
clean. For every part it scores four steps:

- clean: note reading on the part's own audio (the best the models can do)
- stem: the same note reading on the Demucs stem Liszten made (what separation leaves)
- Liszten: the finished track, after the cleanup rules and grid snapping
- +slack: the finished track with 100 ms of timing slack instead of 50 ms

The biggest drop between steps says where the part was lost. Then each song
runs again quieter, with its start cut, and a semitone higher, which should
all score about the same.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

from liszten import transcribe as liszten
from liszten.instruments import import_yourmt3, transcribe_instruments
from liszten.scoring import (
    MELODIC_TARGET,
    ONSET_TOLERANCE_SECONDS,
    RHYTHMIC_TARGET,
    Part,
    best_shift,
    note_f_measure,
    read_midi,
    score_parts,
    shifted,
)

# The General MIDI soundfont that comes with pretty_midi, so the bench sounds
# the same on any clone.
DEFAULT_SOUNDFONT = Path(pretty_midi.__file__).parent / "TimGM6mb.sf2"
SAMPLE_RATE = 44100
PEAK_LEVEL = 0.9  # the mix is scaled so its loudest sample is here
BARS = 16
BEATS_PER_BAR = 4
LOOSE_TOLERANCE_SECONDS = 0.1
# A drop of this many points between two steps counts as a place a part is lost.
DROP_POINTS = 5
# A transformed song should score within this many points of the original
# (the slow journey's margin; run-to-run noise is about half a point).
INVARIANCE_POINTS = 2
QUIETER_DB = 12
CUT_SECONDS = 2.0
TRANSPOSE_SEMITONES = 1
# Drum hits closer together than this are one hit: the bench scores when
# the drums hit, not which drums, so both sides get one note per hit.
SAME_HIT_SECONDS = 0.01
VARIANTS = ["original", "quieter", "cut", "higher"]

MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11]
PROGRESSION = [0, 4, 5, 3]  # I, V, vi, IV, as steps up the scale from the key
NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MELODY_RHYTHMS = [
    [1, 1, 1, 1],
    [0.5, 0.5, 1, 1, 1],
    [1.5, 0.5, 1, 1],
    [2, 1, 1],
    [1, 0.5, 0.5, 2],
    [0.5, 0.5, 0.5, 0.5, 1, 1],
]
REST_CHANCE = 0.15
KICK, SNARE, CLOSED_HAT = 36, 38, 42
# More General MIDI drums, for the genre songs.
SIDE_STICK, CLAP, PEDAL_HAT, OPEN_HAT, CRASH, RIDE = 37, 39, 44, 46, 49, 51
COWBELL, HIGH_CONGA, LOW_CONGA, CLAVES, MARACAS = 56, 62, 64, 75, 70
WALTZ_RHYTHMS = [[1, 1, 1], [2, 1], [1.5, 0.5, 1], [3], [1, 0.5, 0.5, 1]]


# --- Writing the songs ---


@dataclass
class Song:
    name: str
    bpm: float
    key: int  # 0 = C major
    tracks: list[pretty_midi.Instrument]
    beats_per_bar: int = BEATS_PER_BAR

    @property
    def beat_seconds(self) -> float:
        return 60 / self.bpm

    def midi(self, tracks: list[pretty_midi.Instrument] | None = None) -> pretty_midi.PrettyMIDI:
        midi = pretty_midi.PrettyMIDI(initial_tempo=self.bpm)
        midi.instruments = deepcopy(self.tracks if tracks is None else tracks)
        return midi


def scale_pitch(key: int, step: int) -> int:
    """The MIDI pitch `step` steps up the major scale from the key's lowest C-octave root."""
    octave, degree = divmod(step, 7)
    return key + 12 * octave + MAJOR_SCALE[degree]


def into_range(pitch: int, low: int, high: int) -> int:
    """Move a pitch by octaves until it sits in [low, high)."""
    while pitch < low:
        pitch += 12
    while pitch >= high:
        pitch -= 12
    return pitch


def chord_pitches(key: int, bar: int, low: int, high: int) -> list[int]:
    degree = PROGRESSION[bar % len(PROGRESSION)]
    return sorted(into_range(scale_pitch(key, degree + step), low, high) for step in (0, 2, 4))


class Writer:
    """Adds notes to a track in beats, at the song's tempo."""

    def __init__(self, song_bpm: float, program: int, name: str, is_drum: bool = False):
        self.beat_seconds = 60 / song_bpm
        self.track = pretty_midi.Instrument(program=program, name=name, is_drum=is_drum)

    def add(self, pitch: int, start_beat: float, length_beats: float, velocity: int) -> None:
        start = start_beat * self.beat_seconds
        end = (start_beat + length_beats) * self.beat_seconds
        self.track.notes.append(pretty_midi.Note(velocity, pitch, start, end))


def bass_line(
    rng: np.random.Generator, key: int, bpm: float, program: int = 33
) -> pretty_midi.Instrument:
    writer = Writer(bpm, program, "Bass")  # Electric Bass (finger) unless asked
    patterns = [
        [(0, 1), (1, 1), (2, 1), (3, 1)],
        [(0, 1.5), (1.5, 0.5), (2, 1), (3, 1)],
        [(0, 0.5), (0.5, 0.5), (1, 1), (2, 0.5), (2.5, 0.5), (3, 1)],
    ]
    for bar in range(BARS):
        root = into_range(scale_pitch(key, PROGRESSION[bar % len(PROGRESSION)]), 36, 48)
        for index, (start, length) in enumerate(patterns[rng.integers(len(patterns))]):
            pitch = root + (int(rng.choice([7, 12])) if index > 0 and rng.random() < 0.3 else 0)
            writer.add(pitch, bar * BEATS_PER_BAR + start, length * 0.9, 100)
    return writer.track


def piano_chords(rng: np.random.Generator, key: int, bpm: float) -> pretty_midi.Instrument:
    writer = Writer(bpm, 0, "Piano")  # Acoustic Grand Piano
    patterns = [
        [(0, 2), (2, 2)],
        [(0, 1.5), (1.5, 1), (2.5, 1.5)],
        [(0, 1), (1, 1), (2, 1), (3, 1)],
    ]
    for bar in range(BARS):
        for start, length in patterns[rng.integers(len(patterns))]:
            for pitch in chord_pitches(key, bar, 57, 69):
                writer.add(pitch, bar * BEATS_PER_BAR + start, length * 0.95, 80)
    return writer.track


def piano_arpeggio(rng: np.random.Generator, key: int, bpm: float) -> pretty_midi.Instrument:
    """Broken chords in eighth notes, up and back down."""
    writer = Writer(bpm, 0, "Piano")
    order = [0, 1, 2, 3, 2, 1, 0, 1]
    for bar in range(BARS):
        low = chord_pitches(key, bar, 48, 60)
        tones = [*low, low[0] + 12]
        for eighth, index in enumerate(order):
            writer.add(tones[index], bar * BEATS_PER_BAR + eighth / 2, 0.45, 85)
    return writer.track


def melody(
    rng: np.random.Generator,
    key: int,
    bpm: float,
    program: int,
    name: str,
    low: int,
    high: int,
    rhythms: list[list[float]] = MELODY_RHYTHMS,
    beats_per_bar: int = BEATS_PER_BAR,
) -> pretty_midi.Instrument:
    """A tune that starts each bar on a chord tone and moves mostly by step."""
    writer = Writer(bpm, program, name)
    step = next(s for s in range(100) if scale_pitch(key, s) >= (low + high) // 2)
    for bar in range(BARS):
        degree = PROGRESSION[bar % len(PROGRESSION)]
        position = 0.0
        for index, length in enumerate(rhythms[rng.integers(len(rhythms))]):
            if index == 0:
                chord_steps = [
                    s for s in range(step - 3, step + 4) if (s - degree) % 7 in (0, 2, 4)
                ]
                step = min(chord_steps, key=lambda s: abs(s - step))
            else:
                step += int(rng.choice([-2, -1, -1, 1, 1, 2]))
            while scale_pitch(key, step) < low:
                step += 1
            while scale_pitch(key, step) >= high:
                step -= 1
            if index == 0 or rng.random() >= REST_CHANCE:
                writer.add(
                    scale_pitch(key, step), bar * beats_per_bar + position, length * 0.95, 100
                )
            position += length
    return writer.track


def pad(
    rng: np.random.Generator,
    key: int,
    bpm: float,
    program: int = 48,
    name: str = "String Ensemble",
    low: int = 48,
    high: int = 60,
    beats_per_bar: int = BEATS_PER_BAR,
) -> pretty_midi.Instrument:
    """Held chords, one per bar."""
    writer = Writer(bpm, program, name)
    for bar in range(BARS):
        for pitch in chord_pitches(key, bar, low, high):
            writer.add(pitch, bar * beats_per_bar, beats_per_bar * 0.98, 70)
    return writer.track


def pizzicato(
    rng: np.random.Generator,
    key: int,
    bpm: float,
    program: int = 45,
    name: str = "Pizzicato Strings",
    low: int = 55,
    high: int = 67,
) -> pretty_midi.Instrument:
    """Short broken chords in eighth notes."""
    writer = Writer(bpm, program, name)
    order = [0, 1, 2, 1]
    for bar in range(BARS):
        tones = chord_pitches(key, bar, low, high)
        for eighth in range(8):
            writer.add(tones[order[eighth % 4]], bar * BEATS_PER_BAR + eighth / 2, 0.3, 90)
    return writer.track


def drum_kit(rng: np.random.Generator, key: int, bpm: float) -> pretty_midi.Instrument:
    """Kick on 1 and 3, snare on 2 and 4, eighth-note hats, a 16th-note fill every fourth bar."""
    writer = Writer(bpm, 0, "Drums", is_drum=True)
    for bar in range(BARS):
        beat = bar * BEATS_PER_BAR
        for eighth in range(8):
            writer.add(CLOSED_HAT, beat + eighth / 2, 0.25, 70)
        kicks = [0, 2] + ([1.75] if rng.random() < 0.4 else [])
        snares = [1, 3, 3.25, 3.5, 3.75] if bar % 4 == 3 else [1, 3]
        for kick in kicks:
            writer.add(KICK, beat + kick, 0.25, 110)
        for snare in snares:
            writer.add(SNARE, beat + snare, 0.25, 100)
    writer.track.notes.sort(key=lambda note: (note.start, note.pitch))
    return writer.track


# --- Parts for the genre songs (added 2026-12-09) ---
# The original three songs are plain 4/4 pop; these cover swing, 3/4, latin
# syncopation, fast electronic music, and metal, so rules tuned on pop show
# where they break.


def root_of(key: int, bar: int, low: int, high: int) -> int:
    return into_range(scale_pitch(key, PROGRESSION[bar % len(PROGRESSION)]), low, high)


def swung(track: pretty_midi.Instrument, bpm: float) -> pretty_midi.Instrument:
    """Play straight eighths as swing eighths: the off-beat eighth moves to the last triplet."""
    beat_seconds = 60 / bpm

    def swing_time(seconds: float) -> float:
        beat, within = divmod(seconds / beat_seconds, 1)
        within = within * 4 / 3 if within < 0.5 else 2 / 3 + (within - 0.5) * 2 / 3
        return (beat + within) * beat_seconds

    for note in track.notes:
        note.start, note.end = swing_time(note.start), swing_time(note.end)
    return track


def walking_bass(rng: np.random.Generator, key: int, bpm: float) -> pretty_midi.Instrument:
    """Quarter notes walking from each chord's root toward the next one's."""
    writer = Writer(bpm, 32, "Bass")  # Acoustic Bass
    for bar in range(BARS):
        root, next_root = root_of(key, bar, 36, 48), root_of(key, bar + 1, 36, 48)
        steps = [
            root,
            root + int(rng.choice([2, 4])),
            root + 7,
            next_root + int(rng.choice([-1, 1])),
        ]
        for beat, pitch in enumerate(steps):
            writer.add(into_range(pitch, 33, 52), bar * BEATS_PER_BAR + beat, 0.9, 95)
    return writer.track


def swing_comp(rng: np.random.Generator, key: int, bpm: float) -> pretty_midi.Instrument:
    """Electric piano chords on 1 and the swung 'and' of 2, sometimes of 4."""
    writer = Writer(bpm, 4, "Electric Piano")
    for bar in range(BARS):
        hits = [0, 1 + 2 / 3] + ([3 + 2 / 3] if rng.random() < 0.5 else [])
        for start in hits:
            for pitch in chord_pitches(key, bar, 55, 67):
                writer.add(pitch, bar * BEATS_PER_BAR + start, 0.6, 75)
    return writer.track


def swing_drums(rng: np.random.Generator, key: int, bpm: float) -> pretty_midi.Instrument:
    """Ride in the swing pattern, hi-hat pedal on 2 and 4, a soft kick on 1."""
    writer = Writer(bpm, 0, "Drums", is_drum=True)
    for bar in range(BARS):
        beat = bar * BEATS_PER_BAR
        for ride in [0, 1, 1 + 2 / 3, 2, 3, 3 + 2 / 3]:
            writer.add(RIDE, beat + ride, 0.25, 80)
        for pedal in [1, 3]:
            writer.add(PEDAL_HAT, beat + pedal, 0.25, 70)
        writer.add(KICK, beat, 0.25, 70)
    writer.track.notes.sort(key=lambda note: (note.start, note.pitch))
    return writer.track


def waltz_bass(rng: np.random.Generator, key: int, bpm: float) -> pretty_midi.Instrument:
    writer = Writer(bpm, 58, "Bass")  # Tuba, oom on beat 1
    for bar in range(BARS):
        root = root_of(key, bar, 36, 48)
        writer.add(root + (7 if bar % 2 else 0), bar * 3, 0.9, 100)
    return writer.track


def waltz_chords(rng: np.random.Generator, key: int, bpm: float) -> pretty_midi.Instrument:
    writer = Writer(bpm, 21, "Accordion")  # pah-pah on beats 2 and 3
    for bar in range(BARS):
        for beat in (1, 2):
            for pitch in chord_pitches(key, bar, 55, 67):
                writer.add(pitch, bar * 3 + beat, 0.8, 75)
    return writer.track


def tumbao_bass(rng: np.random.Generator, key: int, bpm: float) -> pretty_midi.Instrument:
    """The latin bass that skips the downbeat: the 'and' of 2, then 4."""
    writer = Writer(bpm, 32, "Bass")
    for bar in range(BARS):
        root = root_of(key, bar, 36, 48)
        writer.add(root + 7 if root + 7 < 52 else root - 5, bar * BEATS_PER_BAR + 1.5, 1.4, 100)
        writer.add(root, bar * BEATS_PER_BAR + 3, 0.9, 100)
    return writer.track


def montuno(rng: np.random.Generator, key: int, bpm: float) -> pretty_midi.Instrument:
    """Piano chords mostly off the beat."""
    writer = Writer(bpm, 0, "Piano")
    for bar in range(BARS):
        for start in [0, 0.5, 1.5, 2.5, 3, 3.5]:
            for pitch in chord_pitches(key, bar, 60, 72):
                writer.add(pitch, bar * BEATS_PER_BAR + start, 0.4, 80)
    return writer.track


def latin_percussion(rng: np.random.Generator, key: int, bpm: float) -> pretty_midi.Instrument:
    """3-2 son clave on claves, maracas in eighths, congas, cowbell on the beat."""
    writer = Writer(bpm, 0, "Drums", is_drum=True)
    clave = [0, 1.5, 3, 5, 6]  # over two bars
    for bar in range(BARS):
        beat = bar * BEATS_PER_BAR
        for hit in clave:
            if bar % 2 == hit // 4:
                writer.add(CLAVES, beat + hit % 4, 0.25, 100)
        for eighth in range(8):
            writer.add(MARACAS, beat + eighth / 2, 0.25, 60)
        for conga, start in [(LOW_CONGA, 1.5), (HIGH_CONGA, 3.5), (HIGH_CONGA, 2.5)]:
            writer.add(conga, beat + start, 0.25, 90)
        for quarter in range(4):
            writer.add(COWBELL, beat + quarter, 0.25, 75)
    writer.track.notes.sort(key=lambda note: (note.start, note.pitch))
    return writer.track


def offbeat_synth_bass(rng: np.random.Generator, key: int, bpm: float) -> pretty_midi.Instrument:
    """The EDM bass that ducks under the kick: an eighth on every 'and'."""
    writer = Writer(bpm, 38, "Bass")  # Synth Bass 1
    for bar in range(BARS):
        root = root_of(key, bar, 36, 48)
        for beat in range(4):
            writer.add(root, bar * BEATS_PER_BAR + beat + 0.5, 0.45, 100)
    return writer.track


def edm_drums(rng: np.random.Generator, key: int, bpm: float) -> pretty_midi.Instrument:
    """Four on the floor, claps on 2 and 4, open hats off the beat, a snare build every 8 bars."""
    writer = Writer(bpm, 0, "Drums", is_drum=True)
    for bar in range(BARS):
        beat = bar * BEATS_PER_BAR
        for quarter in range(4):
            writer.add(KICK, beat + quarter, 0.25, 115)
            writer.add(OPEN_HAT, beat + quarter + 0.5, 0.25, 70)
        for clap in [1, 3]:
            writer.add(CLAP, beat + clap, 0.25, 100)
        if bar % 8 == 7:
            for sixteenth in range(8, 16):
                writer.add(SNARE, beat + sixteenth / 4, 0.2, 60 + 5 * (sixteenth - 8))
        if bar % 8 == 0:
            writer.add(CRASH, beat, 0.5, 100)
    writer.track.notes.sort(key=lambda note: (note.start, note.pitch))
    return writer.track


def power_chord_chugs(rng: np.random.Generator, key: int, bpm: float) -> pretty_midi.Instrument:
    """Palm-muted root-and-fifth eighths on a distorted guitar, with a held chord to end a bar."""
    writer = Writer(bpm, 30, "Distortion Guitar")
    for bar in range(BARS):
        root = root_of(key, bar, 40, 52)
        eighths = 6 if rng.random() < 0.5 else 8
        for eighth in range(eighths):
            for pitch in (root, root + 7):
                writer.add(pitch, bar * BEATS_PER_BAR + eighth / 2, 0.4, 110)
        if eighths == 6:
            for pitch in (root, root + 7, root + 12):
                writer.add(pitch, bar * BEATS_PER_BAR + 3, 0.95, 115)
    return writer.track


def metal_bass(rng: np.random.Generator, key: int, bpm: float) -> pretty_midi.Instrument:
    writer = Writer(bpm, 34, "Bass")  # Electric Bass (pick), doubling the guitar's roots
    for bar in range(BARS):
        root = root_of(key, bar, 28, 40)
        for eighth in range(8):
            writer.add(root, bar * BEATS_PER_BAR + eighth / 2, 0.45, 105)
    return writer.track


def metal_drums(rng: np.random.Generator, key: int, bpm: float) -> pretty_midi.Instrument:
    """Double kick in 16ths, snare on 2 and 4 (every 8th in each 4th bar), crash every 4 bars."""
    writer = Writer(bpm, 0, "Drums", is_drum=True)
    for bar in range(BARS):
        beat = bar * BEATS_PER_BAR
        for sixteenth in range(16):
            writer.add(KICK, beat + sixteenth / 4, 0.2, 100)
        snares = [quarter + 0.5 * half for quarter in range(4) for half in (0, 1)]
        for snare in snares if bar % 4 == 3 else [1, 3]:
            writer.add(SNARE, beat + snare, 0.2, 105)
        writer.add(CRASH if bar % 4 == 0 else RIDE, beat, 0.5, 100)
    writer.track.notes.sort(key=lambda note: (note.start, note.pitch))
    return writer.track


def make_songs() -> list[Song]:
    """The bench's songs: three plain pop pieces, then one per genre (added 2026-12-09).

    Fixed seeds, so they are the same every run.
    """

    def song(name, seed, bpm, key, parts, beats_per_bar=BEATS_PER_BAR) -> Song:
        rng = np.random.default_rng(seed)
        return Song(name, bpm, key, [part(rng, key, bpm) for part in parts], beats_per_bar)

    def lead(program, name, low, high, **options):
        return lambda rng, key, bpm: melody(rng, key, bpm, program, name, low, high, **options)

    def pad_of(program, name, low, high, **options):
        return lambda rng, key, bpm: pad(rng, key, bpm, program, name, low, high, **options)

    def plucks_of(program, name, low, high):
        return lambda rng, key, bpm: pizzicato(rng, key, bpm, program, name, low, high)

    def swing(part):
        return lambda rng, key, bpm: swung(part(rng, key, bpm), bpm)

    return [
        song(
            "pop", 1, 112, 0,
            [bass_line, piano_chords, lead(73, "Flute", 72, 91), pad, drum_kit],
        ),
        song(
            "pluck", 2, 96, 7,
            [bass_line, pizzicato, lead(71, "Clarinet", 62, 80), drum_kit],
        ),
        song("duet", 3, 84, 2, [piano_arpeggio, lead(40, "Violin", 67, 86)]),
        song(
            "swing", 4, 132, 5,
            [walking_bass, swing_comp, swing(lead(66, "Tenor Sax", 58, 77)), swing_drums],
        ),
        song(
            "waltz", 5, 150, 10,
            [
                waltz_bass, waltz_chords,
                lead(68, "Oboe", 67, 86, rhythms=WALTZ_RHYTHMS, beats_per_bar=3),
            ],
            beats_per_bar=3,
        ),
        song(
            "latin", 6, 104, 9,
            [tumbao_bass, montuno, lead(56, "Trumpet", 62, 81), latin_percussion],
        ),
        song(
            "edm", 7, 150, 1,
            [
                offbeat_synth_bass, pad_of(89, "Warm Pad", 55, 67),
                lead(81, "Saw Lead", 67, 86), edm_drums,
            ],
        ),
        song(
            "metal", 8, 170, 4,
            [metal_bass, power_chord_chugs, lead(29, "Overdriven Guitar", 64, 83), metal_drums],
        ),
        song(
            "orchestral", 9, 76, 3,
            [
                pad_of(42, "Cello", 36, 50), plucks_of(46, "Harp", 60, 72),
                lead(60, "French Horn", 53, 70), pad_of(48, "String Ensemble", 55, 67),
            ],
        ),
        song(
            "folk", 10, 92, 7,
            [
                lambda rng, key, bpm: bass_line(rng, key, bpm, program=35),  # Fretless
                plucks_of(25, "Acoustic Guitar", 52, 64), lead(22, "Harmonica", 60, 79),
            ],
        ),
    ]  # fmt: skip


# --- Rendering and transforming ---


def render_track(song: Song, track: pretty_midi.Instrument, soundfont: Path) -> np.ndarray:
    """One track's audio, as (channels, samples), from FluidSynth."""
    with tempfile.TemporaryDirectory() as folder:
        midi_path, wav_path = Path(folder) / "part.mid", Path(folder) / "part.wav"
        song.midi([track]).write(str(midi_path))
        subprocess.run(
            ["fluidsynth", "-ni", "-q", "-g", "0.5", "-r", str(SAMPLE_RATE), "-F", str(wav_path)]
            + [str(soundfont), str(midi_path)],
            check=True,
            capture_output=True,
        )
        audio, _ = sf.read(wav_path, always_2d=True)
    return audio.T


def render_parts(
    song: Song, tracks: list[pretty_midi.Instrument], soundfont: Path
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The mix, and each part on its own, scaled together so the mix peaks at PEAK_LEVEL.

    The mix is the parts added up, so each part's own audio is exactly what
    it adds to the song.
    """
    solos = {track.name: render_track(song, track, soundfont) for track in tracks}
    length = max(audio.shape[1] for audio in solos.values())
    solos = {
        name: np.pad(audio, ((0, 0), (0, length - audio.shape[1]))) for name, audio in solos.items()
    }
    mix = sum(solos.values())
    scale = PEAK_LEVEL / np.abs(mix).max()
    return mix * scale, {name: audio * scale for name, audio in solos.items()}


def transpose(tracks: list[pretty_midi.Instrument], semitones: int) -> list[pretty_midi.Instrument]:
    moved = deepcopy(tracks)
    for track in moved:
        if not track.is_drum:
            for note in track.notes:
                note.pitch += semitones
    return moved


def cut_start(tracks: list[pretty_midi.Instrument], seconds: float) -> list[pretty_midi.Instrument]:
    """The answer key once the song's first seconds are cut: a note cut in half is dropped."""
    moved = deepcopy(tracks)
    for track in moved:
        track.notes = [
            pretty_midi.Note(note.velocity, note.pitch, note.start - seconds, note.end - seconds)
            for note in track.notes
            if note.start >= seconds
        ]
    return moved


# --- Reading parts the way Liszten does ---


def destination(track: pretty_midi.Instrument) -> str:
    """The Liszten track (and Demucs stem) a part should end up on."""
    if track.is_drum:
        return "Drums"
    if track.program in liszten.BASS_PROGRAMS:
        return "Bass"
    if track.program < 8:  # General MIDI's pianos
        return "Piano"
    return "Other"


def scoring_notes(track: pretty_midi.Instrument) -> list[pretty_midi.Note]:
    """The notes to score. Drums: one note per hit, whichever drums play there."""
    if not track.is_drum:
        return track.notes
    hits = []
    for note in sorted(track.notes, key=lambda note: note.start):
        if not hits or note.start - hits[-1].start > SAME_HIT_SECONDS:
            hits.append(note)
    return hits


def read_notes(audio_path: Path, where: str) -> list[pretty_midi.Note]:
    """Note reading only, with no cleanup: what the models hear in one stem's audio."""
    if where == "Drums":
        return scoring_notes(liszten.detect_drum_hits(audio_path).track)
    plan = next(plan for plan in liszten.PITCHED_TRACKS if plan.name == where)
    return liszten.transcribe_stem(audio_path, plan).notes


def instrument_class(program: int) -> str:
    """The instrument YourMT3+ could call a program: it hears 34 kinds, not all 128."""
    import_yourmt3()
    from config.vocabulary import MT3_FULL

    return next(
        (name for name, programs in MT3_FULL.items() if program in programs),
        pretty_midi.program_to_instrument_name(program),
    )


def same_instrument(original: pretty_midi.Instrument, found: pretty_midi.Instrument) -> bool:
    """Whether Liszten named a track for the instrument that played it.

    As close as YourMT3+ can tell, plus Liszten's own pizzicato check.
    """
    if original.is_drum or found.is_drum:
        return original.is_drum == found.is_drum
    if instrument_class(original.program) != instrument_class(found.program):
        return False
    return (original.program == liszten.PIZZICATO_STRINGS) == (
        found.program == liszten.PIZZICATO_STRINGS
    )


def expected_shift(start_cut: float, beat_seconds: float) -> float:
    """How far Liszten should move its notes to put the song's bars on FL Studio's bar lines.

    Every bench song's bars start at the start of the song, before any cut.
    """
    return -liszten.first_bar_line(-start_cut, beat_seconds)


# --- Scoring ---


@dataclass
class PartResult:
    part: str
    track: str | None = None  # the Liszten track it was paired with
    right_name: bool = False
    rhythmic: float = 0.0
    melodic: float = 0.0
    loose_rhythmic: float = 0.0
    loose_melodic: float = 0.0
    clean: float | None = None  # note reading on the part's own audio
    stem: float | None = None  # note reading on its Demucs stem
    clean_heard_as: str | None = None  # Other parts: what YourMT3+ called the clean audio
    is_drum: bool = False
    expected_stem: str = ""  # the Demucs stem the part should be on
    found_on_stem: str | None = None  # the stem its Liszten track was made from

    @property
    def main(self) -> float:
        """The score that matters: rhythm for drums, which have no pitch, melody otherwise."""
        return self.rhythmic if self.is_drum else self.melodic

    @property
    def loose_main(self) -> float:
        return self.loose_rhythmic if self.is_drum else self.loose_melodic

    @property
    def target(self) -> float:
        return RHYTHMIC_TARGET if self.is_drum else MELODIC_TARGET

    def lost_at(self) -> str:
        """Where the part loses the most, in words."""
        if self.track is None:
            return "missing: no Liszten track matched it"
        findings = []
        if self.clean is not None and self.stem is not None:
            drops = {
                "note reading": 1 - self.clean,
                "separation": self.clean - self.stem,
                "cleanup and snapping": self.stem - self.main,
            }
            cause, drop = max(drops.items(), key=lambda item: item[1])
            if self.main < self.target and drop * 100 >= DROP_POINTS:
                findings.append(f"{cause} (-{drop * 100:.0f})")
        if (self.loose_main - self.main) * 100 >= DROP_POINTS:
            findings.append(f"timing (+{(self.loose_main - self.main) * 100:.0f} with slack)")
        if not self.right_name:
            findings.append("wrong name")
        if not findings:
            return "passes" if self.main >= self.target else "below target, no single step"
        return "; ".join(findings)


@dataclass
class RunResult:
    variant: str
    bpm_found: float
    moved_ms: float  # how far Liszten moved its notes, against the audio
    expected_moved_ms: float
    tracks: list[str]
    extra_tracks: list[str]
    seconds: float
    parts: list[PartResult] = field(default_factory=list)
    log: list[str] = field(default_factory=list)


def score_run(
    key: list[pretty_midi.Instrument], midi: pretty_midi.PrettyMIDI, song: Song, start_cut: float
) -> tuple[list[PartResult], float, list[str]]:
    """Score Liszten's tracks against the answer key, part by part.

    Returns the parts' results, how far Liszten moved its notes, and its
    tracks that no part was paired with.
    """
    tracks = [track for track in midi.instruments if track.notes]
    originals = [Part(t.name, scoring_notes(t), t.is_drum) for t in key if t.notes]
    estimates = [Part(t.name, scoring_notes(t), t.is_drum) for t in tracks]
    shift = best_shift(originals, estimates, song.beat_seconds)
    estimates = [Part(part.name, shifted(part.notes, shift), part.is_drum) for part in estimates]
    by_name = dict(zip((part.name for part in estimates), zip(estimates, tracks)))

    results = []
    for score, original, key_track in zip(
        score_parts(originals, estimates), originals, [t for t in key if t.notes]
    ):
        result = PartResult(
            original.name, is_drum=key_track.is_drum, expected_stem=destination(key_track)
        )
        if score.matched is not None:
            estimate, track = by_name[score.matched]
            result.track = track.name
            # Liszten's Bass, Piano, and Drums tracks each come from their own
            # stem; every other track is an instrument heard in Other.
            fixed_tracks = [plan.name for plan in liszten.PITCHED_TRACKS] + ["Drums"]
            result.found_on_stem = track.name if track.name in fixed_tracks else "Other"
            result.right_name = same_instrument(key_track, track)
            result.rhythmic, result.melodic = score.rhythmic, score.melodic
            result.loose_rhythmic, result.loose_melodic = (
                note_f_measure(
                    original.notes, estimate.notes, pitch, onset_tolerance=LOOSE_TOLERANCE_SECONDS
                )
                for pitch in (False, True)
            )
        results.append(result)
    paired = {result.track for result in results}
    extra = [track.name for track in tracks if track.name not in paired]
    return results, -shift, extra


def main_score(original: pretty_midi.Instrument, notes: list[pretty_midi.Note]) -> float:
    return note_f_measure(scoring_notes(original), notes, match_pitch=not original.is_drum)


def quiet(line: str) -> None:
    """A progress callback that drops YourMT3+'s progress lines."""


def score_steps(
    key: list[pretty_midi.Instrument], results: list[PartResult], parts_dir: Path, stems_dir: Path
) -> None:
    """Fill in each part's clean and stem scores: note reading on its own audio, then on its stem."""
    by_name = {result.part: result for result in results}
    other_parts = []
    for track in key:
        where = destination(track)
        result = by_name[track.name]
        if where == "Other":
            other_parts.append(track)
            heard = transcribe_instruments(parts_dir / f"{track.name}.wav", quiet)
            notes = sorted((n for ns in heard.values() for n in ns), key=lambda n: n.start)
            result.clean = main_score(track, notes)
            if heard:
                program = max(heard, key=lambda p: len(heard[p]))
                share = len(heard[program]) / len(notes)
                result.clean_heard_as = (
                    f"{pretty_midi.program_to_instrument_name(program)} ({share:.0%} of notes)"
                )
        else:
            result.clean = main_score(track, read_notes(parts_dir / f"{track.name}.wav", where))
            result.stem = main_score(track, read_notes(stems_dir / f"{where.lower()}.wav", where))

    if other_parts:
        # The Other stem holds several parts; pair them with the instruments YourMT3+ hears there.
        heard = transcribe_instruments(stems_dir / "other.wav", quiet)
        candidates = [
            Part(pretty_midi.program_to_instrument_name(p), notes) for p, notes in heard.items()
        ]
        originals = [Part(t.name, scoring_notes(t)) for t in other_parts]
        for score, track in zip(score_parts(originals, candidates), other_parts):
            by_name[track.name].stem = score.melodic


# --- Running the bench ---


def run_liszten(audio: np.ndarray, folder: Path) -> tuple[pretty_midi.PrettyMIDI, list[str], float]:
    folder.mkdir(parents=True, exist_ok=True)
    song_path = folder / "song.wav"
    sf.write(song_path, audio.T, SAMPLE_RATE)
    log = []
    started = time.perf_counter()
    liszten.transcribe_to_file(song_path, folder / "liszten.mid", log.append)
    seconds = time.perf_counter() - started
    (folder / "liszten-log.txt").write_text("\n".join(log) + "\n")
    return read_midi(str(folder / "liszten.mid")), log, seconds


def run_song(song: Song, out: Path, soundfont: Path, variants: list[str]) -> list[RunResult]:
    folder = out / song.name
    if folder.exists():
        shutil.rmtree(folder)
    parts_dir = folder / "parts"
    parts_dir.mkdir(parents=True)
    song.midi().write(str(folder / "answer-key.mid"))
    mix, solos = render_parts(song, song.tracks, soundfont)
    for name, audio in solos.items():
        sf.write(parts_dir / f"{name}.wav", audio.T, SAMPLE_RATE)

    runs = []
    for variant in variants:
        print(f"  {song.name}, {variant}...", flush=True)
        key, audio, start_cut = song.tracks, mix, 0.0
        if variant == "quieter":
            audio = mix * 10 ** (-QUIETER_DB / 20)
        elif variant == "cut":
            key, start_cut = cut_start(song.tracks, CUT_SECONDS), CUT_SECONDS
            audio = mix[:, int(CUT_SECONDS * SAMPLE_RATE) :]
        elif variant == "higher":
            key = transpose(song.tracks, TRANSPOSE_SEMITONES)
            audio, _ = render_parts(song, key, soundfont)

        midi, log, seconds = run_liszten(audio, folder / variant)
        parts, moved, extra = score_run(key, midi, song, start_cut)
        if variant == "original":
            score_steps(song.tracks, parts, parts_dir, folder / variant / "liszten-stems")
        runs.append(
            RunResult(
                variant,
                bpm_found=float(midi.get_tempo_changes()[1][0]),
                moved_ms=moved * 1000,
                expected_moved_ms=expected_shift(start_cut, song.beat_seconds) * 1000,
                tracks=[track.name for track in midi.instruments if track.notes],
                extra_tracks=extra,
                seconds=seconds,
                parts=parts,
                log=log,
            )
        )
    return runs


def percent(value: float | None) -> str:
    return "  -  " if value is None else f"{value * 100:5.1f}"


def format_song(song: Song, runs: list[RunResult]) -> list[str]:
    original = runs[0]
    seconds = BARS * song.beats_per_bar * song.beat_seconds
    lines = [
        f"== {song.name}: {', '.join(t.name for t in song.tracks)}",
        (
            f"   {song.bpm:g} BPM, {song.beats_per_bar}/4, {NOTE_NAMES[song.key]} major, "
            f"{BARS} bars ({seconds:.0f} s)"
        ),
        "",
        f"Tempo found: {original.bpm_found:.2f} BPM (true {song.bpm:g})"
        + ("" if abs(original.bpm_found / song.bpm - 1) < 0.01 else "  <-- WRONG TEMPO"),
        f"Notes moved by Liszten: {original.moved_ms:+.0f} ms (expected {original.expected_moved_ms:+.0f})"
        + ("" if abs(original.moved_ms - original.expected_moved_ms) <= 20 else "  <-- UNEXPECTED"),
        f"Tracks: {', '.join(original.tracks)}",
    ]
    if original.extra_tracks:
        lines.append(f"Tracks with no part behind them: {', '.join(original.extra_tracks)}")
    lines += [
        "",
        (
            f"{'Part':<18} {'Liszten track':<20} {'Name':<5} {'Clean':>5} {'Stem':>5} "
            f"{'Final':>5} {'Slack':>5} {'Rhythm':>6}  Lost most at"
        ),
    ]
    for part in original.parts:
        lines.append(
            f"{part.part[:18]:<18} {(part.track or '(none)')[:20]:<20} "
            f"{'ok' if part.right_name else 'NO':<5} {percent(part.clean)} {percent(part.stem)} "
            f"{percent(part.main)} {percent(part.loose_main)} {percent(part.rhythmic):>6}  "
            f"{part.lost_at()}"
        )
    for part in original.parts:
        if part.found_on_stem not in (None, part.expected_stem):
            lines.append(
                f"{part.part} was found on a track from the {part.found_on_stem} stem, "
                f"not the {part.expected_stem} stem (its Stem score is the {part.expected_stem} stem)."
            )
        if part.clean_heard_as:
            lines.append(f"On its own audio, YourMT3+ heard {part.part} as {part.clean_heard_as}.")

    if len(runs) > 1:
        lines += ["", "Changed songs (final score, and the change from the original):"]
        lines.append(f"{'Part':<18} " + " ".join(f"{run.variant:>15}" for run in runs))
        for index, part in enumerate(original.parts):
            cells = []
            for run in runs:
                score = run.parts[index].main
                change = (score - part.main) * 100
                flag = "!" if abs(change) > INVARIANCE_POINTS else " "
                cell = (
                    f"{score * 100:.1f}"
                    if run is original
                    else f"{score * 100:.1f} ({change:+.1f})"
                )
                cells.append(f"{cell:>14}{flag if run is not original else ' '}")
            lines.append(f"{part.part[:18]:<18} " + " ".join(cells))
        for run in runs[1:]:
            notes = []
            if sorted(run.tracks) != sorted(original.tracks):
                gone = sorted(set(original.tracks) - set(run.tracks))
                new = sorted(set(run.tracks) - set(original.tracks))
                notes.append(
                    "tracks changed"
                    + (f", lost {', '.join(gone)}" if gone else "")
                    + (f", gained {', '.join(new)}" if new else "")
                )
            if abs(run.bpm_found / song.bpm - 1) >= 0.01:
                notes.append(f"tempo {run.bpm_found:.2f}")
            if abs(run.moved_ms - run.expected_moved_ms) > 20:
                notes.append(f"moved {run.moved_ms:+.0f} ms, expected {run.expected_moved_ms:+.0f}")
            lines.append(
                f"  {run.variant}: "
                + ("; ".join(notes) if notes else "same tracks, tempo, and alignment")
            )
    lines.append("")
    return lines


def format_report(results: dict[str, tuple[Song, list[RunResult]]], soundfont: Path) -> str:
    lines = [
        "Liszten test bench",
        f"Soundfont: {soundfont.name}. Scores are melodic % for pitched parts, rhythmic % for drums,",
        (
            f"onsets within {ONSET_TOLERANCE_SECONDS * 1000:.0f} ms. Targets: {MELODIC_TARGET:.0%} melodic, "
            f"{RHYTHMIC_TARGET:.0%} rhythmic."
        ),
        "Clean: note reading on the part's own audio. Stem: on Liszten's Demucs stem.",
        (
            f"Final: Liszten's track. Slack: Final with {LOOSE_TOLERANCE_SECONDS * 1000:.0f} ms timing slack. "
            "Rhythm: Final, any pitch."
        ),
        (
            f"A step that drops {DROP_POINTS} points or more counts as where a part is lost. "
            f"'!' marks a change of more than {INVARIANCE_POINTS} points."
        ),
        "",
    ]
    for song, runs in results.values():
        lines += format_song(song, runs)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Liszten on made-up songs with known parts and report where each part is lost."
    )
    songs = {song.name: song for song in make_songs()}
    parser.add_argument("--songs", nargs="+", choices=list(songs), default=list(songs))
    parser.add_argument("--soundfont", type=Path, default=DEFAULT_SOUNDFONT)
    parser.add_argument(
        "--only-original", action="store_true", help="skip the quieter, cut, and higher versions"
    )
    parser.add_argument("--out", type=Path, default=Path("output") / "bench")
    args = parser.parse_args()
    if shutil.which("fluidsynth") is None:
        parser.error("FluidSynth renders the songs: install it with `brew install fluid-synth`")
    if not args.soundfont.is_file():
        parser.error(f"no soundfont at {args.soundfont}")

    variants = VARIANTS[:1] if args.only_original else VARIANTS
    results = {}
    started = time.perf_counter()
    for name in args.songs:
        results[name] = songs[name], run_song(songs[name], args.out, args.soundfont, variants)
    report = format_report(results, args.soundfont)
    report += f"\nBench took {time.perf_counter() - started:.0f} s.\n"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "bench-report.txt").write_text(report)
    print(report)
    print(f"Report: {args.out / 'bench-report.txt'}")
    # Every number, for comparing with a later run. Scores and flags read
    # from MIDI files are numpy values, which json can't write itself.
    (args.out / "bench-results.json").write_text(
        json.dumps(
            {name: [asdict(run) for run in runs] for name, (_, runs) in results.items()},
            indent=1,
            default=lambda value: value.item(),
        )
    )
