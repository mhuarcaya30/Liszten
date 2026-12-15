"""Turn a song (WAV or MP3) into a MIDI file with one track per instrument.

Demucs first splits the song into stems (bass, piano, drums, and the rest);
the piano stem comes from BS-RoFormer SW instead, which separates piano more
cleanly. Basic Pitch transcribes the bass and piano stems into notes, and YourMT3+
splits the rest into one track per instrument it hears there. Drum hits are
found on the drum stem and named kick, snare or rim click, or hi-hat. Last, every
note snaps to the song's beat grid, and the tempo is written into the file.
"""

import argparse
import contextlib
import io
import itertools
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
import scipy.signal
import soundfile as sf
import torch
from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.inference import predict
from beat_this.inference import Audio2Beats
from demucs.apply import apply_model
from demucs.pretrained import get_model

from liszten.drums import CLOSED_HI_HAT, middle_on_pattern, middle_repeats, name_drum_hits
from liszten.errors import SongProblem
from liszten.instruments import transcribe_instruments
from liszten.repeats import vote_on_drum_hits, vote_on_notes
from liszten.report import find_ghost_notes, format_run_report

# The Demucs model that also splits off piano and guitar, not just
# drums, bass, vocals, and "other".
SEPARATION_MODEL = "htdemucs_6s"
# The piano stem comes from BS-RoFormer SW (by jarredou), run through the
# audio-separator package in an environment of its own, since it needs a newer
# torch than Demucs and Basic Pitch use here. Measured 2026-12-05 against
# Demucs's piano stem: Local Forecast's Electric Piano 34.0 to 52.3% melodic,
# challenge's Piano 74.3 to 85.1. Its license is unclear (unknown on its
# Hugging Face page, CC-BY-NC-SA-4.0 in one listing), so the README asks for
# non-commercial use. The model (672 MB) downloads on first use.
PIANO_SEPARATOR = "audio-separator[cpu]==0.49.1"
PIANO_SEPARATION_MODEL = "BS-Roformer-SW.ckpt"
PIANO_MODEL_DIR = Path.home() / ".cache" / "liszten" / "audio-separator"
# A note is dropped as bleed if its stem is more than this many decibels
# below the stem's playing level where the note starts. On challenge.wav,
# real notes start within about 27 dB and bleed sits around 35-46 dB below.
BLEED_GATE_DB = 30
LOUDNESS_HOP = 512  # audio samples per loudness measurement (about 12 ms)
# A track is left out if its stem's playing level is more than this many
# decibels below the loudest stem's: the instrument isn't in the song. On
# challenge.wav the quietest real stem (drums) is 20 dB below the loudest;
# Sneaky Snitch's piano stem, with no piano in the song, is 63 dB below.
EMPTY_STEM_DB = 40
# A song whose loudest moment is quieter than this (dB below full scale) is
# silence: real music, even a quiet fade, peaks far above it.
SILENT_PEAK_DB = -60
# A note that starts on a drum hit and more than this many decibels below
# its stem's playing level is drum bleed: a snare hit leaking into the stem.
# On Sneaky Snitch these notes sit 17-22 dB below, inside snare rolls; real
# bass notes on drum hits start within a few decibels of the playing level.
DRUM_BLEED_DB = 15
DRUM_HIT_WINDOW = 0.05  # seconds between a note's start and a drum hit
# A bass note an octave above a louder note starting within this many seconds
# is the louder note's overtone, not a second note: a bass plays one at a time.
OCTAVE_GHOST_WINDOW = 0.06
# A drum roll's strokes come too fast for onset detection to tell apart, but
# the snare's rattle (1-10 kHz) stays within ROLL_SUSTAIN_DB of the stem's
# playing level the whole time, where a single hit fades 15 dB or more within
# 0.2 seconds. On Sneaky Snitch's rolls it stays within about 2 dB.
ROLL_BAND = (1000, 10000)  # Hz
ROLL_SUSTAIN_DB = 6
ROLL_MIN_SECONDS = 0.35  # a shorter loud stretch is one hit ringing out
# A drum hit starts a little before the peak of its attack. Moving back to the
# quietest point before the peak works on a sparse beat, but in a busy one that
# point is the gap between hits, so hits came out early (Local Forecast -58 ms,
# challenge -41 ms); the peak alone is late on a soft snare (Sneaky Snitch +35
# ms). So a hit moves back from its peak by at most this much. Measured
# 2026-11-30, hits within 50 ms of the key: Local Forecast 24 to 71%, challenge
# 75 to 96%, Sneaky Snitch 66.0 to 65.6%.
MAX_DRUM_BACKTRACK_SECONDS = 0.02
ROLL_TAIL_SECONDS = 0.1  # the rattle stays loud this long after the last stroke
# The snare's body, where a roll's separate strokes show as small peaks.
SNARE_BODY_BAND = (150, 600)  # Hz
FINE_HOP_SECONDS = 0.0025
# A roll's strokes split the beat evenly: from half beats down to 64th notes.
ROLL_SUBDIVISIONS = np.array([2, 4, 8, 16])
# Notes snap to 16th notes, or to eighth-note triplets in a beat whose notes
# sit much closer to the triplet grid: their squared distance from it is less
# than TRIPLET_PREFERENCE times their squared distance from the 16th grid.
STRAIGHT_SLOTS = 4  # grid slots per beat
TRIPLET_SLOTS = 3
TRIPLET_PREFERENCE = 0.5
# A beat counts as triplets only if its notes start at two or more times, at
# least SAME_ONSET_BEATS apart: a lone note or chord heard late on the second
# 16th (0.3 of a beat) sits nearer the triplet line (0.33), but can't show a
# triplet feel. Measured 2026-11-30: Local Forecast's Electric Piano 47.7 to
# 49.7% rhythmic once its bars were lined up; challenge and Sneaky Snitch
# unchanged.
SAME_ONSET_BEATS = 1 / 8
# The tempo fit uses only notes within this fraction of a 16th of a grid line,
# so stray notes don't pull it. A few rounds let it settle: on a 3-minute song,
# 0.02 BPM off drifts the grid 40 ms by the end, which wrecked challenge's piano.
GRID_FIT_SLACK = 0.25
GRID_FIT_ROUNDS = 3
# The tempo starts from beat_this's beats (their median gap), then the grid
# is searched within TEMPO_SEARCH_SHARE of it, scored by how many points sit
# within GRID_FIT_TOLERANCE_SECONDS of their 16th lines beyond chance. The
# points are the note starts plus beat_this's beats, which steady the fit when
# a song has few notes outside the Other stem. Measured 2026-12-09 on the 10
# bench songs and the 3 test songs: within 1% of the right tempo on all 13.
# librosa's beat tracker, used before, plus a check of related tempos (double,
# half, 3/2...) had metal at half its 170, orchestral at double its 76, and
# swing at 99 for 132 (swing eighths at 132 sit where straight 16ths at 99
# do); no rule on note positions alone could fix those without moving Local
# Forecast or the waltz.
TEMPO_SEARCH_SHARE = 0.03
TEMPO_SEARCH_STEP_BPM = 0.05
GRID_FIT_TOLERANCE_SECONDS = 0.025
# Where bars start. The tempo fit doesn't know which 16th line a bar starts
# on, so Local Forecast's bars came out half an FL beat off
# the beat lines. beat_this, a model trained to find beats and bar starts,
# knows: measured 2026-11-30, its bar starts fall on a single 16th position of
# Liszten's grid in every bar of all three test songs (Local Forecast 87 of 87
# on position 2, challenge 62 and Sneaky Snitch 58 on position 0), and on
# the right one in every bar of the bench's pop and pluck songs. The grid
# moves so the position most of them fall on is on FL's bar lines, if it
# found at least MIN_BAR_STARTS. On the bench's duet (piano and violin, no
# drums) it hears a bar on nearly every beat, split across the beats, so
# there it only lines beats up. (Its tempo was first thought fooled by
# half-time feels, but those are the half tempos Liszten keeps on purpose,
# as with challenge's 90 for 180; since 2026-12-09 it gives the tempo too.)
BAR_START_MODEL = "final0"  # beat_this's checkpoint trained on all its data
MIN_BAR_STARTS = 4
FL_BEATS_PER_BAR = 4  # Liszten writes no time signature, so FL Studio shows 4/4
# Basic Pitch hears low bass notes late (Sneaky Snitch: a median 31 ms, a third
# over 60 ms), while drum hits are heard on time, so some bass notes snap a
# 16th after the drum hit they belong with. A bass note on a 16th with no drum
# hit moves back onto a drum hit one 16th earlier if it was heard within
# BASS_LOCK_SLOTS of a 16th after that hit. Measured 2026-11-30: Sneaky Snitch
# bass 71.1 to 75.9% rhythmic, challenge unchanged; 0.75 gave Sneaky Snitch
# 80.9% but cost challenge, whose bass is on time, 2 points.
BASS_LOCK_SLOTS = 0.6
TICKS_PER_BEAT = 960  # divisible by 3 and 4, so triplets and 16ths land on whole ticks
# Everything Demucs doesn't put on the bass, piano, or drum stems. YourMT3+
# splits it by instrument.
OTHER_STEMS = ["other", "guitar", "vocals"]
BASS_PROGRAMS = range(32, 40)  # General MIDI's basses
# YourMT3+ hears bowed and plucked (pizzicato) strings both as String Ensemble.
# A plucked note fades fast, while a bowed one holds, so the track is played
# as Pizzicato Strings if its notes typically fade by PLUCKED_FADE_DB or more,
# at their own pitch, FADE_SECONDS after they start. Only two songs measured
# so far: Sneaky Snitch's pizzicato fades 11 dB, challenge's strings -1 dB.
STRING_ENSEMBLE, PIZZICATO_STRINGS = 48, 45
PLUCKED_FADE_DB = 5
FADE_SECONDS = 0.25
ATTACK_SECONDS = 0.08  # a note is at its loudest within this time of starting
FADE_SAMPLE_RATE = 22050
FADE_HOP = 256  # audio samples per spectrum frame (about 12 ms)
LOWEST_PITCH, PITCH_COUNT = 24, 84  # C1 up to B7, one spectrum row per semitone
# An instrument heard in the Other stem for fewer than this share of its notes
# is the model mixing up a few notes, not a part of its own. On Sneaky Snitch,
# 10 notes of the sax lead were heard as Trumpet and 5 notes as pianos (2% of
# 699), against String Ensemble's 563 and the sax's 86 (12%).
MIN_INSTRUMENT_SHARE = 0.05
# Notes below PIANO_LOWEST_PITCH on Demucs's piano stem become a bass track of
# their own when they play like a bass line: at least MIN_INSTRUMENT_SHARE of
# that stem's notes, typically no more than LOW_PIANO_MAX_GAP_BEATS apart.
# Demucs can hear a soft bass as piano; BS-RoFormer's cleaner piano stem,
# which the Piano track comes from, leaves it out. Measured 2026-12-05 on Local Forecast, whose Bass
# Guitar went mostly to the piano stem: of the Piano track's 135 notes below
# C3, 81 were the Bass Guitar's and none the Electric Piano's (which plays 1
# of its 805 notes there), and they came a median 0.5 beats apart. challenge's
# 27, its piano's left hand reaching down, came 1.4 beats apart; moving them
# cost its Piano 3 points. The limit sits between that and a walking bass,
# one note on every beat: at 1.0, the bench's swing bass (exactly a beat
# apart, but 1.0000000000000002 beats after rounding) was left out, and its
# Bass fell from 68.9 to 34.4 (2026-12-09).
PIANO_LOWEST_PITCH = 48  # C3
LOW_PIANO_MAX_GAP_BEATS = 1.2
# YourMT3+ sometimes splits one part across several instrument names, switching
# note by note. Two such tracks fit together like puzzle pieces: they play in
# the same stretches of the song but rarely start a note at the same moment.
# Their fit is the share of the smaller track's PLAYING_WINDOW_SECONDS
# stretches that the other also plays in, times the share of notes that do
# not start within SAME_START_SECONDS of the other's. Tracks fitting at
# MIN_PUZZLE_FIT or better are merged, best fit first.
PLAYING_WINDOW_SECONDS = 2.0
SAME_START_SECONDS = 0.03
MIN_PUZZLE_FIT = 0.6
# Demucs can split one piano between its piano and other stems, so YourMT3+
# hears piano in Other too. A piano track from Other is the same piano if at
# least MIN_SHARED_PIANO_NOTES of its notes are also on the Piano track (same
# pitch, starting within SAME_NOTE_SECONDS). Measured on 2026-11-21: 12-38% on
# the bench's real pianos, 0% on challenge's made-up one. Only four songs, so
# the line between them is a guess.
PIANO_PROGRAMS = range(8)  # General MIDI's pianos
MIN_SHARED_PIANO_NOTES = 0.05
SAME_NOTE_SECONDS = 0.05
# YourMT3+ often puts a melody and its accompaniment on one track. The melody
# is usually the top line, so the highest note of each group of the busiest
# Other track's notes starting within MELODY_GROUP_SECONDS of each other moves
# to a melody track of its own. Measured 2026-11-30: Sneaky Snitch's second
# melody part 53 to 84% rhythmic and its chords from no track to 67%; on
# challenge the Lead is long notes under busier Strings, so it isn't found.
MELODY_GROUP_SECONDS = 0.05
# A track is already one line, with no accompaniment to pull a melody off, when
# MAX_MELODY_ALONE or more of its top-line notes start with no other note.
# Measured 2026-11-30: 34-49% on tracks with chords (challenge, Sneaky
# Snitch, the bench's pop pad), 81-92% on near-single lines (the bench's
# pluck and duet), where pulling one out cost pluck's Pizzicato 4.7 points.
MAX_MELODY_ALONE = 0.65
# A top-line note more than MELODY_OUTLIER_SEMITONES from the median pitch of
# the melody notes within MELODY_CONTEXT_SECONDS of it isn't the melody. If
# it's above and moving it down by octaves brings it in line, it's the melody
# an octave off; otherwise it goes back to the accompaniment (mostly bass
# notes, a median 13 semitones below on Sneaky Snitch). Measured 2026-11-30:
# Sneaky Snitch's melody 83.8/73.8 to 86.3/78.9, Local Forecast's Brass
# 40.9/29.2 to 45.6/34.9; challenge's Chords 48.4 to 46.8% rhythmic. What's
# left on Sneaky Snitch is mostly the lead's repeated G4, a pitch the melody
# plays too.
MELODY_OUTLIER_SEMITONES = 7
MELODY_CONTEXT_SECONDS = 4.0
# Where a note sits left to right in the stereo Other stem, from -1 (left) to
# +1 (right): the balance of its first PAN_HARMONICS harmonics, each within
# PAN_BIN_SEMITONES of its pitch, over PAN_WINDOW seconds after it starts.
# A harmonic within PAN_CLASH_SEMITONES of one that a note on another track
# plays at the same time is left out, since it holds both notes' sound.
PAN_FFT = 8192  # about 5 Hz per frequency bin at 44.1 kHz
PAN_HOP = 512
PAN_HARMONICS = 6
PAN_BIN_SEMITONES = 0.4
PAN_CLASH_SEMITONES = 1.0
PAN_WINDOW = (0.03, 0.30)
PAN_MIN_SECONDS = 0.03  # a note with less than this inside PAN_WINDOW isn't measured
# A melody whose notes sit at least MELODY_SIDE_MIN off centre (their median)
# gives back notes sitting more than MELODY_SIDE_GAP toward or past centre
# from it: another part, picked up where the parts cross. Only toward centre,
# because the melody's own notes spread out further to its side. Measured
# 2026-12-04 on Sneaky Snitch's Pizzicato melody (median -0.24): gaps from
# 0.22 to 0.30 lift the melody from 78.9 to 80.5-81.0% melodic (best at 0.26,
# giving back 14 of the chords part's notes and 1 of its own) and the chords
# part from 54.7 to 56.6-56.8%; smaller gaps give back more of the melody's
# own notes. Half of the chords part's notes sit too close to the melody to
# tell apart this way. challenge's and Local Forecast's melodies are centred
# (+0.01 and +0.02), so they're left alone.
MELODY_SIDE_MIN = 0.15
MELODY_SIDE_GAP = 0.26
# A melody note with no other melody note starting within MELODY_LONELY_BEATS
# on either side goes back to the accompaniment: while the top line rests, the
# tops of the accompaniment's chords stand alone on the melody track, but a
# tune's notes come close together. It runs on the snapped notes. Measured
# 2026-12-05 on Sneaky Snitch's output: 2 beats moved 20 notes, the melody
# part 81.0 to 84.3% melodic and the chords part 56.8 to 57.3; 4 beats on one
# side gave 82.4, and moving only notes the accompaniment also plays gave 81.7.
# Before snapping it moved only 18 and gave 83.8.
MELODY_LONELY_BEATS = 1.9  # two beats, less a little so a gap of exactly two counts
MELODY_SUFFIX = " melody"  # a melody track's name: its source track's name and this


@dataclass
class TrackPlan:
    name: str
    program: int  # General MIDI instrument, numbered from 0
    stems: list[str]  # the Demucs stems mixed together for this track
    single_line: bool = False  # plays one note at a time, like a bass line


PITCHED_TRACKS = [
    TrackPlan("Bass", 33, ["bass"], single_line=True),  # Electric Bass (finger)
    TrackPlan("Piano", 0, ["piano"]),  # Acoustic Grand Piano
]
LOW_PIANO_PLAN = TrackPlan("Second Bass", 32, ["piano"])  # Acoustic Bass, from Demucs's piano


@contextlib.contextmanager
def quiet_decoders() -> Iterator[None]:
    """Keep audio decoders' complaints out of the terminal while a song is read.

    On a file that isn't audio, librosa warns as it falls back from one decoder
    to the next, and the MP3 decoder inside libsndfile prints its own notes
    ("Illegal Audio-MPEG-Header") straight to the process's error output, below
    Python, where redirecting sys.stderr can't reach. So the error output
    itself (file descriptor 2) points at /dev/null until the song is read. A
    file that can't be read still says so, through SongProblem.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="PySoundFile failed")
        warnings.filterwarnings("ignore", message="librosa.core.audio.__audioread_load")
        sys.stderr.flush()
        error_output = os.dup(2)
        with open(os.devnull, "w") as nowhere:
            os.dup2(nowhere.fileno(), 2)
        try:
            yield
        finally:
            os.dup2(error_output, 2)
            os.close(error_output)


def load_song(audio_path: Path, sample_rate: int) -> np.ndarray:
    """Read a song at sample_rate, refusing files that aren't audio or hold only silence."""
    try:
        with quiet_decoders():
            audio, _ = librosa.load(audio_path, sr=sample_rate, mono=False)
    # librosa tries several decoders, and each fails on a non-audio file with
    # its own kind of error (some with no message at all), so any of them
    # means the same thing here. The original error stays attached.
    except Exception as error:
        raise SongProblem(
            f"{audio_path.name} isn't audio Liszten can read. Drop a valid WAV, MP3, or MP4."
        ) from error
    if audio.size == 0 or librosa.amplitude_to_db(np.abs(audio).max()) < SILENT_PEAK_DB:
        raise SongProblem(f"No music heard in {audio_path.name}.")
    return audio


def separate(audio_path: Path) -> tuple[dict[str, np.ndarray], int]:
    """Split a song into Demucs stems, each a (channels, samples) array."""
    model = get_model(SEPARATION_MODEL)
    audio = load_song(audio_path, model.samplerate)
    if audio.ndim == 1:  # a mono file: Demucs expects two channels
        audio = np.stack([audio, audio])
    song = torch.tensor(audio, dtype=torch.float32)

    # Scale the song the way Demucs's own command does before separating,
    # then undo it on the stems.
    mono = song.mean(0)
    mean, std = mono.mean(), max(mono.std(), 1e-8)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    # shifts=0 turns off Demucs's random time shift, so the same song always
    # gives the same stems. One shift only adds randomness; the shift helps
    # only when several shifted runs are averaged.
    stems = apply_model(model, ((song - mean) / std)[None], shifts=0, device=device)[0]
    stems = stems * std + mean
    return {name: stem.cpu().numpy() for name, stem in zip(model.sources, stems)}, model.samplerate


def separate_piano(audio_path: Path, sample_rate: int, length: int) -> np.ndarray:
    """The song's piano stem from BS-RoFormer SW, as a (channels, length) array."""
    if shutil.which("uvx") is None:
        raise RuntimeError("Separating the piano needs uvx, which comes with uv.")
    with tempfile.TemporaryDirectory() as folder:
        command = [
            "uvx", "--from", PIANO_SEPARATOR, "audio-separator", str(audio_path),
            "--model_filename", PIANO_SEPARATION_MODEL,
            "--model_file_dir", str(PIANO_MODEL_DIR),
            "--output_dir", folder,
            "--output_format", "WAV",
        ]  # fmt: skip
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError("Piano separation failed:\n" + result.stderr[-2000:])
        # It writes all six stems, each named like "song_(piano)_BS-Roformer-SW.wav";
        # its --single_stem option doesn't apply to this model.
        piano_path = next(Path(folder).glob("*_(piano)_*.wav"))
        stem, _ = librosa.load(piano_path, sr=sample_rate, mono=False)
    if stem.ndim == 1:
        stem = np.stack([stem, stem])
    # Line it up sample for sample with the Demucs stems it's mixed and compared with.
    return np.pad(stem, ((0, 0), (0, max(0, length - stem.shape[1]))))[:, :length]


def transcribe_stem(path: Path, plan: TrackPlan) -> pretty_midi.Instrument:
    # Basic Pitch prints a line per stem and, on a Mac, three debug lines for
    # every chunk of audio it reads, which buried Liszten's own output.
    with contextlib.redirect_stdout(io.StringIO()):
        _, basic_pitch_midi, _ = predict(str(path), ICASSP_2022_MODEL_PATH)

    # Copy only the notes into a fresh track: Basic Pitch also writes pitch
    # bends, which a generic MIDI instrument should not play.
    track = pretty_midi.Instrument(program=plan.program, name=plan.name)
    for instrument in basic_pitch_midi.instruments:
        track.notes.extend(instrument.notes)
    track.notes.sort(key=lambda note: (note.start, note.pitch))
    return track


def band_loudness(
    audio: np.ndarray, sample_rate: int, band: tuple[int, int], hop: int
) -> np.ndarray:
    """The loudness of one frequency band in decibels, every hop samples."""
    filter_sections = scipy.signal.butter(4, band, btype="bandpass", fs=sample_rate, output="sos")
    filtered = scipy.signal.sosfiltfilt(filter_sections, audio)
    rms = librosa.feature.rms(y=filtered, frame_length=2 * hop, hop_length=hop)[0]
    return librosa.amplitude_to_db(rms)


def find_rolls(audio: np.ndarray, sample_rate: int) -> list[tuple[float, float]]:
    """The start and last stroke, in seconds, of each drum roll."""
    hop = int(0.01 * sample_rate)
    rattle = band_loudness(audio, sample_rate, ROLL_BAND, hop)
    sustained = rattle >= np.percentile(rattle, 95) - ROLL_SUSTAIN_DB

    rolls = []
    start = None
    for frame, loud in enumerate(np.append(sustained, False)):
        if loud and start is None:
            start = frame
        elif not loud and start is not None:
            if (frame - start) * hop / sample_rate >= ROLL_MIN_SECONDS:
                rolls.append(
                    (start * hop / sample_rate, frame * hop / sample_rate - ROLL_TAIL_SECONDS)
                )
            start = None
    return rolls


def roll_spacing(snare_body: np.ndarray, roll: tuple[float, float], beat_seconds: float) -> float:
    """The time between a roll's strokes.

    The snare body's peaks are too uneven to place strokes on directly, but
    their typical spacing picks out which subdivision of the beat the roll is.
    """
    first, last = (int(seconds / FINE_HOP_SECONDS) for seconds in roll)
    window = snare_body[first : last + int(ROLL_TAIL_SECONDS / FINE_HOP_SECONDS)]
    peaks, _ = scipy.signal.find_peaks(
        window, prominence=1.5, distance=int(0.02 / FINE_HOP_SECONDS)
    )
    subdivisions = beat_seconds / ROLL_SUBDIVISIONS
    if len(peaks) < 3:
        return subdivisions[-1]
    peak_gap = np.median(np.diff(peaks)) * FINE_HOP_SECONDS
    return subdivisions[np.argmin(np.abs(np.log(subdivisions / peak_gap)))]


def fill_rolls(
    hits: np.ndarray, rolls: list[tuple[float, float]], audio: np.ndarray, sample_rate: int
) -> np.ndarray:
    """Replace the few hits found inside each drum roll with even strokes."""
    if not rolls:
        return hits
    tempo, _ = librosa.beat.beat_track(y=audio, sr=sample_rate)
    beat_seconds = 60 / float(np.atleast_1d(tempo)[0])
    snare_body = band_loudness(
        audio, sample_rate, SNARE_BODY_BAND, int(FINE_HOP_SECONDS * sample_rate)
    )

    for start, last in rolls:
        # A hit just before the roll's start is its first stroke, found a
        # little early by backtracking.
        hits = hits[(hits < start - DRUM_HIT_WINDOW) | (hits > last + ROLL_TAIL_SECONDS)]
        spacing = roll_spacing(snare_body, (start, last), beat_seconds)
        hits = np.concatenate([hits, np.arange(start, last, spacing)])
    return np.sort(hits)


@dataclass
class DrumHits:
    track: pretty_midi.Instrument  # a note for each drum heard at every hit
    rolls: list[tuple[float, float]]
    middle_jumps: dict[float, float]  # each hit's time -> how much its middle range jumps
    middle_note: int  # the song's snare or rim click


def detect_drum_hits(path: Path) -> DrumHits:
    """The drums heard at every hit on the drum stem, and its rolls."""
    audio, sample_rate = librosa.load(path, sr=None, mono=True)
    onset_strength = librosa.onset.onset_strength(y=audio, sr=sample_rate)
    peaks = librosa.onset.onset_detect(onset_envelope=onset_strength, sr=sample_rate)
    backtracked = librosa.onset.onset_backtrack(peaks, onset_strength)
    hits = np.maximum(
        librosa.frames_to_time(backtracked, sr=sample_rate),
        librosa.frames_to_time(peaks, sr=sample_rate) - MAX_DRUM_BACKTRACK_SECONDS,
    )
    rolls = find_rolls(audio, sample_rate)
    hits = fill_rolls(hits, rolls, audio, sample_rate)
    named = name_drum_hits(audio, sample_rate, hits)
    drums = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
    drums.notes = [
        drum_note(pitch, hit) for hit, pitches in zip(hits, named.notes) for pitch in pitches
    ]
    return DrumHits(drums, rolls, dict(zip(hits, named.middle_jumps)), named.middle_note)


def drum_note(pitch: int, start: float) -> pretty_midi.Note:
    return pretty_midi.Note(velocity=100, pitch=pitch, start=start, end=start + 0.1)


def in_roll(note: pretty_midi.Note, rolls: list[tuple[float, float]]) -> bool:
    return seconds_in_roll(note.start, rolls)


def seconds_in_roll(seconds: float, rolls: list[tuple[float, float]]) -> bool:
    return any(
        start - DRUM_HIT_WINDOW <= seconds <= last + ROLL_TAIL_SECONDS for start, last in rolls
    )


@dataclass
class BeatGrid:
    beat_seconds: float
    offset: float  # seconds from the start of the file to the first beat line

    @property
    def bpm(self) -> float:
        return 60 / self.beat_seconds


def grid_fit(onsets: np.ndarray, slot: float) -> tuple[float, float]:
    """How well note starts sit on 16th lines slot seconds apart, and where the lines fall.

    The fit is the share of starts within GRID_FIT_TOLERANCE_SECONDS of a
    line, minus the share chance would put there, so finer grids don't win
    just by having more lines. The lines are placed where the starts cluster.
    """
    angles = 2 * np.pi * onsets / slot
    phase = float(np.angle(np.mean(np.exp(1j * angles)))) / (2 * np.pi) * slot
    distance = (onsets - phase + slot / 2) % slot - slot / 2
    near = float(np.mean(np.abs(distance) < GRID_FIT_TOLERANCE_SECONDS))
    return near - 2 * GRID_FIT_TOLERANCE_SECONDS / slot, phase


def best_slot_near(onsets: np.ndarray, bpm: float) -> tuple[float, float, float]:
    """The best grid_fit within TEMPO_SEARCH_SHARE of bpm: its fit, slot, and phase."""
    tempos = np.arange(
        bpm * (1 - TEMPO_SEARCH_SHARE), bpm * (1 + TEMPO_SEARCH_SHARE), TEMPO_SEARCH_STEP_BPM
    )
    candidates = []
    for slot in 60 / tempos / STRAIGHT_SLOTS:
        fit, phase = grid_fit(onsets, slot)
        candidates.append((fit, float(slot), phase))
    return max(candidates)


def find_grid(onsets: np.ndarray, beats: np.ndarray) -> BeatGrid | None:
    """The song's tempo and where its beats fall, or None if it has no beat.

    beat_this's beats give the tempo; a search near it, then a straight-line
    fit through the points nearest each 16th-note line, pin it down. The
    points are the note starts and the beats together.
    """
    if len(beats) < 2:
        return None
    points = np.concatenate([onsets, beats])
    _, slot, start = best_slot_near(points, 60 / float(np.median(np.diff(beats))))
    for _ in range(GRID_FIT_ROUNDS):
        index = np.round((points - start) / slot)
        near = np.abs(points - (start + index * slot)) < GRID_FIT_SLACK * slot
        if len(np.unique(index[near])) < 2:
            break
        slot, start = np.polyfit(index[near], points[near], 1)
    # The fit finds 16th lines; the beat lines are the 16ths most beats fall on.
    positions = np.round((beats - start) / slot).astype(int) % STRAIGHT_SLOTS
    start += int(np.bincount(positions, minlength=STRAIGHT_SLOTS).argmax()) * slot
    beat_seconds = slot * STRAIGHT_SLOTS
    return BeatGrid(beat_seconds, nearest_beat_line(start, beat_seconds))


def nearest_beat_line(line: float, beat_seconds: float) -> float:
    """The beat line nearest the file start, given any one beat line.

    Lining it up with the start of the file puts the notes on FL Studio's
    beat lines, moving them by at most half a beat.
    """
    return (line + beat_seconds / 2) % beat_seconds - beat_seconds / 2


def hear_beats(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Where the song's beats and bars start, in seconds, as the beat_this model hears them."""
    tracker = Audio2Beats(checkpoint_path=BAR_START_MODEL, device="cpu")
    beats, bar_starts = tracker(audio, sample_rate)
    return np.asarray(beats), np.asarray(bar_starts)


def first_bar_line(line: float, beat_seconds: float) -> float:
    """Where FL Studio's first bar line should fall, given any one bar line.

    Notes move at most half a beat earlier, as with beat lines, so none are
    pushed before the start of the file; otherwise they move later, by less
    than a bar.
    """
    bar_seconds = FL_BEATS_PER_BAR * beat_seconds
    return (line - beat_seconds / 2) % bar_seconds - bar_seconds + beat_seconds / 2


def line_up_bars(grid: BeatGrid, bar_starts: np.ndarray) -> BeatGrid:
    """The grid moved by whole 16ths so that the song's bars start on FL Studio's bar lines.

    The bar starts vote, over the length of a bar as beat_this hears it, on
    which 16th of the bar they fall. If it hears a bar on every beat, it
    can't tell which beat starts one, so the vote only puts beats on FL's
    beat lines.
    """
    if len(bar_starts) < MIN_BAR_STARTS:
        return grid
    heard_bar_beats = np.median(np.diff(bar_starts)) / grid.beat_seconds
    bar_beats = int(np.clip(2 ** round(np.log2(heard_bar_beats)), 1, FL_BEATS_PER_BAR))
    slot = grid.beat_seconds / STRAIGHT_SLOTS
    slots_per_bar = bar_beats * STRAIGHT_SLOTS
    positions = np.round((bar_starts - grid.offset) / slot).astype(int) % slots_per_bar
    shift = int(np.bincount(positions, minlength=slots_per_bar).argmax())
    line = grid.offset + shift * slot
    if bar_beats == 1:
        return BeatGrid(grid.beat_seconds, nearest_beat_line(line, grid.beat_seconds))
    return BeatGrid(grid.beat_seconds, first_bar_line(line, grid.beat_seconds))


def beat_slots(positions: np.ndarray) -> int:
    """How many grid slots one beat splits into, from its notes' positions in it."""

    def misfit(slots: int) -> float:
        return float(np.sum((positions - np.round(positions * slots) / slots) ** 2))

    onset_times = 1 + np.count_nonzero(np.diff(np.sort(positions)) > SAME_ONSET_BEATS)
    if onset_times < 2:
        return STRAIGHT_SLOTS
    if misfit(TRIPLET_SLOTS) < TRIPLET_PREFERENCE * misfit(STRAIGHT_SLOTS):
        return TRIPLET_SLOTS
    return STRAIGHT_SLOTS


def snap_to_grid(
    track: pretty_midi.Instrument, grid: BeatGrid, rolls: list[tuple[float, float]] = ()
) -> None:
    """Move each note's start onto the grid and its length to whole grid slots.

    Each beat is snapped as 16th notes or as triplets, whichever its notes
    fit. Drum roll strokes keep their spacing (they are 64th notes) and only
    move with the rest of the song onto FL Studio's beat lines.
    """
    notes = []
    for note in track.notes:
        if in_roll(note, rolls):
            note.start -= grid.offset
            note.end -= grid.offset
        else:
            notes.append(note)
    # In beats from the first beat line. A note up to half a 16th early
    # belongs to the next beat.
    positions = np.array([(note.start - grid.offset) / grid.beat_seconds for note in notes])
    beat_numbers = np.floor(positions + 0.5 / STRAIGHT_SLOTS)
    for beat in np.unique(beat_numbers):
        in_beat = beat_numbers == beat
        slots = beat_slots(positions[in_beat] - beat)
        slot_seconds = grid.beat_seconds / slots
        for note, position in zip(np.array(notes, dtype=object)[in_beat], positions[in_beat]):
            length = note.end - note.start
            note.start = max(0.0, np.round(position * slots) / slots * grid.beat_seconds)
            note.end = note.start + max(1, round(length / slot_seconds)) * slot_seconds
    track.notes.sort(key=lambda note: (note.start, note.pitch))


def follow_middle_pattern(drums: DrumHits, grid: BeatGrid) -> bool:
    """Keep the snare or rim click only on the 16ths of the bar where the pattern has it.

    Run before snapping, on the times the hits were heard, and only if the middle
    drum mostly repeats a pattern; says whether it did. Roll strokes are left as
    they are. A hit left with no drum keeps a hi-hat, so no hit is lost.
    """
    times = np.unique([note.start for note in drums.track.notes if not in_roll(note, drums.rolls)])
    if len(times) == 0:
        return False
    slots = np.round((times - grid.offset) / (grid.beat_seconds / STRAIGHT_SLOTS)).astype(int)
    jumps = np.array([drums.middle_jumps[time] for time in times])
    plays = middle_on_pattern(slots, jumps)
    if not middle_repeats(jumps, plays):
        return False
    plays_at = dict(zip(times, plays))
    notes = [
        note
        for note in drums.track.notes
        if note.pitch != drums.middle_note or plays_at.get(note.start, True)
    ]
    sounding = {note.start for note in notes}
    has_middle = {note.start for note in notes if note.pitch == drums.middle_note}
    for time, middle_plays in plays_at.items():
        if middle_plays and time not in has_middle:
            notes.append(drum_note(drums.middle_note, time))
        elif time not in sounding:
            notes.append(drum_note(CLOSED_HI_HAT, time))
    drums.track.notes = sorted(notes, key=lambda note: (note.start, note.pitch))
    return True


def lock_bass_to_drums(
    bass: pretty_midi.Instrument,
    drums: pretty_midi.Instrument,
    grid: BeatGrid,
    heard_starts: dict[int, float],
) -> int:
    """Move snapped bass notes that landed a 16th after a drum hit back onto it.

    heard_starts holds each bass note's start before snapping, by id(note).
    Returns how many notes moved.
    """
    slot = grid.beat_seconds / STRAIGHT_SLOTS
    # Each note counts on its nearest 16th. A roll plays through every 16th it
    # covers, and a late bass note can make its beat look like triplets; a
    # real triplet heard on time is 2/3 of a 16th past the line before it, too
    # far to move.
    drum_slots = {round(note.start / slot) for note in drums.notes}
    moved = 0
    for note in bass.notes:
        index = round(note.start / slot)
        if index in drum_slots or index - 1 not in drum_slots:
            continue
        heard = heard_starts[id(note)] - grid.offset
        if heard - (index - 1) * slot < BASS_LOCK_SLOTS * slot:
            length = note.end - note.start
            note.start = (index - 1) * slot
            note.end = note.start + length
            moved += 1
    bass.notes.sort(key=lambda note: (note.start, note.pitch))
    return moved


@dataclass
class StemLoudness:
    curve: np.ndarray  # decibels, one value per LOUDNESS_HOP audio samples
    sample_rate: int

    @property
    def playing_level(self) -> float:
        """The loudness the stem reaches 5% of the time.

        If an instrument plays only briefly, this sits lower, so the bleed
        gate lets more through rather than cutting real notes.
        """
        return float(np.percentile(self.curve, 95))


def measure_loudness(stem_path: Path) -> StemLoudness:
    audio, sample_rate = librosa.load(stem_path, sr=None, mono=True)
    curve = librosa.amplitude_to_db(librosa.feature.rms(y=audio, hop_length=LOUDNESS_HOP)[0])
    return StemLoudness(curve, sample_rate)


def start_loudness(note: pretty_midi.Note, loudness: StemLoudness) -> float:
    """The stem's loudest moment in the note's first tenth of a second."""
    curve, hop_seconds = loudness.curve, LOUDNESS_HOP / loudness.sample_rate
    first = min(int(note.start / hop_seconds), len(curve) - 1)
    last = int(min(note.end, note.start + 0.1) / hop_seconds)
    return curve[first : last + 1].max()


def remove_bleed(track: pretty_midi.Instrument, loudness: StemLoudness) -> None:
    """Drop notes that start where the stem is nearly silent.

    Demucs never leaves a stem completely empty: where its instrument is
    silent, faint traces of the other instruments remain, and Basic Pitch
    still hears notes in them.
    """
    threshold = loudness.playing_level - BLEED_GATE_DB
    track.notes = [note for note in track.notes if start_loudness(note, loudness) >= threshold]


def remove_drum_bleed(
    track: pretty_midi.Instrument, loudness: StemLoudness, drum_hits: np.ndarray
) -> None:
    """Drop quiet notes that start on a drum hit.

    Fast snare rolls leak into the bass stem more than Demucs's usual
    leftovers, so the bleed gate lets them through. A real note on a drum
    hit is played at full strength; a leaked hit is much quieter.
    """
    if len(drum_hits) == 0:
        return
    threshold = loudness.playing_level - DRUM_BLEED_DB

    def is_drum_bleed(note: pretty_midi.Note) -> bool:
        on_hit = np.min(np.abs(drum_hits - note.start)) <= DRUM_HIT_WINDOW
        return on_hit and start_loudness(note, loudness) < threshold

    track.notes = [note for note in track.notes if not is_drum_bleed(note)]


def remove_octave_ghosts(track: pretty_midi.Instrument) -> None:
    """Drop notes an octave above a louder note that starts at the same time.

    A low bass note is rich in its octave overtone, and Basic Pitch sometimes
    writes that overtone as a second, quieter note, so the bass seems to jump
    between octaves.
    """

    def is_ghost(note: pretty_midi.Note) -> bool:
        return any(
            other.pitch == note.pitch - 12
            and other.velocity > note.velocity
            and abs(other.start - note.start) < OCTAVE_GHOST_WINDOW
            for other in track.notes
        )

    track.notes = [note for note in track.notes if not is_ghost(note)]


def merge_ghost_notes(track: pretty_midi.Instrument, sixteenth: float) -> None:
    """Join each ghost note onto the note it repeats, so a chopped held note is one note again."""
    ghosts = {id(note) for note in find_ghost_notes(track, sixteenth)}
    kept, held = [], {}
    for note in track.notes:
        if id(note) in ghosts:
            held[note.pitch].end = max(held[note.pitch].end, note.end)
        else:
            kept.append(note)
            held[note.pitch] = note
    track.notes = kept


def add_low_piano_bass(
    tracks: list[pretty_midi.Instrument],
    demucs_piano: pretty_midi.Instrument,
    beat_seconds: float,
    progress: Callable[[str], None],
) -> list[pretty_midi.Instrument]:
    """Add a bass track of demucs_piano's notes below PIANO_LOWEST_PITCH, after Piano.

    Only when they play like a bass line of their own; a piano's left hand
    reaching down now and then is already on the Piano track.
    """
    low = [note for note in demucs_piano.notes if note.pitch < PIANO_LOWEST_PITCH]
    if len(low) < max(2, MIN_INSTRUMENT_SHARE * len(demucs_piano.notes)):
        return tracks
    typical_gap = np.median(np.diff(np.unique([note.start for note in low])))
    if typical_gap > LOW_PIANO_MAX_GAP_BEATS * beat_seconds:
        return tracks
    bass = pretty_midi.Instrument(program=LOW_PIANO_PLAN.program, name=LOW_PIANO_PLAN.name)
    bass.notes = low
    lowest = pretty_midi.note_number_to_name(PIANO_LOWEST_PITCH)
    progress(f"{bass.name}: {len(low)} notes below {lowest} that Demucs heard as piano")
    names = [track.name for track in tracks]
    after = next((name for name in ("Piano", "Bass") if name in names), None)
    position = names.index(after) + 1 if after else 0
    return [*tracks[:position], bass, *tracks[position:]]


def keep_main_instruments(tracks: list[pretty_midi.Instrument]) -> list[pretty_midi.Instrument]:
    """The Other stem's instruments that are parts of their own, most notes first.

    Bass is left out, since the bass stem has its own track, and so is any
    instrument heard for only a few notes.
    """
    total = sum(len(track.notes) for track in tracks)
    kept = [
        track
        for track in tracks
        if track.program not in BASS_PROGRAMS and len(track.notes) >= MIN_INSTRUMENT_SHARE * total
    ]
    return sorted(kept, key=lambda track: len(track.notes), reverse=True)


def playing_windows(track: pretty_midi.Instrument) -> set[int]:
    """The PLAYING_WINDOW_SECONDS stretches of the song in which the track starts a note."""
    return {int(note.start // PLAYING_WINDOW_SECONDS) for note in track.notes}


def share_started_together(track: pretty_midi.Instrument, other: pretty_midi.Instrument) -> float:
    """The share of track's notes that start within SAME_START_SECONDS of one of other's."""
    other_starts = np.sort([note.start for note in other.notes])
    together = sum(
        starts_near(other_starts, note.start, SAME_START_SECONDS) for note in track.notes
    )
    return together / len(track.notes)


def starts_near(sorted_starts: np.ndarray, time: float, tolerance: float) -> bool:
    """Whether any of sorted_starts is within tolerance seconds of time."""
    index = np.searchsorted(sorted_starts, time)
    nearby = sorted_starts[max(index - 1, 0) : index + 1]
    return bool(np.any(np.abs(nearby - time) <= tolerance))


def puzzle_fit(first: pretty_midi.Instrument, second: pretty_midi.Instrument) -> float:
    """How well two tracks fit together as one part, from 0 to 1.

    High when they play in the same stretches but take turns note by note.
    """
    first_windows, second_windows = playing_windows(first), playing_windows(second)
    shared = len(first_windows & second_windows) / min(len(first_windows), len(second_windows))
    together = max(share_started_together(first, second), share_started_together(second, first))
    return shared * (1 - together)


def merge_puzzle_pieces(
    tracks: list[pretty_midi.Instrument], progress: Callable[[str], None]
) -> list[pretty_midi.Instrument]:
    """Merge tracks that fit together as one part, keeping the larger track's name and sound."""
    tracks = list(tracks)
    while len(tracks) > 1:
        fit, larger, smaller = max(
            (
                (puzzle_fit(first, second), first, second)
                for first, second in itertools.combinations(tracks, 2)
            ),
            key=lambda candidate: candidate[0],
        )
        if fit < MIN_PUZZLE_FIT:
            break
        if len(smaller.notes) > len(larger.notes):
            larger, smaller = smaller, larger
        progress(f"Other: merged {smaller.name} into {larger.name} (fit {fit:.2f})")
        larger.notes = sorted(larger.notes + smaller.notes, key=lambda note: note.start)
        tracks.remove(smaller)
    return sorted(tracks, key=lambda track: len(track.notes), reverse=True)


def share_on_piano(track: pretty_midi.Instrument, piano: pretty_midi.Instrument) -> float:
    """The share of track's notes that the Piano track also has: same pitch, about the same start."""
    if not track.notes:
        return 0.0
    starts_by_pitch: dict[int, list[float]] = {}
    for note in piano.notes:
        starts_by_pitch.setdefault(note.pitch, []).append(note.start)
    sorted_starts = {pitch: np.sort(starts) for pitch, starts in starts_by_pitch.items()}
    shared = sum(
        note.pitch in sorted_starts
        and starts_near(sorted_starts[note.pitch], note.start, SAME_NOTE_SECONDS)
        for note in track.notes
    )
    return shared / len(track.notes)


def fill_gaps(
    notes: list[pretty_midi.Note], extra: list[pretty_midi.Note]
) -> list[pretty_midi.Note]:
    """notes, plus each extra note that starts where none of notes starts, in time order.

    An extra note starting alongside one of notes is usually the same note
    heard an octave off, so it is left out.
    """
    starts = np.sort([note.start for note in notes])
    gaps = [note for note in extra if not starts_near(starts, note.start, SAME_NOTE_SECONDS)]
    return sorted(notes + gaps, key=lambda note: (note.start, note.pitch))


def fold_in_piano(
    piano: pretty_midi.Instrument | None,
    other_tracks: list[pretty_midi.Instrument],
    progress: Callable[[str], None],
) -> list[pretty_midi.Instrument]:
    """Fold the Other stem's piano into the Piano track, and leave out its other pianos.

    A piano track from Other that shares notes with the Piano track is the
    same piano, split between two stems by Demucs. The largest such track's
    notes come first, since YourMT3+ writes fewer stray notes than Basic Pitch,
    and the Piano track's notes fill its gaps. Every other piano track from
    Other is left out: one that shares no notes, or any when Demucs heard no
    piano, is made up, and a second piano name is mostly octave mistakes (on
    the bench's pop song, Electric Grand Piano: 11% right, and adding it lost
    the piano 1.5 points). Returns the Other stem's tracks that are left.
    """
    others = [track for track in other_tracks if track.program not in PIANO_PROGRAMS]
    pianos = [track for track in other_tracks if track.program in PIANO_PROGRAMS]
    same = sorted(
        (
            track
            for track in pianos
            if piano is not None and share_on_piano(track, piano) >= MIN_SHARED_PIANO_NOTES
        ),
        key=lambda track: len(track.notes),
        reverse=True,
    )
    if same:
        piano.notes = fill_gaps(same[0].notes, piano.notes)
        progress(f"Piano: folded in {same[0].name} from Other")
    for track in pianos:
        if track not in same[:1]:
            if piano is None:
                reason = "no piano heard"
            elif track in same:
                reason = f"a second piano name, after {same[0].name}"
            else:
                reason = "shares no notes with Piano"
            progress(f"Other: left out {track.name} ({len(track.notes)} notes, {reason})")
    return others


def top_line(notes: list[pretty_midi.Note]) -> list[pretty_midi.Note]:
    """The highest note of each group of notes starting within MELODY_GROUP_SECONDS."""
    ordered = sorted(notes, key=lambda note: note.start)
    melody = []
    first = 0
    while first < len(ordered):
        after = first
        while (
            after < len(ordered)
            and ordered[after].start - ordered[first].start <= MELODY_GROUP_SECONDS
        ):
            after += 1
        melody.append(max(ordered[first:after], key=lambda note: note.pitch))
        first = after
    return melody


def fix_melody_outliers(
    melody: list[pretty_midi.Note],
) -> tuple[list[pretty_midi.Note], list[pretty_midi.Note]]:
    """The melody with notes far from the line around them fixed, and the notes it gives back.

    A note too high by whole octaves moves down onto the line; any other note
    far from it isn't the melody. Notes are in time order.
    """
    starts = np.array([note.start for note in melody])
    pitches = np.array([note.pitch for note in melody])
    kept, given_back = [], []
    for index, note in enumerate(melody):
        around = np.abs(starts - note.start) <= MELODY_CONTEXT_SECONDS
        around[index] = False
        if not around.any():
            kept.append(note)
            continue
        off = note.pitch - float(np.median(pitches[around]))
        octaves = 12 * round(off / 12)
        if abs(off) <= MELODY_OUTLIER_SEMITONES:
            kept.append(note)
        elif octaves > 0 and abs(off - octaves) <= MELODY_OUTLIER_SEMITONES:
            note.pitch -= octaves
            kept.append(note)
        else:
            given_back.append(note)
    return kept, given_back


@dataclass
class StereoSpectrum:
    """How loud each frequency is in a stem's left and right channels, over time."""

    left: np.ndarray  # magnitudes: one row per frequency bin, one column per frame
    right: np.ndarray
    bin_pitches: np.ndarray  # each bin's frequency as a (fractional) MIDI pitch
    frames_per_second: float


def stereo_spectrum(stem_path: Path) -> StereoSpectrum | None:
    """The stem's left and right spectrums, or None if it has one channel."""
    audio, sample_rate = librosa.load(stem_path, sr=None, mono=False)
    if audio.ndim == 1:
        return None
    left, right = (
        np.abs(librosa.stft(channel, n_fft=PAN_FFT, hop_length=PAN_HOP)) for channel in audio[:2]
    )
    with np.errstate(divide="ignore"):  # bin 0 is 0 Hz, which has no pitch
        bin_pitches = librosa.hz_to_midi(librosa.fft_frequencies(sr=sample_rate, n_fft=PAN_FFT))
    return StereoSpectrum(left, right, bin_pitches, sample_rate / PAN_HOP)


def harmonic_pitches(pitch: int) -> np.ndarray:
    """The (fractional) MIDI pitches of a note's first PAN_HARMONICS harmonics."""
    return pitch + 12 * np.log2(np.arange(1, PAN_HARMONICS + 1))


def note_position(
    note: pretty_midi.Note, others: list[pretty_midi.Note], spectrum: StereoSpectrum
) -> float | None:
    """Where the note sits left to right, from -1 (left) to +1 (right).

    None if the note is too short to measure or every harmonic is shared with
    one of the other notes playing at the same time.
    """
    start = note.start + PAN_WINDOW[0]
    end = min(note.end, note.start + PAN_WINDOW[1])
    if end - start < PAN_MIN_SECONDS:
        return None
    clashing = [
        harmonic_pitches(other.pitch) for other in others if other.start < end and other.end > start
    ]
    taken = np.concatenate(clashing) if clashing else np.array([])
    free = [
        harmonic
        for harmonic in harmonic_pitches(note.pitch)
        if taken.size == 0 or np.min(np.abs(taken - harmonic)) >= PAN_CLASH_SEMITONES
    ]
    if not free:
        return None
    bins = np.any(
        [np.abs(spectrum.bin_pitches - harmonic) < PAN_BIN_SEMITONES for harmonic in free], axis=0
    )
    first = int(start * spectrum.frames_per_second)
    frames = slice(first, max(int(end * spectrum.frames_per_second), first + 1))
    left = spectrum.left[bins, frames].sum(axis=0)
    right = spectrum.right[bins, frames].sum(axis=0)
    if left.size == 0:  # past the end of the stem
        return None
    return float(np.median((right - left) / (right + left + 1e-9)))


def give_back_off_side(
    melody: list[pretty_midi.Note], others: list[pretty_midi.Note], spectrum: StereoSpectrum
) -> tuple[list[pretty_midi.Note], list[pretty_midi.Note]]:
    """The melody without notes sitting well toward centre from it, and those notes.

    Only a melody that sits to one side gives notes back; a centred one is
    returned whole. others are the notes on every other track.
    """
    positions = [note_position(note, others, spectrum) for note in melody]
    measured = [position for position in positions if position is not None]
    if not measured:
        return melody, []
    middle = float(np.median(measured))
    if abs(middle) < MELODY_SIDE_MIN:
        return melody, []
    toward_centre = -np.sign(middle)
    kept, given_back = [], []
    for note, position in zip(melody, positions):
        if position is not None and (position - middle) * toward_centre > MELODY_SIDE_GAP:
            given_back.append(note)
        else:
            kept.append(note)
    return kept, given_back


def give_back_lonely(
    melody: list[pretty_midi.Note], beat_seconds: float
) -> tuple[list[pretty_midi.Note], list[pretty_midi.Note]]:
    """The melody without notes far from every other melody note, and those notes.

    Notes starting within MELODY_GROUP_SECONDS of each other count as one
    moment, so a note isn't kept by its own chord.
    """
    starts = np.sort([note.start for note in melody])
    reach = MELODY_LONELY_BEATS * beat_seconds
    kept, lonely = [], []
    for note in melody:
        distances = np.abs(starts - note.start)
        neighbours = distances[distances > MELODY_GROUP_SECONDS]
        if neighbours.size and neighbours.min() < reach:
            kept.append(note)
        else:
            lonely.append(note)
    return kept, lonely


def give_back_lonely_melody_notes(
    tracks: list[pretty_midi.Instrument], beat_seconds: float, progress: Callable[[str], None]
) -> None:
    """Move each melody track's lonely notes back to the track it was pulled from.

    This runs on the snapped notes, so two beats is two beats on the grid.
    """
    by_name = {track.name: track for track in tracks}
    for melody in tracks:
        source = by_name.get(melody.name.removesuffix(MELODY_SUFFIX))
        if not melody.name.endswith(MELODY_SUFFIX) or source is None:
            continue
        kept, lonely = give_back_lonely(melody.notes, beat_seconds)
        if not kept or not lonely:
            continue
        melody.notes = kept
        source.notes = sorted(source.notes + lonely, key=lambda note: note.start)
        progress(
            f"Other: gave {len(lonely)} melody notes back to {source.name}"
            f" (no other melody note within {MELODY_LONELY_BEATS:g} beats)"
        )


def pull_out_melody(
    tracks: list[pretty_midi.Instrument],
    progress: Callable[[str], None],
    spectrum: StereoSpectrum | None = None,
) -> list[pretty_midi.Instrument]:
    """Move the top line of the busiest track onto a melody track with the same sound.

    A track that already plays nearly one note at a time is left as it is.
    With the stem's stereo spectrum, melody notes sitting apart from the
    melody left to right go back to the busiest track.
    """
    busiest = max(tracks, key=lambda track: len(track.notes), default=None)
    if busiest is None or not busiest.notes:
        return tracks
    melody = top_line(busiest.notes)
    in_melody = {id(note) for note in melody}
    rest = [note for note in busiest.notes if id(note) not in in_melody]
    rest_starts = np.sort([note.start for note in rest])
    alone = sum(
        not starts_near(rest_starts, note.start, MELODY_GROUP_SECONDS) for note in melody
    ) / len(melody)
    if alone >= MAX_MELODY_ALONE:
        progress(f"Other: {busiest.name} is already one line ({alone:.0%} of its notes alone)")
        return tracks
    melody, given_back = fix_melody_outliers(melody)
    if spectrum is not None:
        others = rest + given_back
        others += [note for track in tracks if track is not busiest for note in track.notes]
        melody, off_side = give_back_off_side(melody, others, spectrum)
        given_back += off_side
        if off_side:
            progress(
                f"Other: gave {len(off_side)} melody notes back to {busiest.name}"
                " (they sit apart from the melody left to right)"
            )
    rest = sorted(rest + given_back, key=lambda note: note.start)
    # One note at a time: each melody note stops where the next one starts.
    for note, following in itertools.pairwise(melody):
        note.end = min(note.end, following.start)
    busiest.notes = rest
    track = pretty_midi.Instrument(program=busiest.program, name=busiest.name + MELODY_SUFFIX)
    track.notes = melody
    progress(
        f"Other: moved {len(melody)} top-line notes of {busiest.name} to {track.name}"
        f" ({alone:.0%} start on their own)"
    )
    position = tracks.index(busiest)
    return [*tracks[:position], track, *tracks[position:]]


def median_fade(stem_path: Path, notes: list[pretty_midi.Note]) -> float:
    """How much quieter a typical note is, at its own pitch, FADE_SECONDS after it starts.

    In decibels: 0 if the notes hold, more the faster they fade.
    """
    audio, sample_rate = librosa.load(stem_path, sr=FADE_SAMPLE_RATE, mono=True)
    lowest = librosa.midi_to_hz(LOWEST_PITCH)
    spectrum = np.abs(
        librosa.cqt(audio, sr=sample_rate, hop_length=FADE_HOP, fmin=lowest, n_bins=PITCH_COUNT)
    )
    spectrum = librosa.amplitude_to_db(spectrum)

    def frame(seconds: float) -> int:
        return int(seconds * sample_rate / FADE_HOP)

    fades = []
    for note in notes:
        row, later = note.pitch - LOWEST_PITCH, frame(note.start + FADE_SECONDS)
        if 0 <= row < PITCH_COUNT and later + 3 <= spectrum.shape[1]:
            attack = spectrum[row, frame(note.start) : frame(note.start + ATTACK_SECONDS) + 1]
            fades.append(attack.max() - spectrum[row, later : later + 3].mean())
    return float(np.median(fades)) if fades else 0.0


def split_by_instrument(
    path: Path,
    loudness: StemLoudness,
    piano: pretty_midi.Instrument | None,
    progress: Callable[[str], None],
) -> list[pretty_midi.Instrument]:
    """One track per instrument YourMT3+ hears in the Other stem.

    Its piano tracks are folded into piano (the Piano track) or left out
    first, so the puzzle-piece merge can't join other parts into the piano.
    """
    tracks = []
    for program, notes in transcribe_instruments(path, progress).items():
        if program == STRING_ENSEMBLE and median_fade(path, notes) >= PLUCKED_FADE_DB:
            program = PIZZICATO_STRINGS
        name = pretty_midi.program_to_instrument_name(program)
        track = pretty_midi.Instrument(program=program, name=name)
        track.notes = notes
        remove_bleed(track, loudness)
        tracks.append(track)

    kept = keep_main_instruments(tracks)
    progress("Other: heard " + ", ".join(f"{t.name} ({len(t.notes)} notes)" for t in kept))
    left_out = [
        f"{t.name} ({len(t.notes)} notes, "
        + ("on the Bass track" if t.program in BASS_PROGRAMS else "too few")
        + ")"
        for t in tracks
        if t not in kept and t.notes
    ]
    if left_out:
        progress("Other: left out " + ", ".join(left_out))
    merged = merge_puzzle_pieces(fold_in_piano(piano, kept, progress), progress)
    return pull_out_melody(merged, progress, stereo_spectrum(path))


def heard_tracks(loudness: dict[str, StemLoudness]) -> set[str]:
    """The tracks whose stems are loud enough to hold a real instrument.

    The bleed gate compares notes only with their own stem, so a stem that
    is nothing but leftovers (no piano in the song at all) passes it. Such a
    stem is far quieter than the song's loudest stem.
    """
    loudest = max(stem.playing_level for stem in loudness.values())
    return {
        name for name, stem in loudness.items() if stem.playing_level >= loudest - EMPTY_STEM_DB
    }


def vote_on_repeated_phrases(
    tracks: list[pretty_midi.Instrument], beat_seconds: float, progress: Callable[[str], None]
) -> None:
    """Let each track's repeated phrases vote on their notes, except where variation is the point.

    A melody's repeats differ on purpose, and Second Bass is pieced together
    from scattered notes, so its phrases are incomplete copies of each other.
    """
    for track in tracks:
        if track.name.endswith(MELODY_SUFFIX) or track.name == LOW_PIANO_PLAN.name:
            continue
        if track.is_drum:
            changed, what = vote_on_drum_hits(track, beat_seconds), "hits"
        else:
            changed, what = vote_on_notes(track, beat_seconds), "notes"
        if changed:
            progress(f"{track.name}: {changed} {what} added or removed where repeats disagreed")


def transcribe(
    audio_path: Path, stems_dir: Path, progress: Callable[[str], None] = print
) -> pretty_midi.PrettyMIDI:
    """Separate and transcribe a song, saving each track's audio in stems_dir.

    progress receives a line for each step, such as "Separating instruments...".
    """
    progress("Separating instruments...")
    stems, sample_rate = separate(audio_path)
    progress("Separating the piano (the first run downloads a 672 MB model)...")
    demucs_piano = stems["piano"]
    stems["piano"] = separate_piano(audio_path, sample_rate, demucs_piano.shape[1])
    stems_dir.mkdir(parents=True, exist_ok=True)
    demucs_piano_path = stems_dir / "piano-demucs.wav"
    sf.write(demucs_piano_path, demucs_piano.T, sample_rate)

    # Each stem's name, and the Demucs stems mixed into its audio.
    track_stems = {plan.name: plan.stems for plan in PITCHED_TRACKS} | {
        "Other": OTHER_STEMS,
        "Drums": ["drums"],
    }
    stem_paths = {}
    for name, stem_names in track_stems.items():
        stem_paths[name] = stems_dir / f"{name.lower()}.wav"
        sf.write(stem_paths[name], sum(stems[stem] for stem in stem_names).T, sample_rate)
    loudness = {name: measure_loudness(path) for name, path in stem_paths.items()}
    heard = heard_tracks(loudness)
    for name in stem_paths:
        if name not in heard:
            progress(f"{name}: not heard in this song, so its track is left out")

    drums, rolls, drum_hits_found = None, [], None
    if "Drums" in heard:
        progress("Finding drum hits...")
        drum_hits_found = detect_drum_hits(stem_paths["Drums"])
        drums, rolls = drum_hits_found.track, drum_hits_found.rolls
        remove_bleed(drums, loudness["Drums"])
    # One time per hit, however many drums play there.
    drum_hits = (
        np.unique([note.start for note in drums.notes]) if drums is not None else np.array([])
    )

    tracks = []
    for plan in PITCHED_TRACKS:
        if plan.name in heard:
            progress(f"Writing notes for {plan.name}...")
            track = transcribe_stem(stem_paths[plan.name], plan)
            remove_bleed(track, loudness[plan.name])
            if plan.single_line:
                remove_drum_bleed(track, loudness[plan.name], drum_hits)
                remove_octave_ghosts(track)
            tracks.append(track)
    if drums is not None:
        tracks.append(drums)
    low_piano = transcribe_stem(demucs_piano_path, LOW_PIANO_PLAN)
    remove_bleed(low_piano, measure_loudness(demucs_piano_path))

    # The tempo fit leaves out the Other stem's instruments: slow-attack
    # sounds such as strings are heard late.
    timing_notes = [
        note.start
        for track in tracks
        if track is not drums
        for note in track.notes
        if not in_roll(note, rolls)
    ] + [hit for hit in drum_hits if not seconds_in_roll(hit, rolls)]
    if "Other" in heard:
        progress("Telling the instruments in Other apart...")
        # Before the drums (if any), so the tracks read Bass, Piano, the rest, Drums.
        piano = next((track for track in tracks if track.name == "Piano"), None)
        before_drums = len(tracks) - (drums is not None)
        tracks[before_drums:before_drums] = split_by_instrument(
            stem_paths["Other"], loudness["Other"], piano, progress
        )
    grid = None
    if timing_notes:
        progress("Finding the beat and where bars start...")
        beats, bar_starts = hear_beats(librosa.to_mono(sum(stems.values())), sample_rate)
        grid = find_grid(np.array(timing_notes), beats)
        if grid is not None:
            grid = line_up_bars(grid, bar_starts)
    if grid is None:
        progress("No steady beat found, so notes are left where they were heard")
        midi = pretty_midi.PrettyMIDI(resolution=TICKS_PER_BEAT)
    else:
        progress(f"Tempo: {grid.bpm:.2f} BPM; notes snapped to 16th notes and triplets")
        if drum_hits_found is not None and follow_middle_pattern(drum_hits_found, grid):
            progress("Drums: the snare or rim click follows the beat's repeating pattern")
        bass = next((track for track in tracks if track.name == "Bass"), None)
        heard_bass = {id(note): note.start for note in bass.notes} if bass is not None else {}
        for track in tracks:
            snap_to_grid(track, grid, rolls if track is drums else [])
        if bass is not None and drums is not None:
            moved = lock_bass_to_drums(bass, drums, grid, heard_bass)
            progress(f"Bass: {moved} late notes moved back onto the drum hit just before them")
        for track in tracks:
            # Drum rolls are fast repeats on purpose.
            if track is not drums:
                merge_ghost_notes(track, grid.beat_seconds / STRAIGHT_SLOTS)
        give_back_lonely_melody_notes(tracks, grid.beat_seconds, progress)
        heard_low_piano = {id(note): note.start for note in low_piano.notes}
        snap_to_grid(low_piano, grid, [])
        low_moved = lock_bass_to_drums(low_piano, drums, grid, heard_low_piano) if drums else 0
        merge_ghost_notes(low_piano, grid.beat_seconds / STRAIGHT_SLOTS)
        tracks = add_low_piano_bass(tracks, low_piano, grid.beat_seconds, progress)
        if low_moved and any(track.name == LOW_PIANO_PLAN.name for track in tracks):
            progress(
                f"{LOW_PIANO_PLAN.name}: {low_moved} late notes moved back onto the drum hit just before them"
            )
        vote_on_repeated_phrases(tracks, grid.beat_seconds, progress)
        midi = pretty_midi.PrettyMIDI(resolution=TICKS_PER_BEAT, initial_tempo=grid.bpm)
    midi.instruments.extend(tracks)
    return midi


def transcribe_to_file(
    audio_path: Path, output: Path, progress: Callable[[str], None] = print
) -> pretty_midi.PrettyMIDI:
    """Transcribe a song into the MIDI file output, with its stems and run report beside it."""
    stems_dir = output.with_name(f"{output.stem}-stems")
    midi = transcribe(audio_path, stems_dir, progress)
    output.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(output))
    report_path = output.with_name(f"{output.stem}-report.txt")
    report_path.write_text(format_run_report(midi) + "\n")
    return midi


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn a song into MIDI tracks.")
    parser.add_argument("audio", type=Path, help="the song, as a WAV or MP3 file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="where to write the MIDI file (default: output/<song name>.mid)",
    )
    args = parser.parse_args()

    if not args.audio.is_file():
        parser.error(f"{args.audio} doesn't exist")
    output = args.output or Path("output") / f"{args.audio.stem}.mid"

    try:
        midi = transcribe_to_file(args.audio, output)
    except SongProblem as problem:
        parser.exit(1, f"{problem}\n")
    print(f"Wrote {output}:")
    for track in midi.instruments:
        print(f"  {track.name}: {len(track.notes)} notes")
    print(f"Each track's audio is in {output.with_name(f'{output.stem}-stems')}/")
    print(f"Run report: {output.with_name(f'{output.stem}-report.txt')}")
