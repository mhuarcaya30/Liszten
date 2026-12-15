"""Score how closely Liszten's MIDI output matches an original MIDI file.

Each original part (MIDI track) gets two scores from 0 to 1. Both are
F-measures, so missed notes and extra notes both pull the score down:

- rhythmic alignment: notes start within 50 ms of the original's, any pitch
- melodic alignment: notes start within 50 ms and have exactly the right pitch

Drums also get one score per kind of drum (kick, snare, rim click, and so on),
so naming a hit as the wrong drum shows up even when its timing is right.

Each pitched part also gets a spread: of its notes Liszten wrote down on any
track, the share on the one track holding most of them. Pairing a part with a
single track can't tell a part split over two tracks from one half missed.
"""

import argparse
import io
import math
import re
from collections import Counter
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

import mido
import mir_eval
import numpy as np
import pretty_midi
from scipy.optimize import linear_sum_assignment

TIMING_MESSAGES = {"set_tempo", "time_signature", "key_signature"}
ONSET_TOLERANCE_SECONDS = 0.05
RHYTHMIC_TARGET = 0.95
MELODIC_TARGET = 0.90
# Lining Liszten's notes up with the answer key: notes count as lined up
# within this much, tried in steps of ALIGN_STEP_SECONDS.
ALIGN_TOLERANCE_SECONDS = 0.01
ALIGN_STEP_SECONDS = 0.005
# FL Studio's bars, which Liszten lines the song's bars up with (as in
# transcribe.py, kept apart so scoring doesn't load the models).
FL_BEATS_PER_BAR = 4
# General MIDI drum notes grouped by kind. Hi-hats, ride, and shakers share a
# kind: on Local Forecast the ride and cabasa are the same sound (2026-12-06).
DRUM_KINDS = {
    "Kick": {35, 36},
    "Snare": {38, 40},
    "Rim click": {37},
    "Hats, ride, shakers": {42, 44, 46, 51, 53, 54, 59, 69, 70, 82},
    "Toms, bongos": {41, 43, 45, 47, 48, 50, 60, 61, 62, 63, 64},
    "Crash": {49, 52, 55, 57},
}


@dataclass
class Part:
    name: str
    notes: list[pretty_midi.Note]
    is_drum: bool = False


@dataclass
class PartScore:
    original: str
    matched: str | None
    rhythmic: float
    melodic: float

    @property
    def done(self) -> bool:
        return self.rhythmic >= RHYTHMIC_TARGET and self.melodic >= MELODIC_TARGET


@dataclass
class TrackSpread:
    """Where one original part's notes landed among Liszten's pitched tracks."""

    part: str
    total: int  # the part's notes
    by_track: list[tuple[str, int]]  # found notes per Liszten track, most first

    @property
    def found(self) -> int:
        return sum(count for _, count in self.by_track)

    @property
    def on_one_track(self) -> float:
        return self.by_track[0][1] / self.found if self.by_track else 0.0


@dataclass
class DrumKindScore:
    kind: str
    original_count: int
    liszten_count: int
    rhythmic: float


@dataclass(frozen=True)
class Window:
    """A stretch of the song in seconds: start included, end excluded."""

    start: float
    end: float

    def contains(self, seconds: float) -> bool:
        return self.start <= seconds < self.end


WHOLE_SONG = Window(-math.inf, math.inf)


def move_timing_to_first_track(midi: mido.MidiFile) -> None:
    """Move tempo, time signature, and key changes into the first track.

    FL Studio writes the tempo into the second track, but pretty_midi only
    reads timing from the first and otherwise assumes 120 BPM, which would
    put every note at the wrong time.
    """
    timing_events = []
    tracks_events = []
    for index, track in enumerate(midi.tracks):
        events = list(zip(accumulate(message.time for message in track), track))
        if index > 0:
            timing_events += [event for event in events if event[1].type in TIMING_MESSAGES]
            events = [event for event in events if event[1].type not in TIMING_MESSAGES]
        tracks_events.append(events)
    if midi.tracks:
        tracks_events[0] = sorted(tracks_events[0] + timing_events, key=lambda event: event[0])

    midi.tracks = []
    for events in tracks_events:
        track = mido.MidiTrack()
        previous_tick = 0
        for tick, message in events:
            track.append(message.copy(time=tick - previous_tick))
            previous_tick = tick
        midi.tracks.append(track)


def read_midi(path: str) -> pretty_midi.PrettyMIDI:
    midi = mido.MidiFile(path)
    move_timing_to_first_track(midi)
    # pretty_midi reads from a file, so save the fixed copy to memory. Saving
    # also moves the first track's end marker back after the moved events.
    buffer = io.BytesIO()
    midi.save(file=buffer)
    buffer.seek(0)
    return pretty_midi.PrettyMIDI(buffer)


def part_names(midi_path: Path) -> dict[int, str]:
    """The part names in the song's notes file (the MIDI's name with .md), by MIDI track number.

    The notes file's "| MIDI track | Instrument |" table names each part, since
    FL Studio names every exported track after its instrument plugin. Empty if
    there is no notes file or no such table.
    """
    notes_path = midi_path.with_suffix(".md")
    if not notes_path.is_file():
        return {}
    names = {}
    in_table = False
    for line in notes_path.read_text().splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells[:2] == ["MIDI track", "Instrument"]:
            in_table = True
        elif in_table and len(cells) >= 2 and cells[0].isdigit():
            names[int(cells[0])] = cells[1]
        elif in_table and not line.startswith("|"):
            in_table = False
    return names


def load_parts(midi: pretty_midi.PrettyMIDI, names: dict[int, str] | None = None) -> list[Part]:
    """Turn each non-empty track into a part, numbered by its position in the file.

    The number keeps parts apart when FL Studio gives every track the same
    name (the instrument plugin's). names, by track number, replace the MIDI's.
    """
    names = names or {}
    return [
        Part(
            f"{index + 1}. {names.get(index + 1) or instrument.name.strip() or 'Untitled'}",
            instrument.notes,
            instrument.is_drum,
        )
        for index, instrument in enumerate(midi.instruments)
        if instrument.notes
    ]


def count_tracks(midi: pretty_midi.PrettyMIDI) -> int:
    """The tracks that hold notes, with all drum tracks counted as one, as Liszten writes them."""
    pitched = sum(1 for track in midi.instruments if track.notes and not track.is_drum)
    has_drums = any(track.notes and track.is_drum for track in midi.instruments)
    return pitched + has_drums


def format_track_count(output_tracks: int, original_tracks: int) -> str:
    """Liszten's track count against the answer key's, the goalpost for splitting parts."""
    difference = output_tracks - original_tracks
    if difference == 0:
        verdict = "the same as the answer key"
    else:
        verdict = f"{abs(difference)} {'more' if difference > 0 else 'fewer'} than the answer key"
    return f"Tracks: Liszten {output_tracks}, answer key {original_tracks} ({verdict})"


def parse_measures(text: str) -> tuple[int, int]:
    """Parse "13-44" or "13" into a first and last measure."""
    match = re.fullmatch(r"(\d+)(?:-(\d+))?", text)
    if match:
        first = int(match[1])
        last = int(match[2] or match[1])
        if 1 <= first <= last:
            return first, last
    raise argparse.ArgumentTypeError(f"expected measures like 1-12, not {text!r}")


def measure_window(midi: pretty_midi.PrettyMIDI, first: int, last: int) -> Window:
    """Find where measures first through last fall in seconds, using the file's tempo."""
    downbeats = midi.get_downbeats()
    if last > len(downbeats):
        raise ValueError(f"the original has only {len(downbeats)} measures")
    end = downbeats[last] if last < len(downbeats) else math.inf
    return Window(float(downbeats[first - 1]), float(end))


def parts_in_window(parts: list[Part], window: Window) -> list[Part]:
    return [part for part in parts if any(window.contains(note.start) for note in part.notes)]


def note_f_measure(
    original: list[pretty_midi.Note],
    estimate: list[pretty_midi.Note],
    match_pitch: bool,
    window: Window = WHOLE_SONG,
    onset_tolerance: float = ONSET_TOLERANCE_SECONDS,
) -> float:
    def to_arrays(notes: list[pretty_midi.Note]) -> tuple[np.ndarray, np.ndarray]:
        intervals = np.array([[note.start, note.end] for note in notes])
        # Giving every note the same pitch makes the comparison ignore pitch.
        pitches = np.array(
            [pretty_midi.note_number_to_hz(note.pitch) if match_pitch else 440.0 for note in notes]
        )
        return intervals, pitches

    matches = []
    if original and estimate:
        # mir_eval's default pitch tolerance (50 cents) is half a semitone, so
        # whole MIDI notes only match when they are the same note.
        # offset_ratio=None ignores note lengths.
        matches = mir_eval.transcription.match_notes(
            *to_arrays(original),
            *to_arrays(estimate),
            onset_tolerance=onset_tolerance,
            offset_ratio=None,
        )

    # A matched Liszten note counts on the same side of the window's edges as
    # the original note it matched, so a note detected a few milliseconds
    # early or late at an edge is neither lost nor counted as extra.
    partner_start = {
        estimate_index: original[original_index].start for original_index, estimate_index in matches
    }
    original_count = sum(window.contains(note.start) for note in original)
    estimate_count = sum(
        window.contains(partner_start.get(index, note.start)) for index, note in enumerate(estimate)
    )
    matched_count = sum(
        window.contains(original[original_index].start) for original_index, _ in matches
    )

    if original_count == 0 and estimate_count == 0:
        return 1.0
    # The F-measure: the balance of "how many original notes were found" and
    # "how many Liszten notes are real".
    return 2 * matched_count / (original_count + estimate_count)


def shifted(notes: list[pretty_midi.Note], seconds: float) -> list[pretty_midi.Note]:
    return [
        pretty_midi.Note(n.velocity, n.pitch, n.start + seconds, n.end + seconds) for n in notes
    ]


ANY_DRUM = -1  # stands in for a pitch: every drum hit lines up with every other


def starts_by_sound(parts: list[Part]) -> dict[int, np.ndarray]:
    """Note starts, sorted, by pitch; all drum hits together under ANY_DRUM."""
    starts: dict[int, list[float]] = {}
    for part in parts:
        for note in part.notes:
            starts.setdefault(ANY_DRUM if part.is_drum else note.pitch, []).append(note.start)
    return {sound: np.sort(times) for sound, times in starts.items()}


def distance_to_nearest(sorted_times: np.ndarray, times: np.ndarray) -> np.ndarray:
    """How far each of times is from the nearest of sorted_times."""
    after = np.clip(np.searchsorted(sorted_times, times), 0, len(sorted_times) - 1)
    before = np.clip(after - 1, 0, len(sorted_times) - 1)
    return np.minimum(np.abs(sorted_times[after] - times), np.abs(sorted_times[before] - times))


def best_shift(originals: list[Part], estimates: list[Part], beat_seconds: float) -> float:
    """The time shift that lines Liszten's notes up with the key.

    Grid snapping moves every note so the song's bars start on FL Studio's
    bar lines: at most half a beat earlier, or up to a bar (of beat_seconds
    beats, FL_BEATS_PER_BAR to a bar) later. So the shift that undoes it is
    searched over that range. The shift that lines up the most notes wins.
    Several neighboring shifts line up as many, so of those it takes the one
    where the lined-up notes sit closest, then the smallest.

    A note lines up only with a note of the same pitch, and a drum hit with
    any drum hit (drum kits differ in which drum plays). Measured 2026-12-09:
    counting any two starts, the bench's metal, with a kick on every 16th,
    lined up slightly better one 16th off (90 ms), so every part scored near
    0; with pitches, metal lines up at 0 ms and the other 12 songs within 5
    ms of where they did.
    """
    key = starts_by_sound(originals)
    found = starts_by_sound(estimates)
    if sum(len(starts) for starts in key.values()) < 2 or not found:
        return 0.0

    def fit(shift: float) -> tuple[int, float, float]:
        lined_up, distance = 0, 0.0
        for sound, starts in found.items():
            if sound not in key:
                continue
            nearest = distance_to_nearest(key[sound], starts + shift)
            close = nearest <= ALIGN_TOLERANCE_SECONDS
            lined_up += int(np.sum(close))
            distance += float(np.sum(nearest[close]))
        return lined_up, -distance, -abs(shift)

    earliest = -(FL_BEATS_PER_BAR - 0.5) * beat_seconds
    shifts = np.arange(earliest, beat_seconds / 2 + ALIGN_STEP_SECONDS / 2, ALIGN_STEP_SECONDS)
    return float(max(shifts, key=fit))


def score_parts(
    originals: list[Part], estimates: list[Part], window: Window = WHOLE_SONG
) -> list[PartScore]:
    """Pair each original part with the Liszten track that matches it best.

    Track names are not compared, since FL Studio and Liszten name tracks
    differently. Each Liszten track is paired with at most one original part.
    """
    rhythmic = np.array(
        [
            [note_f_measure(o.notes, e.notes, match_pitch=False, window=window) for e in estimates]
            for o in originals
        ]
    )
    melodic = np.array(
        [
            [note_f_measure(o.notes, e.notes, match_pitch=True, window=window) for e in estimates]
            for o in originals
        ]
    )
    # Keep the tables two-dimensional even when one file has no parts.
    rhythmic = rhythmic.reshape(len(originals), len(estimates))
    melodic = melodic.reshape(len(originals), len(estimates))
    rows, columns = linear_sum_assignment(rhythmic + melodic, maximize=True)
    pairs = {row: column for row, column in zip(rows, columns) if rhythmic[row, column] > 0}

    scores = []
    for row, original in enumerate(originals):
        if row in pairs:
            column = pairs[row]
            scores.append(
                PartScore(
                    original.name,
                    estimates[column].name,
                    rhythmic[row, column],
                    melodic[row, column],
                )
            )
        else:
            scores.append(PartScore(original.name, None, 0.0, 0.0))
    return scores


@dataclass
class ScoreResult:
    """Everything the scorer reports for one Liszten MIDI against its answer key."""

    scores: list[PartScore]
    estimates: list[Part]
    shift: float  # seconds Liszten's notes were moved to line up with the key
    output_tracks: int
    original_tracks: int
    drum_kinds: list[DrumKindScore]
    spreads: list[TrackSpread]


def score_midi(
    original_midi: pretty_midi.PrettyMIDI,
    output_midi: pretty_midi.PrettyMIDI,
    window: Window = WHOLE_SONG,
    names: dict[int, str] | None = None,
) -> ScoreResult:
    """Score Liszten's MIDI against the answer key, as `liszten-score` and the app both do.

    names, by MIDI track number, name the answer key's parts (see part_names).
    """
    # Liszten moves its notes (by the tempo it wrote) so the song's bars start
    # on FL Studio's bar lines; undo that before scoring.
    estimates = load_parts(output_midi)
    beat_seconds = 60 / output_midi.get_tempo_changes()[1][0]
    shift = best_shift(load_parts(original_midi), estimates, beat_seconds)
    estimates = [Part(part.name, shifted(part.notes, shift), part.is_drum) for part in estimates]
    originals = parts_in_window(load_parts(original_midi, names), window)
    estimates = parts_in_window(estimates, window)
    return ScoreResult(
        score_parts(originals, estimates, window),
        estimates,
        shift,
        count_tracks(output_midi),
        count_tracks(original_midi),
        score_drum_kinds(
            drum_notes(original_midi), shifted(drum_notes(output_midi), shift), window
        ),
        track_spreads(originals, estimates, window),
    )


def track_spreads(
    originals: list[Part], estimates: list[Part], window: Window = WHOLE_SONG
) -> list[TrackSpread]:
    """For each pitched original part, which Liszten tracks its notes were found on.

    A note is found on a track that has the same pitch starting within
    ONSET_TOLERANCE_SECONDS (the nearest, if several). Drums are left out on
    both sides: a kick and a low bass note can share a pitch number.
    """
    # pitch -> (start times, sorted; the track each note is on)
    by_pitch: dict[int, tuple[np.ndarray, list[str]]] = {}
    pitched = [(note, part.name) for part in estimates if not part.is_drum for note in part.notes]
    for pitch in {note.pitch for note, _ in pitched}:
        notes = sorted((note.start, name) for note, name in pitched if note.pitch == pitch)
        by_pitch[pitch] = (np.array([start for start, _ in notes]), [name for _, name in notes])

    spreads = []
    for original in originals:
        if original.is_drum:
            continue
        in_window = [note for note in original.notes if window.contains(note.start)]
        found: Counter[str] = Counter()
        for note in in_window:
            if note.pitch not in by_pitch:
                continue
            starts, names = by_pitch[note.pitch]
            nearest = int(np.argmin(np.abs(starts - note.start)))
            if abs(starts[nearest] - note.start) <= ONSET_TOLERANCE_SECONDS:
                found[names[nearest]] += 1
        spreads.append(TrackSpread(original.name, len(in_window), found.most_common()))
    return spreads


def format_spreads(spreads: list[TrackSpread], shown_tracks: int = 3) -> str:
    """Each part's found notes and the share on one track, naming the tracks that hold them."""
    if not spreads:
        return ""
    tolerance_ms = ONSET_TOLERANCE_SECONDS * 1000
    lines = [
        f"Where each part's notes landed (found: same pitch within {tolerance_ms:.0f} ms on any track)",
        f"{'Original part':<20} {'Found':>9} {'On one track':>13}  Tracks",
    ]
    for spread in spreads:
        found = f"{spread.found}/{spread.total}"
        share = f"{spread.on_one_track:.1%}" if spread.by_track else "-"
        tracks = ", ".join(f"{name} {count}" for name, count in spread.by_track[:shown_tracks])
        lines.append(f"{spread.part[:20]:<20} {found:>9} {share:>13}  {tracks}")
    return "\n".join(lines)


def drum_notes(midi: pretty_midi.PrettyMIDI) -> list[pretty_midi.Note]:
    return [note for track in midi.instruments if track.is_drum for note in track.notes]


def drum_kind(pitch: int) -> str:
    return next((kind for kind, pitches in DRUM_KINDS.items() if pitch in pitches), "Other")


def score_drum_kinds(
    original: list[pretty_midi.Note], estimate: list[pretty_midi.Note], window: Window = WHOLE_SONG
) -> list[DrumKindScore]:
    """A rhythmic score for each kind of drum in either file, most common in the key first."""
    original_kinds = [drum_kind(note.pitch) for note in original]
    estimate_kinds = [drum_kind(note.pitch) for note in estimate]
    kinds = sorted(
        set(original_kinds) | set(estimate_kinds),
        key=lambda kind: (-original_kinds.count(kind), -estimate_kinds.count(kind)),
    )
    scores = []
    for kind in kinds:
        original_of_kind = [n for n, k in zip(original, original_kinds) if k == kind]
        estimate_of_kind = [n for n, k in zip(estimate, estimate_kinds) if k == kind]
        original_count = sum(window.contains(note.start) for note in original_of_kind)
        estimate_count = sum(window.contains(note.start) for note in estimate_of_kind)
        if original_count or estimate_count:  # leave out kinds that only play outside the window
            scores.append(
                DrumKindScore(
                    kind,
                    original_count,
                    estimate_count,
                    note_f_measure(
                        original_of_kind, estimate_of_kind, match_pitch=False, window=window
                    ),
                )
            )
    return scores


def format_drum_kinds(scores: list[DrumKindScore]) -> str:
    """The drum scores by kind, or nothing if neither file has drums."""
    if not scores:
        return ""
    lines = [f"{'Drums by kind':<20} {'Key':>6} {'Liszten':>8} {'Rhythmic':>9}"]
    for score in scores:
        lines.append(
            f"{score.kind:<20} {score.original_count:>6} {score.liszten_count:>8} {score.rhythmic:>9.1%}"
        )
    return "\n".join(lines)


def unmatched_tracks(scores: list[PartScore], estimates: list[Part]) -> list[str]:
    """Liszten's tracks that no part of the answer key was paired with."""
    matched_names = {score.matched for score in scores}
    return [estimate.name for estimate in estimates if estimate.name not in matched_names]


def format_report(scores: list[PartScore], estimates: list[Part]) -> str:
    lines = [f"{'Original part':<20} {'Liszten track':<20} {'Rhythmic':>8} {'Melodic':>8}  Done"]
    for score in scores:
        matched = score.matched or "(none)"
        done = "yes" if score.done else "no"
        lines.append(
            f"{score.original[:20]:<20} {matched[:20]:<20} {score.rhythmic:>8.1%} {score.melodic:>8.1%}  {done}"
        )
    lines.append(
        f"Targets: {RHYTHMIC_TARGET:.0%} rhythmic, {MELODIC_TARGET:.0%} melodic, "
        f"onsets within {ONSET_TOLERANCE_SECONDS * 1000:.0f} ms."
    )
    extra = unmatched_tracks(scores, estimates)
    if extra:
        lines.append(f"Liszten tracks with no original part: {', '.join(extra)}")
    return "\n".join(lines)


def read_midi_or_exit(parser: argparse.ArgumentParser, path: str) -> pretty_midi.PrettyMIDI:
    try:
        return read_midi(path)
    except (OSError, ValueError, EOFError) as error:
        parser.error(f"couldn't read {path} as a MIDI file ({error})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score Liszten's MIDI output against an original MIDI file."
    )
    parser.add_argument("original", help="the original MIDI file (the answer key)")
    parser.add_argument("output", help="the MIDI file Liszten produced")
    parser.add_argument(
        "--measures",
        type=parse_measures,
        help="score only these measures of the original, like 1-12",
    )
    args = parser.parse_args()

    original_midi = read_midi_or_exit(parser, args.original)
    output_midi = read_midi_or_exit(parser, args.output)
    window = WHOLE_SONG
    if args.measures:
        try:
            window = measure_window(original_midi, *args.measures)
        except ValueError as error:
            parser.error(str(error))
        first, last = args.measures
        end = "the end" if window.end == math.inf else f"{window.end:.1f}s"
        print(f"Measures {first}-{last} ({window.start:.1f}s to {end})")

    result = score_midi(original_midi, output_midi, window, part_names(Path(args.original)))
    if abs(result.shift) >= ALIGN_STEP_SECONDS:
        print(f"Liszten's notes moved {result.shift * 1000:+.0f} ms to line up with the original")
    print(format_report(result.scores, result.estimates))
    print(format_track_count(result.output_tracks, result.original_tracks))
    drum_table = format_drum_kinds(result.drum_kinds)
    if drum_table:
        print()
        print(drum_table)
    spread_table = format_spreads(result.spreads)
    if spread_table:
        print()
        print(spread_table)
