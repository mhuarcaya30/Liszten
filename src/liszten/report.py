"""A plain-text report on a Liszten MIDI file: its tempo, and each track's
notes and ghost notes, with where the ghost notes are in FL Studio's bars.

Liszten writes one next to every MIDI file it makes; `liszten-report` writes
one for any MIDI file, such as an older output to compare with.
"""

import argparse

import pretty_midi

from liszten.scoring import read_midi_or_exit

BEATS_PER_BAR = 4  # Liszten only handles 4/4 so far
REPORT_WIDTH = 100
# How far apart two times can be and still count as the same grid line, for
# notes already snapped (rounding leaves them a hair apart).
GRID_SLACK_SECONDS = 0.01
GHOST_NOTE_MEANING = (
    "A ghost note plays its pitch again a 16th or less after it last started, with no rest "
    "between: usually one held note chopped up."
)


def find_ghost_notes(track: pretty_midi.Instrument, sixteenth: float) -> list[pretty_midi.Note]:
    """Notes that repeat their pitch a 16th or less after it last started, with no rest.

    Basic Pitch hears vibrato, a swell, or a drum hit inside a held note as
    the note starting again, so the held note comes out as a run of 16ths.
    On challenge's Other track, 88% of these repeats are not in the original.
    """
    ghosts, latest = [], {}
    for note in track.notes:
        previous = latest.get(note.pitch)
        if (
            previous is not None
            and note.start - previous.start <= sixteenth + GRID_SLACK_SECONDS
            and note.start <= previous.end + GRID_SLACK_SECONDS
        ):
            ghosts.append(note)
        latest[note.pitch] = note
    return ghosts


def bar_and_beat(seconds: float, beat_seconds: float) -> str:
    # A hair of slack, so a note snapped onto a beat line isn't read as just before it.
    beats = int(seconds / beat_seconds + 1e-6)
    return f"bar {beats // BEATS_PER_BAR + 1} beat {beats % BEATS_PER_BAR + 1}"


def format_run_report(midi: pretty_midi.PrettyMIDI) -> str:
    bpm = midi.get_tempo_changes()[1][0]
    beat_seconds = 60 / bpm
    lines = [f"Tempo: {bpm:.2f} BPM", GHOST_NOTE_MEANING, ""]
    for track in midi.instruments:
        if track.is_drum:
            lines.append(f"{track.name}: {len(track.notes)} notes")
            continue
        ghosts = find_ghost_notes(track, beat_seconds / 4)
        lines.append(f"{track.name}: {len(track.notes)} notes, {len(ghosts)} ghost notes")
        # One entry per beat, even if several ghost notes start in it.
        places = dict.fromkeys(bar_and_beat(note.start, beat_seconds) for note in ghosts)
        if places:
            lines.extend(wrap_places(list(places)))
    return "\n".join(lines)


def wrap_places(places: list[str]) -> list[str]:
    """Lay out "bar 3 beat 1"-style places in lines, breaking only between places."""
    lines, line = [], "  at " + places[0]
    for place in places[1:]:
        if len(line) + len(", ") + len(place) > REPORT_WIDTH:
            lines.append(line + ",")
            line = "     " + place
        else:
            line += ", " + place
    return [*lines, line]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Report the tracks and ghost notes in a MIDI file."
    )
    parser.add_argument("midi", help="the MIDI file, such as one Liszten made")
    args = parser.parse_args()
    print(format_run_report(read_midi_or_exit(parser, args.midi)))
