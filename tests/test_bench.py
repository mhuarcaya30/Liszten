"""The test bench's own logic: its songs, answer-key changes, alignment, and verdicts.

None of these run the models, so a bug in the bench can't hide behind them.
"""

import pretty_midi
import pytest

from liszten.bench import (
    PartResult,
    Song,
    cut_start,
    expected_shift,
    make_songs,
    same_instrument,
    scoring_notes,
    transpose,
)


def note(pitch: int, start: float, end: float | None = None) -> pretty_midi.Note:
    return pretty_midi.Note(100, pitch, start, start + 0.2 if end is None else end)


def instrument(program: int, is_drum: bool = False) -> pretty_midi.Instrument:
    return pretty_midi.Instrument(program=program, is_drum=is_drum)


def test_songs_are_the_same_every_run():
    def notes(songs: list[Song]):
        return [[(n.pitch, n.start) for t in s.tracks for n in t.notes] for s in songs]

    assert notes(make_songs()) == notes(make_songs())


def test_songs_have_their_parts_on_the_grid():
    for song in make_songs():
        # A twelfth of a beat holds both 16ths and the triplets swing uses.
        slot = song.beat_seconds / 12
        for track in song.tracks:
            assert track.notes, f"{song.name} {track.name} has no notes"
            for n in track.notes:
                assert n.start / slot == pytest.approx(round(n.start / slot))
    assert [t.name for t in make_songs()[0].tracks] == [
        "Bass",
        "Piano",
        "Flute",
        "String Ensemble",
        "Drums",
    ]


ORIGINAL_NOTE_COUNTS = {
    "pop": [72, 159, 67, 48, 212],
    "pluck": [80, 128, 57, 209],
    "duet": [128, 68],
}


def test_original_songs_are_unchanged():
    """The genre songs were added after the first three, which must stay as they were."""
    pop, pluck, duet = make_songs()[:3]
    assert [len(track.notes) for track in pop.tracks] == ORIGINAL_NOTE_COUNTS["pop"]
    assert [len(track.notes) for track in pluck.tracks] == ORIGINAL_NOTE_COUNTS["pluck"]
    assert [len(track.notes) for track in duet.tracks] == ORIGINAL_NOTE_COUNTS["duet"]


def test_genre_songs_cover_new_meters_and_feels():
    songs = {song.name: song for song in make_songs()}
    assert songs["waltz"].beats_per_bar == 3
    assert max(note.end for t in songs["waltz"].tracks for note in t.notes) == pytest.approx(
        16 * 3 * songs["waltz"].beat_seconds, abs=0.5
    )
    swing_sax = next(t for t in songs["swing"].tracks if t.name == "Tenor Sax")
    beat = songs["swing"].beat_seconds
    offbeats = {round((note.start / beat) % 1, 3) for note in swing_sax.notes} - {0.0}
    assert offbeats == {0.667}  # off-beat eighths land on the last triplet, never on the "and"


def test_bass_plays_one_note_at_a_time():
    for song in make_songs():
        for track in song.tracks:
            if track.name == "Bass":
                for first, second in zip(track.notes, track.notes[1:]):
                    assert first.end <= second.start


def test_cutting_the_start_moves_the_key_and_drops_cut_notes():
    track = instrument(0)
    track.notes = [note(60, 1.0), note(62, 1.9, 2.5), note(64, 2.5)]
    (cut,) = cut_start([track], 2.0)
    assert [(n.pitch, n.start) for n in cut.notes] == [(64, 0.5)]
    assert len(track.notes) == 3  # the original key is left alone


def test_transposing_leaves_drums_alone():
    piano, drums = instrument(0), instrument(0, is_drum=True)
    piano.notes, drums.notes = [note(60, 0)], [note(38, 0)]
    moved_piano, moved_drums = transpose([piano, drums], 1)
    assert moved_piano.notes[0].pitch == 61
    assert moved_drums.notes[0].pitch == 38


def test_simultaneous_drum_hits_count_once():
    drums = instrument(0, is_drum=True)
    drums.notes = [note(36, 0.0), note(42, 0.0), note(42, 0.5)]
    assert [n.start for n in scoring_notes(drums)] == [0.0, 0.5]


def test_expected_shift_after_cutting_the_start():
    # At 120 BPM a beat is 0.5 s and a bar 2 s. Cutting 2 s leaves a bar
    # start at the start. Cutting 2.1 s leaves one 0.1 s before the start,
    # so Liszten moves the notes 0.1 s later to put it on FL's first bar
    # line; cutting 1.8 s leaves one 0.2 s in, so the notes move 0.2 s
    # earlier. Cutting 1 s leaves one a whole second in: more than half a
    # beat, so the notes move 1 s later instead, onto FL's second bar line.
    assert expected_shift(2.0, 0.5) == pytest.approx(0.0)
    assert expected_shift(2.1, 0.5) == pytest.approx(0.1)
    assert expected_shift(1.8, 0.5) == pytest.approx(-0.2)
    assert expected_shift(1.0, 0.5) == pytest.approx(1.0)


def test_names_match_as_closely_as_yourmt3_can_tell():
    assert same_instrument(instrument(73), instrument(72))  # Flute, Piccolo: both "Pipe"
    assert not same_instrument(instrument(45), instrument(48))  # Pizzicato vs bowed
    assert not same_instrument(instrument(40), instrument(48))  # Violin vs String Ensemble
    assert same_instrument(instrument(0, is_drum=True), instrument(0, is_drum=True))


def test_verdict_names_the_biggest_drop():
    lost_in_separation = PartResult(
        "Piano", "Piano", True, 0.5, 0.4, 0.5, 0.4, clean=0.95, stem=0.45
    )
    assert lost_in_separation.lost_at().startswith("separation")
    late = PartResult("Bass", "Bass", True, 0.6, 0.6, 0.95, 0.95, clean=0.97, stem=0.96)
    assert "timing" in late.lost_at()
    fine = PartResult("Bass", "Bass", True, 0.95, 0.93, 0.95, 0.93, clean=0.97, stem=0.94)
    assert fine.lost_at() == "passes"
    assert PartResult("Flute").lost_at().startswith("missing")
