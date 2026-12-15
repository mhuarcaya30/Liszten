import argparse

import mido
import pretty_midi
import pytest

from liszten.scoring import (
    Part,
    Window,
    best_shift,
    count_tracks,
    format_report,
    format_track_count,
    load_parts,
    measure_window,
    parse_measures,
    part_names,
    read_midi,
    score_drum_kinds,
    score_parts,
    track_spreads,
)

C_MAJOR_SCALE = [60, 62, 64, 65, 67, 69, 71, 72]


def make_notes(
    pitches: list[int], shift_seconds: float = 0.0, transpose: int = 0
) -> list[pretty_midi.Note]:
    """One note every half second, each a quarter second long."""
    return [
        pretty_midi.Note(
            velocity=100,
            pitch=pitch + transpose,
            start=i * 0.5 + shift_seconds,
            end=i * 0.5 + 0.25 + shift_seconds,
        )
        for i, pitch in enumerate(pitches)
    ]


def score_one(original: list[pretty_midi.Note], estimate: list[pretty_midi.Note]):
    [score] = score_parts([Part("Melody", original)], [Part("Liszten", estimate)])
    return score


def test_identical_part_scores_perfectly():
    score = score_one(make_notes(C_MAJOR_SCALE), make_notes(C_MAJOR_SCALE))
    assert score.rhythmic == 1.0
    assert score.melodic == 1.0
    assert score.done


def test_wrong_octave_keeps_rhythm_but_loses_melody():
    score = score_one(make_notes(C_MAJOR_SCALE), make_notes(C_MAJOR_SCALE, transpose=12))
    assert score.rhythmic == 1.0
    assert score.melodic == 0.0


def test_onsets_within_50_ms_count_as_on_time():
    score = score_one(make_notes(C_MAJOR_SCALE), make_notes(C_MAJOR_SCALE, shift_seconds=0.04))
    assert score.rhythmic == 1.0


def test_onsets_more_than_50_ms_late_count_as_missed():
    score = score_one(make_notes(C_MAJOR_SCALE), make_notes(C_MAJOR_SCALE, shift_seconds=0.08))
    assert score.rhythmic == 0.0


def test_extra_notes_lower_the_score():
    original = make_notes(C_MAJOR_SCALE)
    extra = make_notes(C_MAJOR_SCALE, shift_seconds=0.25)
    score = score_one(original, original + extra)
    # Every original note is found, but half the output notes are wrong.
    assert score.rhythmic == pytest.approx(2 / 3)
    assert not score.done


def test_parts_are_paired_by_notes_not_names():
    melody = Part("Lead", make_notes(C_MAJOR_SCALE))
    bass = Part("Bass", make_notes([36, 43, 36, 43], shift_seconds=0.1))
    estimates = [Part("track 1", bass.notes), Part("track 2", melody.notes)]
    scores = score_parts([melody, bass], estimates)
    assert [score.matched for score in scores] == ["track 2", "track 1"]
    assert all(score.done for score in scores)


def test_missing_part_scores_zero():
    scores = score_parts([Part("Melody", make_notes(C_MAJOR_SCALE))], [])
    assert scores[0].matched is None
    assert scores[0].rhythmic == 0.0
    assert "(none)" in format_report(scores, [])


def test_report_lists_extra_tracks():
    melody = Part("Lead", make_notes(C_MAJOR_SCALE))
    stray = Part("noise", make_notes([90], shift_seconds=10.0))
    scores = score_parts([melody], [melody, stray])
    assert "Liszten tracks with no original part: noise" in format_report(scores, [melody, stray])


def test_load_parts_reads_a_midi_file(tmp_path):
    midi = pretty_midi.PrettyMIDI()
    lead = pretty_midi.Instrument(program=0, name="Lead")
    lead.notes = make_notes(C_MAJOR_SCALE)
    drums = pretty_midi.Instrument(program=0, is_drum=True)
    drums.notes = make_notes([36, 38, 36, 38])
    midi.instruments = [lead, drums, pretty_midi.Instrument(program=0, name="Empty")]
    path = tmp_path / "song.mid"
    midi.write(str(path))

    parts = load_parts(read_midi(str(path)))
    assert [part.name for part in parts] == ["1. Lead", "2. Untitled"]
    assert [note.pitch for note in parts[0].notes] == C_MAJOR_SCALE


def test_load_parts_reads_tempo_from_fl_studios_second_track(tmp_path):
    # FL Studio's layout: time signature in track 1, tempo in track 2, notes after.
    midi = mido.MidiFile(type=1, ticks_per_beat=96)
    midi.tracks.append(mido.MidiTrack([mido.MetaMessage("time_signature")]))
    midi.tracks.append(mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(180))]))
    notes = mido.MidiTrack()
    for _ in range(4):
        notes.append(mido.Message("note_on", note=60, velocity=100, time=0))
        notes.append(mido.Message("note_off", note=60, velocity=0, time=96))
    midi.tracks.append(notes)
    path = tmp_path / "fl_export.mid"
    midi.save(path)

    [part] = load_parts(read_midi(str(path)))
    # One beat at 180 BPM is a third of a second (at 120 BPM it would be half).
    assert [note.start for note in part.notes] == pytest.approx([0, 1 / 3, 2 / 3, 1], abs=0.001)


def test_window_ignores_notes_outside_it():
    original = make_notes(C_MAJOR_SCALE)  # notes start at 0.0 to 3.5 seconds
    estimate = make_notes(C_MAJOR_SCALE[:4]) + make_notes([90] * 4, shift_seconds=2.0)
    # The first four notes are right; the wrong ones start at 2.0 seconds or later.
    [score] = score_parts([Part("Melody", original)], [Part("Liszten", estimate)], Window(0, 2.0))
    assert score.melodic == 1.0


def test_note_detected_just_before_the_window_end_is_not_extra():
    original = make_notes([60, 62, 64, 65])  # starts at 0, 0.5, 1.0, 1.5 seconds
    estimate = make_notes([60, 62, 64]) + [pretty_midi.Note(100, 65, 1.47, 1.7)]
    # The window ends at 1.5 seconds: the last original note is outside it, and
    # the Liszten note that matches it at 1.47 seconds must not count as extra.
    [score] = score_parts([Part("Melody", original)], [Part("Liszten", estimate)], Window(0, 1.5))
    assert score.melodic == 1.0


def test_measure_window_uses_the_tempo():
    midi = pretty_midi.PrettyMIDI(initial_tempo=180)
    piano = pretty_midi.Instrument(program=0)
    piano.notes = [pretty_midi.Note(100, 60, 0, 30)]
    midi.instruments = [piano]
    # A 4/4 measure at 180 BPM lasts 4/3 seconds, so measure 13 starts at 16 seconds.
    window = measure_window(midi, 1, 12)
    assert (window.start, window.end) == pytest.approx((0, 16.0))
    with pytest.raises(ValueError, match="only 23 measures"):
        measure_window(midi, 1, 30)


def test_parse_measures():
    assert parse_measures("1-12") == (1, 12)
    assert parse_measures("5") == (5, 5)
    for bad in ["12-1", "0-4", "intro", "1-"]:
        with pytest.raises(argparse.ArgumentTypeError):
            parse_measures(bad)


def test_count_tracks_counts_every_drum_track_as_one():
    midi = pretty_midi.PrettyMIDI()
    for program, is_drum, notes in [
        (0, False, 2),
        (45, False, 1),
        (0, True, 3),
        (0, True, 1),
        (68, False, 0),
    ]:
        track = pretty_midi.Instrument(program=program, is_drum=is_drum)
        track.notes = make_notes(C_MAJOR_SCALE[:notes])
        midi.instruments.append(track)

    assert count_tracks(midi) == 3


def test_format_track_count_says_how_far_off_liszten_is():
    assert format_track_count(5, 5).endswith("(the same as the answer key)")
    assert format_track_count(4, 5).endswith("(1 fewer than the answer key)")
    assert format_track_count(10, 8).endswith("(2 more than the answer key)")


def test_best_shift_undoes_liszten_moving_notes_onto_fl_lines():
    # A song whose first beat isn't at the start: Liszten moves every note
    # 0.13 s earlier so a beat sits on FL Studio's first beat line.
    def at(start):
        return pretty_midi.Note(100, 60, start, start + 0.1)

    key = [Part("key", [at(t * 0.25) for t in range(16)] + [at(0.6)])]
    found = [Part("found", [at(n.start - 0.13) for n in key[0].notes])]
    assert best_shift(key, found, beat_seconds=0.5) == pytest.approx(0.13)
    assert best_shift(key, key, beat_seconds=0.5) == pytest.approx(0.0)
    # Moved 1.1 s later so the song's first bar sits on an FL bar line.
    found = [Part("found", [at(n.start + 1.1) for n in key[0].notes])]
    assert best_shift(key, found, beat_seconds=0.5) == pytest.approx(-1.1)


def test_best_shift_lines_up_by_pitch_when_every_16th_is_busy():
    # As in the bench's metal: kicks and bass between them fill every 16th, so
    # any whole-16th slide lines up as many starts. Liszten missed the first
    # bass note and heard one extra kick after the end; counting starts alone,
    # a slide one 16th early then lined up one more, and every part scored ~0.
    sixteenth = 0.1
    bass = [pretty_midi.Note(100, 40, i * sixteenth, i * sixteenth + 0.05) for i in range(0, 32, 2)]
    kicks = [drum_hit(36, i * sixteenth) for i in range(1, 32, 2)]
    key = [Part("Bass", bass), Part("Drums", kicks, is_drum=True)]
    found = [Part("Bass", bass[1:]), Part("Drums", [*kicks, drum_hit(36, 3.2)], is_drum=True)]

    assert best_shift(key, found, beat_seconds=4 * sixteenth) == pytest.approx(0.0)


def test_best_shift_lines_up_drums_whichever_drum_plays():
    # The key's drum kit has a snare where Liszten wrote a kick: still a hit.
    times = [t * 0.25 for t in range(16)] + [0.6]
    key = [Part("Drums", [drum_hit(38, time) for time in times], is_drum=True)]
    found = [Part("Drums", [drum_hit(36, time - 0.13) for time in times[1:]], is_drum=True)]

    assert best_shift(key, found, beat_seconds=0.5) == pytest.approx(0.13)


def drum_hit(pitch: int, start: float) -> pretty_midi.Note:
    return pretty_midi.Note(velocity=100, pitch=pitch, start=start, end=start + 0.1)


def test_drum_kinds_score_the_right_drum_not_just_the_right_time():
    # The key plays a rim click and a ride on each beat; Liszten hears a snare
    # (wrong drum, right time) and a hi-hat (counts with the ride).
    beats = [0.0, 0.5, 1.0, 1.5]
    key = [drum_hit(37, beat) for beat in beats] + [drum_hit(59, beat) for beat in beats]
    found = [drum_hit(38, beat) for beat in beats] + [drum_hit(42, beat) for beat in beats]
    scores = {score.kind: score for score in score_drum_kinds(key, found)}
    assert scores["Rim click"].rhythmic == 0.0
    assert scores["Snare"].rhythmic == 0.0
    assert scores["Hats, ride, shakers"].rhythmic == 1.0
    assert (scores["Rim click"].original_count, scores["Rim click"].liszten_count) == (4, 0)


def test_drum_kinds_leave_out_kinds_outside_the_window():
    key = [drum_hit(36, 0.0), drum_hit(42, 5.0)]
    scores = score_drum_kinds(key, key, window=Window(4.0, 6.0))
    assert [score.kind for score in scores] == ["Hats, ride, shakers"]


def test_track_spreads_show_a_part_split_over_two_tracks():
    pad = make_notes(C_MAJOR_SCALE + C_MAJOR_SCALE[:2])  # 10 notes
    sax = Part("Soprano Sax", pad[:6])
    trumpet = Part("Trumpet", make_notes(C_MAJOR_SCALE, shift_seconds=0.03)[6:9])  # 30 ms late
    # A kick on the same pitch at the same moment isn't a found note.
    drums = Part("Drums", [pad[9]], is_drum=True)

    [spread] = track_spreads([Part("Pad", pad)], [sax, trumpet, drums])

    assert spread.total == 10
    assert spread.by_track == [("Soprano Sax", 6), ("Trumpet", 2)]
    assert spread.found == 8
    assert spread.on_one_track == 0.75


def test_track_spreads_leave_out_drum_parts():
    assert track_spreads([Part("Drums", make_notes([36, 38]), is_drum=True)], []) == []


def test_part_names_come_from_the_songs_notes_table(tmp_path):
    (tmp_path / "song.md").write_text(
        "# song\n\n| MIDI track | Instrument | Role |\n|---|---|---|\n"
        "| 1 | Chords | Harmony |\n| 2 | Pad | Arpeggios |\n\nAfter the table.\n"
    )
    midi = pretty_midi.PrettyMIDI()
    for _ in range(2):
        track = pretty_midi.Instrument(0, name="SGM-v2.01-NicePia")
        track.notes = make_notes([60])
        midi.instruments.append(track)

    names = part_names(tmp_path / "song.mid")

    assert names == {1: "Chords", 2: "Pad"}
    assert [part.name for part in load_parts(midi, names)] == ["1. Chords", "2. Pad"]
    assert part_names(tmp_path / "no-notes.mid") == {}
