import pretty_midi

from liszten.report import format_run_report


def test_run_report_counts_ghost_notes_and_says_where_they_are():
    # 100 BPM, so a beat is 0.6 s and a 16th is 0.15 s.
    midi = pretty_midi.PrettyMIDI(initial_tempo=100)
    other = pretty_midi.Instrument(program=48, name="Other")
    other.notes = [
        pretty_midi.Note(90, 60, 0.0, 0.15),
        pretty_midi.Note(80, 60, 0.15, 0.3),  # ghost in bar 1, beat 1
        pretty_midi.Note(90, 64, 2.4, 2.55),
        pretty_midi.Note(80, 64, 2.55, 2.7),  # ghost in bar 2, beat 1
    ]
    drums = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
    # A drum roll is fast repeats on purpose, so drums are never ghosts.
    drums.notes = [pretty_midi.Note(100, 38, t / 20, t / 20 + 0.05) for t in range(8)]
    midi.instruments.extend([other, drums])

    report = format_run_report(midi)
    assert "Tempo: 100.00 BPM" in report
    assert "Other: 4 notes, 2 ghost notes" in report
    assert "Drums: 8 notes" in report
    assert "bar 1 beat 1, bar 2 beat 1" in report
