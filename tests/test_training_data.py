import pretty_midi

from liszten.bench import destination
from liszten.instruments import segment_seconds
from liszten.training_data import (
    FIRST_SEED,
    check_round_trip,
    label_notes,
    make_training_song,
)


def test_training_songs_have_other_parts_and_labels_leave_out_bass_and_drums():
    for seed in range(FIRST_SEED, FIRST_SEED + 20):
        song = make_training_song(seed)
        labels = label_notes(song)
        assert any(destination(track) == "Other" for track in song.tracks)
        assert all(program not in range(32, 40) for program in labels)
        assert sum(map(len, labels.values())) == sum(
            len(track.notes)
            for track in song.tracks
            if not track.is_drum and destination(track) != "Bass"
        )


def test_labels_survive_the_round_trip_through_tokens():
    # Two generated songs' labels, including chords, held pads across segment
    # edges, and two tunes at once, come back from the tokenizer unchanged.
    for seed in (FIRST_SEED, FIRST_SEED + 7):
        song = make_training_song(seed)
        end = max(note.end for track in song.tracks for note in track.notes)
        result = check_round_trip(label_notes(song), int(end // segment_seconds()) + 1)
        assert result.expected > 100
        assert result.exact, f"{result.matched} of {result.expected} notes came back"


def test_round_trip_notices_a_note_the_tokenizer_drops():
    # Far more notes than fit in one segment's 1024 tokens: some are lost, and
    # the check must say so rather than pass.
    notes = [pretty_midi.Note(100, 40 + i % 40, i * 0.0025, i * 0.0025 + 0.5) for i in range(800)]
    result = check_round_trip({0: notes}, 2)
    assert not result.exact
