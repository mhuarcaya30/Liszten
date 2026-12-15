import pretty_midi

from liszten.drums import CLOSED_HI_HAT, KICK, SNARE
from liszten.repeats import PHRASE_BEATS, vote_on_drum_hits, vote_on_notes
from liszten.transcribe import vote_on_repeated_phrases

BEAT = 0.5  # seconds, 120 BPM
PHRASE = PHRASE_BEATS * BEAT
BASS_LINE = [36, 36, 43, 43, 41, 41, 38, 38]  # one note per beat


def note(pitch: int, beat: float, length_beats: float = 1.0) -> pretty_midi.Note:
    return pretty_midi.Note(100, pitch, beat * BEAT, (beat + length_beats) * BEAT)


def bass_phrase(phrase: int) -> list[pretty_midi.Note]:
    return [note(pitch, phrase * PHRASE_BEATS + beat) for beat, pitch in enumerate(BASS_LINE)]


def played(track: pretty_midi.Instrument, phrase: int) -> list[tuple[float, int]]:
    """The (beat in the phrase, pitch) of each note in a phrase."""
    return sorted(
        (round(n.start / BEAT - phrase * PHRASE_BEATS, 3), n.pitch)
        for n in track.notes
        if phrase * PHRASE <= n.start < (phrase + 1) * PHRASE
    )


def test_vote_on_notes_fixes_a_missed_note_and_drops_a_stray_one():
    track = pretty_midi.Instrument(program=33, name="Bass")
    phrases = [bass_phrase(phrase) for phrase in range(4)]
    del phrases[1][3]  # missed in the second phrase
    phrases[2].append(note(50, 2 * PHRASE_BEATS + 4.5, 0.25))  # a stray note in the third
    track.notes = [n for phrase in phrases for n in phrase]

    assert vote_on_notes(track, BEAT) == 2

    expected = [(float(beat), pitch) for beat, pitch in enumerate(BASS_LINE)]
    assert all(played(track, phrase) == expected for phrase in range(4))
    restored = next(n for n in track.notes if n.start == (PHRASE_BEATS + 3) * BEAT)
    assert restored.end - restored.start == BEAT  # as long as its copies


def test_vote_on_notes_keeps_a_fill_and_phrases_without_enough_repeats():
    track = pretty_midi.Instrument(program=33, name="Bass")
    fill = [
        note(pitch, 3 * PHRASE_BEATS + beat / 2, 0.5) for beat, pitch in enumerate(range(40, 56))
    ]
    track.notes = [n for phrase in range(3) for n in bass_phrase(phrase)] + fill
    del track.notes[3]
    # Two copies with a disagreement aren't enough to outvote each other.
    pair = pretty_midi.Instrument(program=33, name="Bass")
    pair.notes = [n for phrase in range(2) for n in bass_phrase(phrase)][1:]

    vote_on_notes(track, BEAT)

    assert played(track, 3) == [(beat / 2, pitch) for beat, pitch in enumerate(range(40, 56))]
    assert vote_on_notes(pair, BEAT) == 0
    assert len(pair.notes) == 15


def drum_phrase(phrase: int) -> list[pretty_midi.Note]:
    """Hi-hat on every 8th, kick on beats 1 and 5, snare on 3 and 7."""
    start = phrase * PHRASE_BEATS
    hits = [note(CLOSED_HI_HAT, start + eighth / 2, 0.2) for eighth in range(16)]
    hits += [note(KICK, start + beat, 0.2) for beat in (0, 4)]
    hits += [note(SNARE, start + beat, 0.2) for beat in (2, 6)]
    return hits


def test_vote_on_drum_hits_restores_a_missed_hit_with_the_usual_drums():
    track = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
    phrases = [drum_phrase(phrase) for phrase in range(4)]
    beat_two = 1 * PHRASE_BEATS + 2
    phrases[1] = [n for n in phrases[1] if n.start != beat_two * BEAT]  # hit missed entirely
    # A snare heard as a kick is still a hit, so it stays as heard.
    renamed = next(n for n in phrases[3] if n.pitch == SNARE)
    renamed.pitch = KICK
    roll_stroke = note(SNARE, 2 * PHRASE_BEATS + 7.0625, 0.05)  # off the grid
    phrases[2].append(roll_stroke)
    track.notes = [n for phrase in phrases for n in phrase]

    assert vote_on_drum_hits(track, BEAT) == 1

    restored = sorted(n.pitch for n in track.notes if n.start == beat_two * BEAT)
    assert restored == sorted([CLOSED_HI_HAT, SNARE])
    assert renamed in track.notes
    assert roll_stroke in track.notes


def test_vote_on_repeated_phrases_leaves_melodies_and_second_bass_alone():
    tracks = []
    for name in ("Piano", "Piano melody", "Second Bass"):
        track = pretty_midi.Instrument(program=0, name=name)
        track.notes = [n for phrase in range(4) for n in bass_phrase(phrase)]
        del track.notes[3]  # each misses the same note in its first phrase
        tracks.append(track)

    vote_on_repeated_phrases(tracks, BEAT, progress=lambda line: None)

    assert [len(track.notes) for track in tracks] == [32, 31, 31]


def test_vote_on_drum_hits_keeps_a_kick_played_in_only_some_phrases():
    track = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
    phrases = [drum_phrase(phrase) for phrase in range(5)]
    for phrase in (0, 2):  # an extra kick in two phrases of five
        phrases[phrase].append(note(KICK, phrase * PHRASE_BEATS + 1.75, 0.2))
    track.notes = [n for phrase in phrases for n in phrase]

    assert vote_on_drum_hits(track, BEAT) == 0

    extra_kicks = [n for n in track.notes if round(n.start / BEAT % PHRASE_BEATS, 3) == 1.75]
    assert len(extra_kicks) == 2
