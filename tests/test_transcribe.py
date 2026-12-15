import itertools
import subprocess
import sys

import librosa
import numpy as np
import pretty_midi
import pytest
import soundfile as sf

from liszten.drums import CLOSED_HI_HAT, KICK, SIDE_STICK, SNARE
from liszten.errors import SongProblem
from liszten.report import find_ghost_notes
from liszten.transcribe import (
    BeatGrid,
    DrumHits,
    StemLoudness,
    TrackPlan,
    add_low_piano_bass,
    detect_drum_hits,
    find_grid,
    fix_melody_outliers,
    fold_in_piano,
    follow_middle_pattern,
    give_back_lonely,
    give_back_off_side,
    heard_tracks,
    line_up_bars,
    load_song,
    lock_bass_to_drums,
    measure_loudness,
    merge_ghost_notes,
    merge_puzzle_pieces,
    pull_out_melody,
    remove_bleed,
    remove_drum_bleed,
    remove_octave_ghosts,
    snap_to_grid,
    stereo_spectrum,
    transcribe_stem,
)

SAMPLE_RATE = 44100


def test_transcribe_stem_finds_the_notes_played(tmp_path, capsys):
    # Two seconds: A4 (MIDI 69) for one second, then C5 (MIDI 72).
    times = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    audio = np.concatenate([np.sin(2 * np.pi * 440 * times), np.sin(2 * np.pi * 523.25 * times)])
    path = tmp_path / "tones.wav"
    sf.write(path, 0.3 * audio, SAMPLE_RATE)

    track = transcribe_stem(path, TrackPlan("Bass", 33, ["bass"]))
    assert (track.name, track.program) == ("Bass", 33)
    assert sorted({note.pitch for note in track.notes}) == [69, 72]
    assert track.pitch_bends == []
    # Basic Pitch's own printing stays out of the terminal.
    assert capsys.readouterr().out == ""


def test_detect_drum_hits_marks_each_hit(tmp_path):
    # Short bursts of noise, like drum hits, every half second.
    audio = np.zeros(2 * SAMPLE_RATE)
    rng = np.random.default_rng(0)
    hit_times = [0.25, 0.75, 1.25, 1.75]
    for hit in hit_times:
        start = int(hit * SAMPLE_RATE)
        audio[start : start + 2000] = rng.uniform(-0.8, 0.8, 2000) * np.linspace(1, 0, 2000)
    path = tmp_path / "drums.wav"
    sf.write(path, audio, SAMPLE_RATE)

    found = detect_drum_hits(path)
    drums, rolls = found.track, found.rolls
    assert drums.is_drum
    assert {note.pitch for note in drums.notes} <= {KICK, SIDE_STICK, SNARE, CLOSED_HI_HAT}
    # Several drums can play at one hit; each hit is found once.
    hits = sorted({note.start for note in drums.notes})
    assert hits == pytest.approx(hit_times, abs=0.02)
    assert rolls == []


def test_detect_drum_hits_keeps_a_busy_beat_on_time(tmp_path):
    # Hits every 8th note at 164 BPM, each ringing into the next, over quiet
    # noise, like Local Forecast's kit. Moving each hit back to the quietest
    # point before it put some 39 ms early.
    rng = np.random.default_rng(0)
    gap = 60 / 164 / 2
    hit_times = 0.3 + np.arange(16) * gap
    audio = 0.02 * rng.standard_normal(4 * SAMPLE_RATE)
    for hit in hit_times:
        start, length = int(hit * SAMPLE_RATE), int(gap * SAMPLE_RATE)
        tail = np.exp(-np.arange(length) / (0.06 * SAMPLE_RATE))
        audio[start : start + length] += rng.uniform(-0.8, 0.8, length) * tail
    path = tmp_path / "drums.wav"
    sf.write(path, np.clip(audio, -1, 1), SAMPLE_RATE)

    drums = detect_drum_hits(path).track
    found = np.array([note.start for note in drums.notes])
    errors = [found[np.argmin(np.abs(found - hit))] - hit for hit in hit_times]
    assert errors == pytest.approx(np.zeros(len(hit_times)), abs=0.015)


def test_detect_drum_hits_fills_a_roll_with_even_strokes(tmp_path):
    # Hits on every beat at 87 BPM, then a one-beat roll of 64th notes (43 ms
    # apart) that rings on without fading, like Sneaky Snitch's snare rolls.
    beat = 60 / 87
    audio = np.zeros(6 * SAMPLE_RATE)
    rng = np.random.default_rng(0)
    for index in range(6):
        start = int((0.25 + index * beat) * SAMPLE_RATE)
        audio[start : start + 4000] += rng.uniform(-0.8, 0.8, 4000) * np.linspace(1, 0, 4000) ** 3
    roll_start = 0.25 + 6 * beat
    strokes = roll_start + np.arange(16) * beat / 16
    for stroke in strokes:
        start = int(stroke * SAMPLE_RATE)
        audio[start : start + 4000] += rng.uniform(-0.5, 0.5, 4000) * np.linspace(1, 0.2, 4000)
    path = tmp_path / "drums.wav"
    sf.write(path, np.clip(audio, -1, 1), SAMPLE_RATE)

    found = detect_drum_hits(path)
    drums, rolls = found.track, found.rolls
    hits = np.unique([note.start for note in drums.notes])
    assert len(rolls) == 1
    in_roll = hits[hits > roll_start - 0.05]
    assert len(in_roll) == pytest.approx(len(strokes), abs=2)
    assert np.diff(in_roll) == pytest.approx(beat / 16, abs=0.005)
    assert len(hits[hits < roll_start - 0.05]) == 6


def test_remove_bleed_drops_notes_where_the_stem_is_nearly_silent(tmp_path):
    # Two seconds of a loud tone, then two seconds of a faint trace 45 dB
    # quieter, like another instrument leaking into this stem.
    times = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
    tone = 0.5 * np.sin(2 * np.pi * 220 * times)
    path = tmp_path / "stem.wav"
    sf.write(path, np.concatenate([tone, tone * 10 ** (-45 / 20)]), SAMPLE_RATE)

    track = pretty_midi.Instrument(program=33)
    track.notes = [
        pretty_midi.Note(100, 57, start, start + 0.4) for start in [0.0, 1.0, 2.5, 3.0, 3.95]
    ]
    remove_bleed(track, measure_loudness(path))
    # 3.95 seconds also checks a note at the very end of the audio.
    assert [note.start for note in track.notes] == [0.0, 1.0]


def test_remove_drum_bleed_drops_quiet_notes_on_drum_hits():
    # A steady bass stem at -10 dB, with a dip to -30 dB around 2 seconds,
    # where a snare roll leaks through.
    curve = np.full(1000, -10.0)
    hop_seconds = 512 / SAMPLE_RATE
    curve[int(1.9 / hop_seconds) : int(2.2 / hop_seconds)] = -30.0
    loudness = StemLoudness(curve, SAMPLE_RATE)

    track = pretty_midi.Instrument(program=33)
    track.notes = [
        pretty_midi.Note(100, 40, 1.0, 1.4),  # loud, on a drum hit: a real note
        pretty_midi.Note(60, 33, 2.0, 2.1),  # quiet, on a drum hit: bleed
        pretty_midi.Note(60, 33, 2.12, 2.18),  # quiet, between hits: kept
    ]
    remove_drum_bleed(track, loudness, drum_hits=np.array([1.0, 2.01, 2.3]))
    assert [note.start for note in track.notes] == [1.0, 2.12]


def test_remove_octave_ghosts_keeps_the_louder_low_note():
    track = pretty_midi.Instrument(program=33)
    track.notes = [
        pretty_midi.Note(80, 33, 1.0, 1.5),  # A1
        pretty_midi.Note(45, 45, 1.02, 1.3),  # A2, its quieter overtone: dropped
        pretty_midi.Note(80, 45, 2.0, 2.5),  # A2 played on its own: kept
        pretty_midi.Note(90, 43, 3.0, 3.5),  # G2, louder than the G1 below it,
        pretty_midi.Note(70, 31, 3.0, 3.5),  # so not an overtone: both kept
    ]
    remove_octave_ghosts(track)
    assert [(note.start, note.pitch) for note in track.notes] == [
        (1.0, 33),
        (2.0, 45),
        (3.0, 43),
        (3.0, 31),
    ]


def test_heard_tracks_leaves_out_a_stem_with_no_instrument():
    def steady(decibels: float) -> StemLoudness:
        return StemLoudness(np.full(1000, decibels), SAMPLE_RATE)

    loudness = {
        "Bass": steady(-15.0),
        "Drums": steady(-35.0),  # quiet but real, 20 dB below the loudest
        "Piano": steady(-78.0),  # only leftovers, 63 dB below the loudest
    }
    assert heard_tracks(loudness) == {"Bass", "Drums"}


def jittered(times: np.ndarray, seed: int, spread: float = 0.008) -> np.ndarray:
    """Times heard a few ms early or late, as the models hear them."""
    return times + np.random.default_rng(seed).normal(0, spread, len(times))


def test_find_grid_recovers_the_tempo_and_first_beat():
    # A minute at 87 BPM starting 0.3 s in: notes on beats and 8ths, heard a
    # little early or late, like Basic Pitch's, and beat_this's beats.
    beat = 60 / 87
    beat_times = 0.3 + np.arange(85) * beat
    onsets = jittered(np.sort(np.concatenate([beat_times, beat_times + beat / 2])), 0, 0.012)

    grid = find_grid(onsets, jittered(beat_times, 1))
    assert grid.bpm == pytest.approx(87, abs=0.05)
    assert grid.offset == pytest.approx(0.3, abs=0.01)


def test_find_grid_keeps_a_fast_tempo_its_notes_could_halve():
    # Metal at 170 BPM: kicks in 16ths and bass in 8ths. Every 8th also sits on
    # a 16th line at 85, which is where Liszten used to land.
    sixteenths = np.arange(0, 30, 60 / 170 / 4)
    onsets = jittered(sixteenths[np.random.default_rng(2).random(len(sixteenths)) < 0.6], 3)
    beats = jittered(np.arange(0, 30, 60 / 170), 4)

    assert find_grid(onsets, beats).bpm == pytest.approx(170, rel=0.01)


def test_find_grid_holds_with_few_notes():
    # Orchestral music, nearly all on the Other stem: only 20 notes reach the
    # tempo fit, so beat_this's beats carry it (it once landed on double, 152).
    beats = jittered(np.arange(0, 50, 60 / 76), 5)
    onsets = jittered(np.sort(np.random.default_rng(6).choice(beats, 20, replace=False)), 7)

    assert find_grid(onsets, beats).bpm == pytest.approx(76, rel=0.01)


def test_find_grid_needs_a_beat():
    assert find_grid(np.array([0.5, 1.0]), np.array([0.5])) is None


def test_line_up_bars_puts_the_bar_starts_on_fl_bar_lines():
    # As in Local Forecast: 82 BPM, each song bar two beats long, and the
    # grid's lines placed two 16ths off, so every bar starts halfway between
    # two beat lines. One bar start is heard a 16th early.
    grid = BeatGrid(beat_seconds=60 / 82, offset=0.024)
    slot = grid.beat_seconds / 4
    bar_starts = 0.024 + 2 * slot + np.arange(20) * 2 * grid.beat_seconds
    bar_starts[5] -= slot

    lined_up = line_up_bars(grid, bar_starts)

    assert lined_up.beat_seconds == grid.beat_seconds
    # In FL beats from the file start: the first bar start lands on a bar
    # line (beat 0, 4, 8, ...), so every bar starts on an even beat.
    fl_beats = (bar_starts - lined_up.offset) / grid.beat_seconds
    assert fl_beats[0] == pytest.approx(round(fl_beats[0] / 4) * 4)
    on_even_beats = np.isclose(fl_beats / 2, np.round(fl_beats / 2))
    assert np.sum(on_even_beats) == 19
    # Notes move later (by less than a bar), never more than half a beat earlier.
    assert -4 * grid.beat_seconds < lined_up.offset <= grid.beat_seconds / 2


def test_line_up_bars_keeps_the_grid_when_bars_already_start_on_bar_lines():
    grid = BeatGrid(beat_seconds=60 / 90, offset=-0.01)
    on_bar_lines = -0.01 + np.arange(10) * 4 * grid.beat_seconds + 0.02
    assert line_up_bars(grid, on_bar_lines).offset == pytest.approx(-0.01)
    # Too few bar starts to go by: left alone.
    assert line_up_bars(grid, np.array([0.3, 3.0])) == grid


def test_line_up_bars_only_lines_up_beats_when_it_hears_a_bar_on_every_beat():
    # As on the bench's duet: a "bar start" on every beat, a 16th late, so
    # it can't tell which beat starts a bar. Beats go on FL's beat lines,
    # with notes moved by under half a beat, not up to a bar.
    grid = BeatGrid(beat_seconds=60 / 84, offset=0.0)
    slot = grid.beat_seconds / 4
    every_beat = slot + np.arange(40) * grid.beat_seconds
    assert line_up_bars(grid, every_beat).offset == pytest.approx(slot)


def test_snap_to_grid_keeps_a_late_chord_on_its_16th():
    # A three-note chord on the second 16th, heard late at 0.3 of a beat:
    # nearer the triplet line (0.33), but one chord can't make a triplet.
    grid = BeatGrid(beat_seconds=60 / 82, offset=0.0)
    track = pretty_midi.Instrument(program=0)
    start = 0.3 * grid.beat_seconds
    track.notes = [pretty_midi.Note(100, pitch, start, start + 0.2) for pitch in (60, 64, 67)]

    snap_to_grid(track, grid)

    assert [note.start for note in track.notes] == pytest.approx([grid.beat_seconds / 4] * 3)


def test_snap_to_grid_moves_notes_onto_16ths_and_triplets():
    # One beat of 16th notes, then one beat of eighth-note triplets, each
    # heard up to 30 ms off, with the song's first beat 0.1 s into the file.
    grid = BeatGrid(beat_seconds=0.6, offset=0.1)
    heard = [0.1 + 0.02, 0.25 - 0.01, 0.4 + 0.03, 0.55, 0.7 - 0.02, 0.9 + 0.025, 1.1 - 0.015]
    track = pretty_midi.Instrument(program=0)
    track.notes = [pretty_midi.Note(100, 60, start, start + 0.13) for start in heard]

    snap_to_grid(track, grid)
    # Moved 0.1 s earlier, so the first beat is at the start of the file.
    assert [note.start for note in track.notes] == pytest.approx(
        [0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0]
    )
    assert [note.end - note.start for note in track.notes] == pytest.approx([0.15] * 4 + [0.2] * 3)


def test_snap_to_grid_keeps_drum_roll_spacing():
    grid = BeatGrid(beat_seconds=0.6, offset=0.1)
    strokes = 0.73 + np.arange(8) * 0.6 / 16
    track = pretty_midi.Instrument(program=0, is_drum=True)
    track.notes = [pretty_midi.Note(100, 38, start, start + 0.1) for start in [0.12, *strokes]]

    snap_to_grid(track, grid, rolls=[(strokes[0], strokes[-1])])
    starts = np.array([note.start for note in track.notes])
    assert starts[0] == pytest.approx(0)
    assert starts[1:] == pytest.approx(strokes - 0.1)


def chopped_track() -> pretty_midi.Instrument:
    """At 100 BPM (16th = 0.15 s): a C held for a beat but chopped into
    16ths, then two Ds a 16th apart with a rest between them, then an E
    played as a separate 16th right after a G."""
    track = pretty_midi.Instrument(program=48, name="Other")
    track.notes = [
        pretty_midi.Note(90, 60, 0.0, 0.15),
        pretty_midi.Note(80, 60, 0.15, 0.3),  # ghost
        pretty_midi.Note(80, 60, 0.3, 0.45),  # ghost
        pretty_midi.Note(80, 60, 0.45, 0.6),  # ghost
        pretty_midi.Note(90, 62, 0.6, 0.7),
        pretty_midi.Note(90, 62, 0.75, 0.9),  # a rest before it: played again
        pretty_midi.Note(90, 67, 0.9, 1.05),
        pretty_midi.Note(90, 64, 1.05, 1.2),  # a new pitch: not a repeat
    ]
    return track


def test_find_ghost_notes_flags_rapid_same_pitch_repeats():
    ghosts = find_ghost_notes(chopped_track(), sixteenth=0.15)
    assert [(note.pitch, note.start) for note in ghosts] == [(60, 0.15), (60, 0.3), (60, 0.45)]


def test_merge_ghost_notes_joins_a_chopped_held_note():
    track = chopped_track()
    merge_ghost_notes(track, sixteenth=0.15)
    assert [(note.pitch, note.start, note.end) for note in track.notes] == [
        (60, 0.0, 0.6),
        (62, 0.6, 0.7),
        (62, 0.75, 0.9),
        (67, 0.9, 1.05),
        (64, 1.05, 1.2),
    ]
    assert find_ghost_notes(track, sixteenth=0.15) == []


def make_track(name: str, starts: list[float], pitch: int = 60) -> pretty_midi.Instrument:
    track = pretty_midi.Instrument(program=0, name=name)
    track.notes = [pretty_midi.Note(100, pitch, start, start + 0.2) for start in starts]
    return track


def test_merge_puzzle_pieces_joins_a_part_split_note_by_note():
    # One line of eighth notes over 8 seconds, every other note heard as a
    # different instrument, next to a part playing on the same beats.
    lead = make_track("Lead 1 (square)", [i * 0.5 for i in range(16)])
    sax = make_track("Soprano Sax", [i * 0.5 + 0.25 for i in range(15)])
    strings = make_track("String Ensemble 1", [i * 0.5 for i in range(16)], pitch=48)

    merged = merge_puzzle_pieces([lead, sax, strings], progress=lambda line: None)

    assert [track.name for track in merged] == ["Lead 1 (square)", "String Ensemble 1"]
    assert len(merged[0].notes) == 31
    assert [note.start for note in merged[0].notes] == sorted(
        note.start for note in merged[0].notes
    )


def test_lock_bass_to_drums_moves_a_late_bass_note_onto_its_drum_hit():
    # 87 BPM: a 16th is 172.5 ms. Drum hits on 16ths 0, 4, and 8.
    grid = BeatGrid(beat_seconds=0.69, offset=0.0)
    slot = 0.1725
    drums = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
    drums.notes = [pretty_midi.Note(100, 38, i * slot, i * slot + 0.1) for i in (0, 4, 8, 10)]
    # Each bass note as snapped, and when it was heard before snapping.
    late = pretty_midi.Note(100, 40, 1 * slot, 2 * slot)  # heard 90 ms after hit 0
    later = pretty_midi.Note(100, 43, 5 * slot, 6 * slot)  # heard 120 ms after hit 4
    on_hit = pretty_midi.Note(100, 45, 8 * slot, 9 * slot)  # its own 16th has a hit
    triplet = pretty_midi.Note(100, 47, (10 + 2 / 3) * slot, 12 * slot)  # a real triplet
    bass = pretty_midi.Instrument(program=33, name="Bass")
    bass.notes = [late, later, on_hit, triplet]
    heard = {
        id(late): 0.09,
        id(later): 4 * slot + 0.12,
        id(on_hit): 8 * slot + 0.01,
        id(triplet): (10 + 2 / 3) * slot,
    }

    moved = lock_bass_to_drums(bass, drums, grid, heard)

    assert moved == 1
    assert late.start == pytest.approx(0.0)
    assert late.end - late.start == pytest.approx(slot)  # keeps its length
    assert later.start == pytest.approx(5 * slot)  # 0.7 of a 16th late: a real offbeat
    assert on_hit.start == pytest.approx(8 * slot)
    assert triplet.start == pytest.approx((10 + 2 / 3) * slot)


def test_pull_out_melody_moves_the_top_line_off_the_chords():
    # A tune in quarter notes over held three-note chords, all on one track as
    # YourMT3+ writes it. A tune note starts a few ms after its chord, and one
    # tune note is held into the next.
    tune = [(0.0, 76, 0.5), (0.52, 79, 1.5), (1.0, 77, 1.5), (1.5, 74, 2.0)]
    chords = [(start, pitch, start + 1.0) for start in (0.01, 1.01) for pitch in (60, 64, 67)]
    strings = pretty_midi.Instrument(program=48, name="String Ensemble 1")
    strings.notes = [pretty_midi.Note(100, p, s, e) for s, p, e in tune + chords]
    sax = make_track("Soprano Sax", [0.0, 1.0])

    tracks = pull_out_melody([sax, strings], progress=lambda line: None)

    assert [track.name for track in tracks] == [
        "Soprano Sax",
        "String Ensemble 1 melody",
        "String Ensemble 1",
    ]
    melody, rest = tracks[1], tracks[2]
    assert melody.program == 48
    assert [note.pitch for note in melody.notes] == [76, 79, 77, 74]
    assert sorted(note.pitch for note in rest.notes) == [60, 60, 64, 64, 67, 67]
    # One note at a time: the held 79 stops where 77 starts.
    assert all(a.end <= b.start for a, b in itertools.pairwise(melody.notes))


def test_pull_out_melody_leaves_a_nearly_single_line_alone():
    # Eight notes one at a time, with one stray note under the first: no
    # accompaniment to pull a melody off.
    line = make_track("Flute", [i * 0.5 for i in range(8)], pitch=72)
    line.notes.append(pretty_midi.Note(100, 60, 0.0, 0.2))

    tracks = pull_out_melody([line], progress=lambda line: None)

    assert tracks == [line]
    assert len(line.notes) == 9


def test_give_back_lonely_returns_chord_tops_heard_while_the_tune_rests():
    # Half a second per beat. A tune in eighth notes for two bars, a four-beat
    # rest holding one chord top (with a second note of the same chord a few
    # ms later), then the tune again in quarter notes, a beat apart.
    beat = 0.5
    tune = [i * beat / 2 for i in range(16)] + [12 * beat + i * beat for i in range(4)]
    melody = [pretty_midi.Note(100, 72, start, start + 0.2) for start in tune]
    chord_top = pretty_midi.Note(100, 67, 10 * beat, 10 * beat + 0.4)
    same_chord = pretty_midi.Note(100, 64, 10 * beat + 0.02, 10 * beat + 0.4)
    melody = sorted([*melody, chord_top, same_chord], key=lambda note: note.start)

    kept, lonely = give_back_lonely(melody, beat)

    assert lonely == [chord_top, same_chord]
    assert len(kept) == len(tune)


def test_fix_melody_outliers_drops_octave_errors_and_gives_back_bass_notes():
    # A melody stepping around C5 (72), with one note an octave too high and
    # one bass note heard on top of a gap in the chords.
    pitches = [72, 74, 76, 74, 88, 72, 71, 72, 57, 74, 76]
    melody = [
        pretty_midi.Note(100, pitch, i * 0.5, i * 0.5 + 0.4) for i, pitch in enumerate(pitches)
    ]
    octave_high, bass = melody[4], melody[8]

    kept, given_back = fix_melody_outliers(melody)

    assert given_back == [bass]
    assert octave_high in kept and octave_high.pitch == 76
    assert [note.pitch for note in kept] == [72, 74, 76, 74, 76, 72, 71, 72, 74, 76]


def write_panned_notes(path, notes, gains):
    """A stereo stem with each note as a tone at its pitch, at its (left, right) gains."""
    audio = np.zeros((2, int(SAMPLE_RATE * (max(note.end for note in notes) + 0.5))))
    for note, (left, right) in zip(notes, gains):
        start, end = int(note.start * SAMPLE_RATE), int(note.end * SAMPLE_RATE)
        times = np.arange(end - start) / SAMPLE_RATE
        tone = 0.2 * np.sin(2 * np.pi * librosa.midi_to_hz(note.pitch) * times)
        audio[0, start:end] += left * tone
        audio[1, start:end] += right * tone
    sf.write(path, audio.T, SAMPLE_RATE)


def test_give_back_off_side_returns_notes_sitting_apart_from_a_panned_melody(tmp_path):
    # A tune panned left, with two notes of a centred part picked up into it.
    pitches = [72, 74, 76, 77, 79, 77, 76, 74, 72, 71]
    melody = [
        pretty_midi.Note(100, pitch, i * 0.4, i * 0.4 + 0.35) for i, pitch in enumerate(pitches)
    ]
    gains = [(0.9, 0.3)] * len(melody)
    gains[3] = gains[7] = (0.6, 0.6)
    path = tmp_path / "other.wav"
    write_panned_notes(path, melody, gains)

    kept, given_back = give_back_off_side(melody, [], stereo_spectrum(path))

    assert given_back == [melody[3], melody[7]]
    assert len(kept) == 8


def test_give_back_off_side_leaves_a_centred_melody_whole(tmp_path):
    # The same tune in the centre, with two notes a little off to the right:
    # a centred melody has no side to tell other parts apart by.
    pitches = [72, 74, 76, 77, 79, 77, 76, 74, 72, 71]
    melody = [
        pretty_midi.Note(100, pitch, i * 0.4, i * 0.4 + 0.35) for i, pitch in enumerate(pitches)
    ]
    gains = [(0.6, 0.6)] * len(melody)
    gains[3] = gains[7] = (0.4, 0.8)
    path = tmp_path / "other.wav"
    write_panned_notes(path, melody, gains)

    kept, given_back = give_back_off_side(melody, [], stereo_spectrum(path))

    assert given_back == []
    assert kept == melody


def test_stereo_spectrum_is_none_for_a_mono_stem(tmp_path):
    path = tmp_path / "mono.wav"
    sf.write(path, np.zeros(SAMPLE_RATE), SAMPLE_RATE)
    assert stereo_spectrum(path) is None


def test_merge_puzzle_pieces_keeps_parts_in_different_sections_apart():
    intro = make_track("Acoustic Grand Piano", [i * 0.5 for i in range(16)])
    verse = make_track("Trumpet", [10 + i * 0.5 + 0.25 for i in range(16)])

    merged = merge_puzzle_pieces([intro, verse], progress=lambda line: None)

    assert len(merged) == 2


def test_fold_in_piano_joins_the_same_piano_and_leaves_out_a_made_up_one():
    # Demucs split the piano: Other holds most of it, the Piano stem a few
    # notes of its own plus one note Other also has, and an octave mistake.
    piano = make_track("Piano", [2.0, 3.0])
    piano.notes.append(pretty_midi.Note(100, 72, 0.0, 0.2))  # octave above Other's first note
    piano.notes.append(pretty_midi.Note(100, 60, 0.51, 0.7))  # Other has this one too
    same_piano = make_track("Acoustic Grand Piano", [0.0, 0.5, 1.0, 1.5])
    made_up = make_track("Electric Grand Piano", [10.0, 11.0])
    made_up.program = 2
    # A second piano name from Other, sharing a note with the Piano track:
    # left out, so its octave mistake isn't added.
    smaller_piano = make_track("Bright Acoustic Piano", [2.0])
    smaller_piano.program = 1
    smaller_piano.notes.append(pretty_midi.Note(100, 72, 2.5, 2.7))
    strings = make_track("String Ensemble 1", [0.0, 1.0], pitch=48)
    strings.program = 48

    left = fold_in_piano(
        piano, [same_piano, made_up, smaller_piano, strings], progress=lambda line: None
    )

    assert left == [strings]
    assert [note.start for note in piano.notes] == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    assert all(note.pitch == 60 for note in piano.notes)


def test_fold_in_piano_leaves_out_other_pianos_when_no_piano_was_heard():
    made_up = make_track("Acoustic Grand Piano", [0.0, 0.5])
    clarinet = make_track("Soprano Sax", [0.0, 1.0])
    clarinet.program = 64

    assert fold_in_piano(None, [made_up, clarinet], progress=lambda line: None) == [clarinet]


def test_add_low_piano_bass_gives_a_bass_heard_as_piano_its_own_track():
    # Demucs's piano stem holds piano chords around middle C with a bass line on
    # every beat under them, as when it hears a soft bass guitar as piano.
    demucs_piano = make_track("Second Bass", [i * 0.5 for i in range(16)], pitch=64)
    demucs_piano.notes += [pretty_midi.Note(100, 36, i * 0.5, i * 0.5 + 0.4) for i in range(16)]
    piano = make_track("Piano", [i * 0.5 for i in range(16)], pitch=64)
    drums = make_track("Drums", [0.0, 0.5])

    tracks = add_low_piano_bass([piano, drums], demucs_piano, 0.5, progress=lambda line: None)

    assert [track.name for track in tracks] == ["Piano", "Second Bass", "Drums"]
    assert {note.pitch for note in tracks[1].notes} == {36}
    assert len(tracks[1].notes) == 16
    assert tracks[1].program == 32
    assert len(piano.notes) == 16  # the Piano track is left as it was


def test_add_low_piano_bass_keeps_a_walking_bass_on_every_beat():
    # A walking bass, one note per beat at 132.12 BPM, snapped to the grid
    # as snap_to_grid does: rounding puts the gaps a hair over one beat.
    beat_seconds = 60 / 132.12
    demucs_piano = make_track("Second Bass", [i * beat_seconds for i in range(32)], pitch=64)
    demucs_piano.notes += [
        pretty_midi.Note(100, 40, start, start + 0.4)
        for start in (np.round(i * 4) / 4 * beat_seconds for i in range(32))
    ]
    piano = make_track("Piano", [0.0], pitch=64)

    tracks = add_low_piano_bass([piano], demucs_piano, beat_seconds, progress=lambda line: None)

    assert [track.name for track in tracks] == ["Piano", "Second Bass"]


def test_add_low_piano_bass_leaves_out_a_few_low_notes():
    # One low note in 30 is a stray, not a part of its own.
    demucs_piano = make_track("Second Bass", [i * 0.25 for i in range(29)], pitch=64)
    demucs_piano.notes.append(pretty_midi.Note(100, 40, 8.0, 8.4))
    piano = make_track("Piano", [0.0], pitch=64)

    tracks = add_low_piano_bass([piano], demucs_piano, 0.5, progress=lambda line: None)

    assert tracks == [piano]


def test_add_low_piano_bass_leaves_out_a_left_hand_that_reaches_down_now_and_then():
    # A low note every two beats under the piano's chords: a left hand, not a bass line.
    demucs_piano = make_track("Second Bass", [i * 0.25 for i in range(32)], pitch=64)
    demucs_piano.notes += [pretty_midi.Note(100, 40, i * 1.0, i * 1.0 + 0.8) for i in range(8)]
    piano = make_track("Piano", [0.0], pitch=64)

    tracks = add_low_piano_bass([piano], demucs_piano, 0.5, progress=lambda line: None)

    assert tracks == [piano]


def test_follow_middle_pattern_keeps_the_clave_and_every_hit():
    # 16ths 0.125 s apart (120 BPM). A rim click on 16th 3 of every bar is
    # strong; one on 16th 2 is a shaker heard as a rim click; one hit on 16th 3
    # was heard only as a hi-hat but jumps enough in the middle to be the clave.
    grid = BeatGrid(beat_seconds=0.5, offset=0.0)
    sixteenth = 0.125
    notes, jumps = [], {}
    for bar in range(10):
        clave = (bar * 16 + 3) * sixteenth
        shake = (bar * 16 + 2) * sixteenth
        notes.append(
            pretty_midi.Note(100, CLOSED_HI_HAT if bar == 4 else SIDE_STICK, clave, clave + 0.1)
        )
        notes.append(pretty_midi.Note(100, SIDE_STICK, shake, shake + 0.1))
        jumps[clave], jumps[shake] = (0.2 if bar == 4 else 0.9), 0.3
    track = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
    track.notes = notes
    drums = DrumHits(track, [], jumps, SIDE_STICK)

    follow_middle_pattern(drums, grid)

    rim = {round(note.start / sixteenth) % 16 for note in track.notes if note.pitch == SIDE_STICK}
    assert rim == {3}
    assert len([n for n in track.notes if n.pitch == SIDE_STICK]) == 10
    # Every hit still sounds: the shakes stay as hi-hats.
    assert {note.start for note in track.notes} == set(jumps)


def test_silent_song_is_turned_down(tmp_path):
    song = tmp_path / "silence.wav"
    sf.write(song, np.zeros((SAMPLE_RATE * 10, 2)), SAMPLE_RATE)
    with pytest.raises(SongProblem, match="No music heard in silence.wav"):
        load_song(song, SAMPLE_RATE)


def test_file_that_isnt_audio_is_turned_down_by_name(tmp_path, capfd):
    song = tmp_path / "notes.mp3"
    song.write_text("hello")
    with pytest.raises(
        SongProblem, match="notes.mp3 isn't audio Liszten can read. Drop a valid WAV"
    ):
        load_song(song, SAMPLE_RATE)
    # The decoders' own complaints stay out of the terminal: the message says it all.
    assert capfd.readouterr().err == ""


def test_quiet_real_song_still_loads(tmp_path):
    song = tmp_path / "quiet.wav"
    seconds = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    sf.write(song, 0.01 * np.sin(2 * np.pi * 440 * seconds), SAMPLE_RATE)  # 40 dB down
    assert load_song(song, SAMPLE_RATE).shape == (SAMPLE_RATE,)


def test_loading_the_models_prints_nothing():
    # A fresh Python, since this one already loaded the models with pytest's
    # own warning filters in place.
    loading = subprocess.run(
        [sys.executable, "-c", "import liszten.transcribe"],
        capture_output=True,
        text=True,
        check=False,  # the exit code is checked below, after the output
    )
    assert loading.returncode == 0
    assert loading.stdout == ""
    assert loading.stderr == ""
