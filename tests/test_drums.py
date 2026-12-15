import numpy as np
import scipy.signal

from liszten.drums import (
    CLOSED_HI_HAT,
    KICK,
    PATTERN_SLOTS,
    SIDE_STICK,
    SNARE,
    middle_on_pattern,
    middle_repeats,
    name_drum_hits,
)

SAMPLE_RATE = 44100
SONG_SECONDS = 8.0
BEAT = 0.5


def drum_sound(rng, kind: str, fade_seconds: float) -> np.ndarray:
    """One made-up drum hit: a low thump, a middle crack, or a high hiss."""
    length = int(0.3 * SAMPLE_RATE)
    t = np.arange(length) / SAMPLE_RATE
    envelope = np.exp(-t / fade_seconds)
    if kind == "low":
        return np.sin(2 * np.pi * 60 * t) * envelope
    band = {"middle": (1000, 4000), "high": (7000, 16000)}[kind]
    filter_sections = scipy.signal.butter(4, band, btype="bandpass", fs=SAMPLE_RATE, output="sos")
    return scipy.signal.sosfilt(filter_sections, rng.standard_normal(length)) * envelope


def make_beat(middle_fade: float) -> tuple[np.ndarray, dict[float, set[int]]]:
    """A beat of kicks, hi-hats, and middle hits (some with a hi-hat), and what plays when."""
    rng = np.random.default_rng(0)
    audio = np.zeros(int(SONG_SECONDS * SAMPLE_RATE))
    middle_note = SIDE_STICK if middle_fade < 0.02 else SNARE
    expected = {}
    for index, hit in enumerate(np.arange(0.25, SONG_SECONDS - 0.5, BEAT)):
        kinds = [["low"], ["high"], ["middle"], ["middle", "high"]][index % 4]
        for kind in kinds:
            fade = {"low": 0.12, "middle": middle_fade, "high": 0.03}[kind]
            sound = drum_sound(rng, kind, fade)
            start = int(hit * SAMPLE_RATE)
            audio[start : start + len(sound)] += sound / np.abs(sound).max()
        notes = {"low": KICK, "middle": middle_note, "high": CLOSED_HI_HAT}
        expected[round(hit, 3)] = {notes[kind] for kind in kinds}
    return audio, expected


def test_each_hit_is_named_by_the_drums_that_play_there():
    audio, expected = make_beat(middle_fade=0.008)
    hits = np.array(sorted(expected))
    named = name_drum_hits(audio, SAMPLE_RATE, hits).notes
    wrong = [(hit, set(notes)) for hit, notes in zip(hits, named) if set(notes) != expected[hit]]
    assert not wrong


def test_a_fast_fading_middle_drum_is_a_rim_click_and_a_ringing_one_a_snare():
    for fade, note in [(0.008, SIDE_STICK), (0.15, SNARE)]:
        audio, expected = make_beat(middle_fade=fade)
        named = name_drum_hits(audio, SAMPLE_RATE, np.array(sorted(expected))).notes
        middle_notes = {n for notes in named for n in notes} - {KICK, CLOSED_HI_HAT}
        assert middle_notes == {note}


def test_no_hits_names_nothing():
    audio, _ = make_beat(middle_fade=0.008)
    assert name_drum_hits(audio, SAMPLE_RATE, np.array([])).notes == []


def test_the_middle_drum_follows_the_bars_pattern_not_one_loud_shake():
    # A 3-2 clave in 16ths over 12 bars (big middle jumps), with a shaker on two
    # gaps of every bar that jumps less but sometimes as much as a weak click.
    clave = [3, 6, 10, 13, 15]
    shaker = [2, 5]
    rng = np.random.default_rng(0)
    slots, jumps, is_clave = [], [], []
    for bar in range(12):
        for place in clave + shaker:
            slots.append(bar * PATTERN_SLOTS + place)
            on_clave = place in clave
            jumps.append(rng.uniform(0.3, 1.0) if on_clave else rng.uniform(0.0, 0.5))
            is_clave.append(on_clave)
    plays = middle_on_pattern(np.array(slots), np.array(jumps))
    assert list(plays) == is_clave


def test_the_pattern_check_handles_no_hits():
    assert middle_on_pattern(np.array([], dtype=int), np.array([])).tolist() == []


def test_a_middle_drum_that_changes_every_bar_does_not_count_as_repeating():
    # The same 16th rarely plays twice in a row, like Sneaky Snitch's snare.
    rng = np.random.default_rng(1)
    slots = np.array(sorted(rng.choice(12 * PATTERN_SLOTS, size=40, replace=False)))
    jumps = rng.uniform(0.3, 1.0, len(slots))
    assert not middle_repeats(jumps, middle_on_pattern(slots, jumps))


def test_a_clave_counts_as_repeating():
    slots = np.array(
        [bar * PATTERN_SLOTS + place for bar in range(12) for place in (3, 6, 10, 13, 15)]
    )
    jumps = np.full(len(slots), 0.8)
    assert middle_repeats(jumps, middle_on_pattern(slots, jumps))


def test_a_low_thump_leaking_into_the_drum_stem_is_not_a_rim_click():
    # Rim clicks on some beats, and on the others a hi-hat over a 450 Hz thump (a
    # bass note leaking into the drum stem): those are hi-hats, not rim clicks.
    rng = np.random.default_rng(0)
    audio = np.zeros(int(SONG_SECONDS * SAMPLE_RATE))
    t = np.arange(int(0.3 * SAMPLE_RATE)) / SAMPLE_RATE
    thump = np.sin(2 * np.pi * 450 * t) * np.exp(-t / 0.08)
    hits = np.arange(0.25, SONG_SECONDS - 0.5, BEAT)
    thumps = set()
    for index, hit in enumerate(hits):
        start = int(hit * SAMPLE_RATE)
        if index % 2:
            thumps.add(round(hit, 3))
            sounds = [thump, drum_sound(rng, "high", 0.03)]
        else:
            sounds = [drum_sound(rng, "middle", 0.008)]
        for sound in sounds:
            audio[start : start + len(sound)] += sound / np.abs(sound).max()
    named = name_drum_hits(audio, SAMPLE_RATE, hits)
    assert named.middle_note == SIDE_STICK
    middle_at = {round(hit, 3) for hit, notes in zip(hits, named.notes) if SIDE_STICK in notes}
    assert middle_at.isdisjoint(thumps)
    assert len(middle_at) == len(hits) - len(thumps)
