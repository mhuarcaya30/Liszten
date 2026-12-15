"""Phrases that repeat vote on their notes.

Bass lines, accompaniment, and drum beats repeat. A note missed or misheard in one copy of a
phrase is usually heard right in the others, so each phrase takes the notes
most of its look-alikes share. Runs after grid snapping, when the song's
first bar starts at time 0 and every note sits on a 16th or a triplet.
"""

from collections import Counter, defaultdict
from collections.abc import Callable, Hashable
from statistics import median

import pretty_midi

# Snapped 16ths (every 3rd slot) and triplets (every 4th) both land on 12ths of a beat.
SLOTS_PER_BEAT = 12
PHRASE_BEATS = 8  # two of FL Studio's bars
# A phrase votes only with at least two look-alikes, so a majority means something.
MIN_REPEATS = 3
# The repeats override what was heard only when two thirds of them agree: a
# heard note goes if at most a third of its look-alikes (itself included) play
# it, and a missing note comes in if at least two thirds do. A real variation,
# such as a kick in some bars and not others, falls between and stays as heard.
# (A plain majority erased the test bench's occasional kicks and fills.) Just
# over a third and just under two thirds, so exactly a third or two thirds count.
DROP_SHARE = 0.34
ADD_SHARE = 0.66
# The share of notes two phrases must have in common to count as repeats. Drum
# beats share their steady hi-hats even when the pattern differs, so drums need
# more in common than pitched parts.
NOTE_LIKENESS = 0.5
DRUM_LIKENESS = 0.75
# A note further than this from a slot (in slots) is off the grid, such as a
# drum roll stroke: it keeps its place and takes no part in the vote.
ON_GRID_SLOTS = 0.05

# What a phrase votes on: a note's slot and pitch, or a drum hit's slot.
NoteKey = Callable[[int, pretty_midi.Note], Hashable]
# Makes the notes for a key a phrase lacks, at a start time, from its look-alikes' notes there.
CopyNotes = Callable[[list[list[pretty_midi.Note]], float], list[pretty_midi.Note]]


def phrase_and_slot(note: pretty_midi.Note, beat_seconds: float) -> tuple[int, int] | None:
    """Which phrase a note starts in and on which slot of it, or None if it's off the grid."""
    slots = note.start / beat_seconds * SLOTS_PER_BEAT
    if abs(slots - round(slots)) > ON_GRID_SLOTS:
        return None
    return divmod(round(slots), SLOTS_PER_BEAT * PHRASE_BEATS)


def likeness(first: set, second: set) -> float:
    """The share of notes two phrases have in common, out of all the notes either plays."""
    return len(first & second) / len(first | second)


def look_alikes(phrases: dict[int, set[Hashable]], min_likeness: float) -> dict[int, list[int]]:
    """Each phrase with enough look-alikes, and the look-alikes (itself included)."""
    groups = {}
    for phrase, keys in phrases.items():
        group = [other for other in phrases if likeness(keys, phrases[other]) >= min_likeness]
        if len(group) >= MIN_REPEATS:
            groups[phrase] = group
    return groups


def voted(phrase: int, group: list[int], phrases: dict[int, set[Hashable]]) -> set[Hashable]:
    """A phrase's keys after its look-alikes vote: what it played, less and plus what they agree on."""
    counts = Counter(key for other in group for key in phrases[other])
    share = {key: count / len(group) for key, count in counts.items()}
    kept = {key for key in phrases[phrase] if share[key] > DROP_SHARE}
    return kept | {key for key in share if key not in phrases[phrase] and share[key] >= ADD_SHARE}


def vote_on_repeats(
    track: pretty_midi.Instrument,
    beat_seconds: float,
    note_key: NoteKey,
    min_likeness: float,
    copy_notes: CopyNotes,
) -> int:
    """Give each phrase the keys its look-alikes agree on; say how many were added or removed."""
    phrase_slots = PHRASE_BEATS * SLOTS_PER_BEAT
    # phrase -> key -> the phrase's notes with that key
    found: dict[int, dict[Hashable, list[pretty_midi.Note]]] = defaultdict(
        lambda: defaultdict(list)
    )
    notes = []
    for note in track.notes:
        place = phrase_and_slot(note, beat_seconds)
        if place is None:
            notes.append(note)
        else:
            phrase, slot = place
            found[phrase][note_key(slot, note)].append(note)
    phrases = {phrase: set(by_key) for phrase, by_key in found.items()}
    groups = look_alikes(phrases, min_likeness)

    changed = 0
    for phrase, by_key in found.items():
        keep = voted(phrase, groups[phrase], phrases) if phrase in groups else phrases[phrase]
        changed += len(keep ^ phrases[phrase])
        for key in keep:
            if key in by_key:
                notes.extend(by_key[key])
                continue
            copies = [found[other][key] for other in groups[phrase] if key in found[other]]
            _, slot = phrase_and_slot(copies[0][0], beat_seconds)
            start = (phrase * phrase_slots + slot) / SLOTS_PER_BEAT * beat_seconds
            notes.extend(copy_notes(copies, start))
    track.notes = sorted(notes, key=lambda note: (note.start, note.pitch))
    return changed


def copy_note(copies: list[list[pretty_midi.Note]], start: float) -> list[pretty_midi.Note]:
    """The note the look-alikes play, as long as they usually hold it."""
    played = [notes[0] for notes in copies]
    length = median(note.end - note.start for note in played)
    return [pretty_midi.Note(played[0].velocity, played[0].pitch, start, start + length)]


def copy_drum_hit(copies: list[list[pretty_midi.Note]], start: float) -> list[pretty_midi.Note]:
    """The drums most of the look-alikes play together at this hit."""
    kits = Counter(tuple(sorted(note.pitch for note in hit)) for hit in copies)
    sample = copies[0][0]
    length = sample.end - sample.start
    return [
        pretty_midi.Note(sample.velocity, pitch, start, start + length)
        for pitch in kits.most_common(1)[0][0]
    ]


def vote_on_notes(track: pretty_midi.Instrument, beat_seconds: float) -> int:
    """Each phrase of a pitched track votes on which pitches play on which 16ths."""
    return vote_on_repeats(
        track, beat_seconds, lambda slot, note: (slot, note.pitch), NOTE_LIKENESS, copy_note
    )


def vote_on_drum_hits(track: pretty_midi.Instrument, beat_seconds: float) -> int:
    """Each drum phrase votes on where hits fall, not which drums play them.

    The same hit is often named differently from one bar to the next (a
    snare heard as a kick), so voting on names would drop real hits. A hit
    a phrase keeps keeps its own drums.
    """
    return vote_on_repeats(
        track, beat_seconds, lambda slot, note: slot, DRUM_LIKENESS, copy_drum_hit
    )
