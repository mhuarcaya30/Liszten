"""Name the drum sound at each hit: kick, snare or rim click, and hi-hat.

Liszten already finds when the drums hit. To find which drums hit, NMF (non-negative
matrix factorization) learns a handful of sounds from the drum stem itself: each one
a fixed spectrum (its fingerprint) with its own loudness over time. Each learned
sound goes into a range by where its spectrum's centre sits: low (kick), middle
(snare or rim click), or high (hi-hats, ride, shakers). A range plays at a hit if
its sounds get much louder there, so one hit can hold several drums, such as a rim
click and a ride together.

Measured 2026-12-06 on Local Forecast (bossa nova percussion), against its answer
key with ride, cabasa, and maracas counted as one high sound: rim click 60%, high
sound 75%; Liszten wrote every hit as a snare before. Ride and cabasa can't be told
apart there (under 1 dB apart in every band, and they sound the same by ear).

Hit by hit, a maracas shake can jump in the middle range about as much as a rim
click, which filled in the gaps of Local Forecast's 3-2 clave. But a drum pattern
repeats: once the tempo is known, middle_on_pattern keeps the middle drum only on
the places in the bar where it jumps in most nearby repeats. Only for songs whose
middle drum does repeat: Sneaky Snitch's snare changes from bar to bar, and the
check cut its real snares (77 to 59%).
"""

from dataclasses import dataclass

import librosa
import numpy as np
from sklearn.decomposition import NMF

KICK = 36  # General MIDI drum notes
SIDE_STICK = 37
SNARE = 38
CLOSED_HI_HAT = 42

LEARNED_SOUNDS = 8  # NMF components; 8 and 12 measured the same, 4 merged everything
MEL_BANDS = 64
HOP = 256  # audio samples per spectrogram frame (about 6 ms at 44.1 kHz)
# A learned sound whose spectrum's centre is below LOW_TOP_HZ is low, above
# HIGH_BOTTOM_HZ is high, and otherwise middle. Measured centres: kicks 35-200 Hz,
# snare pieces 350-3900 Hz, hi-hats and shakers 5100-8100 Hz.
LOW_TOP_HZ = 250
HIGH_BOTTOM_HZ = 5000
# A rim click (a stick on the rim) has no drumhead tone and no snare wires, so
# once a song's middle drum is named a rim click, the middle range narrows to
# RIM_CLICK_BOTTOM_HZ-RIM_CLICK_TOP_HZ. Sounds centred below it are left out: on
# Local Forecast one centred at 476 Hz is a bass thump leaking into the drum stem
# (61 dB jump below 200 Hz on 16th 11 of the clave, where there is no drum), which
# wrote a rim click there in most bars. Sounds above it count as high, which moves
# maracas shakes (centred near 4 kHz) off the rim click. Together: Local Forecast's
# rim click 68.1 to 72.3%. For a snare both cuts hurt (Sneaky Snitch's snare 77.4
# to 76.6% for the low one, 70.9 to 64.1% for the high one), so snares keep the
# full middle range.
RIM_CLICK_BOTTOM_HZ = 600
RIM_CLICK_TOP_HZ = 3500
# A range plays at a hit if it gets louder there by more than this share of its
# typical big jump (the 95th percentile over all hits). 0.15 to 0.5 measured within
# 3 points of each other on Local Forecast's rim click and high sound.
PLAYS_SHARE = 0.25
JUMP_FRAMES_AFTER = 4  # the hit's peak is looked for this many frames after it
JUMP_FRAMES_BEFORE = 3  # and the quiet before it this many frames before
# A rim click dies away fast and a snare's wires ring on. Measured over 1-5 kHz,
# 60 ms after the peak: Local Forecast's rim click drops a median 14.2 dB, Sneaky
# Snitch's snare 4.7 dB. Hit by hit this is noisy (the next hit cuts a fade short
# in a busy beat), so the middle range gets one name per song, from the median.
CLICK_BAND = (1000, 5000)
FADE_SECONDS = 0.06
RIM_CLICK_FADE_DB = 10
# The pattern check compares each 16th of a bar with the same 16th in this many
# bars before and after it. One FL bar is 16 16ths; where Liszten's tempo is half
# the song's (Local Forecast), that bar is two of the song's, a whole 3-2 clave.
# Where the bar starts doesn't matter (shifting it 5 16ths measured the same).
PATTERN_SLOTS = 16
PATTERN_REPEATS_AROUND = 4
# A 16th is on the pattern if its typical middle jump (the median over the nearby
# bars) reaches this share of the bar's biggest. Local Forecast's rim click: 60%
# without the check, 69.5% with it (0.5 and 0.7 measured 68.3 and 66.4).
PATTERN_SLOT_SHARE = 0.6
# A hit on the pattern gets the middle drum if it jumps by at least this share
# of a typical big jump: half the usual bar, since the pattern backs it up.
ON_PATTERN_PLAYS_SHARE = PLAYS_SHARE / 2
# The pattern check is used only if at least this share of the middle range's
# jumps (summed) fall on the pattern. Local Forecast's clave: 65%; Sneaky
# Snitch's snare, which varies from bar to bar: 36%. Two songs, so a rough line.
REPEATING_SHARE = 0.5


@dataclass
class NamedHits:
    """The General MIDI drum notes at each hit, and how much the middle range jumps there."""

    notes: list[list[int]]
    middle_jumps: np.ndarray  # shares of the middle range's typical big jump
    middle_note: int  # SNARE or SIDE_STICK


def learn_sounds(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Each learned sound's loudness per frame (frames x sounds) and its spectrum's centre in Hz."""
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sample_rate, n_fft=2048, hop_length=HOP, n_mels=MEL_BANDS, power=1.0
    )
    nmf = NMF(
        LEARNED_SOUNDS,
        init="nndsvda",  # deterministic start, so every run names the same drums
        beta_loss="kullback-leibler",  # the usual fit for sound spectra
        solver="mu",
        # Real stems settle in 240-350 steps (about 2 s); the limit leaves headroom.
        max_iter=1000,
        random_state=0,
    )
    loudness = nmf.fit_transform(mel.T)
    mel_freqs = librosa.mel_frequencies(n_mels=MEL_BANDS, fmax=sample_rate / 2)
    spectra = nmf.components_
    centres = (spectra * mel_freqs).sum(axis=1) / np.maximum(spectra.sum(axis=1), 1e-12)
    return loudness, centres


def range_jumps(loudness: np.ndarray, in_range: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """How much one range gets louder at each hit, as a share of its typical big jump."""
    if not in_range.any():
        return np.zeros(len(frames))
    total = loudness[:, in_range].sum(axis=1)
    jumps = np.array(
        [
            total[frame : frame + JUMP_FRAMES_AFTER].max(initial=0)
            - total[max(frame - JUMP_FRAMES_BEFORE, 0) : max(frame, 1)].min()
            for frame in frames
        ]
    )
    jumps = np.clip(jumps, 0, None)
    typical = np.percentile(jumps, 95)
    return jumps / typical if typical > 0 else jumps


def middle_drum(audio: np.ndarray, sample_rate: int, frames: np.ndarray) -> int:
    """Rim click or snare, from how fast the middle range's hits die away."""
    spectrum = np.abs(librosa.stft(audio, n_fft=2048, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=2048)
    band = spectrum[(freqs >= CLICK_BAND[0]) & (freqs < CLICK_BAND[1])].sum(axis=0)
    band_db = 10 * np.log10(band + 1e-12)
    fade_frames = round(FADE_SECONDS * sample_rate / HOP)
    fades = []
    for frame in frames:
        peak = frame + int(np.argmax(band_db[frame : frame + JUMP_FRAMES_AFTER + 1]))
        if peak + fade_frames < len(band_db):
            fades.append(band_db[peak] - band_db[peak + fade_frames])
    if not fades:
        return SNARE
    return SIDE_STICK if np.median(fades) >= RIM_CLICK_FADE_DB else SNARE


def ranges_playing(
    loudness: np.ndarray, centres: np.ndarray, frames: np.ndarray, middle: tuple[float, float]
) -> tuple[list[list[str]], dict[str, np.ndarray]]:
    """The ranges playing at each hit, and each range's jumps there.

    middle is the middle range's lowest and highest centre in Hz.
    """
    ranges = {
        "low": centres < LOW_TOP_HZ,
        "middle": (centres >= middle[0]) & (centres <= middle[1]),
        "high": centres > middle[1],
    }
    jumps = {name: range_jumps(loudness, in_range, frames) for name, in_range in ranges.items()}
    playing = []
    for index in range(len(frames)):
        heard = [name for name in ranges if jumps[name][index] > PLAYS_SHARE]
        # Every hit was heard, so it keeps at least the range that jumped most.
        playing.append(heard or [max(ranges, key=lambda name: jumps[name][index])])
    return playing, jumps


def name_drum_hits(audio: np.ndarray, sample_rate: int, hits: np.ndarray) -> NamedHits:
    """The General MIDI drum notes playing at each hit (in seconds); at least one each."""
    if len(hits) == 0:
        return NamedHits([], np.array([]), SNARE)
    loudness, centres = learn_sounds(audio, sample_rate)
    frames = np.clip(np.round(hits * sample_rate / HOP).astype(int), 0, len(loudness) - 1)
    playing, jumps = ranges_playing(loudness, centres, frames, (LOW_TOP_HZ, HIGH_BOTTOM_HZ))
    middle_only = frames[[ranges_heard == ["middle"] for ranges_heard in playing]]
    middle_note = middle_drum(audio, sample_rate, middle_only if len(middle_only) else frames)
    if middle_note == SIDE_STICK:
        playing, jumps = ranges_playing(
            loudness, centres, frames, (RIM_CLICK_BOTTOM_HZ, RIM_CLICK_TOP_HZ)
        )
    notes = {"low": KICK, "middle": middle_note, "high": CLOSED_HI_HAT}
    return NamedHits(
        [[notes[name] for name in ranges_heard] for ranges_heard in playing],
        jumps["middle"],
        middle_note,
    )


def middle_on_pattern(slots: np.ndarray, middle_jumps: np.ndarray) -> np.ndarray:
    """Whether the middle drum plays at each hit, judged against nearby repeats of the bar.

    slots is each hit's 16th, counted from any fixed point; middle_jumps is how much
    the middle range jumps there. A 16th with no hit counts as no jump.
    """
    if len(slots) == 0:
        return np.zeros(0, dtype=bool)
    hit_at = {slot: index for index, slot in enumerate(slots)}
    first_bar, last_bar = slots.min() // PATTERN_SLOTS, slots.max() // PATTERN_SLOTS
    typical_by_bar = {}

    def typical_jumps(bar: int) -> np.ndarray:
        """The median middle jump at each 16th of the bars around this one."""
        if bar not in typical_by_bar:
            bars = range(
                max(bar - PATTERN_REPEATS_AROUND, first_bar),
                min(bar + PATTERN_REPEATS_AROUND, last_bar) + 1,
            )
            jumps = [
                [
                    middle_jumps[hit_at[slot]]
                    if (slot := b * PATTERN_SLOTS + place) in hit_at
                    else 0
                    for b in bars
                ]
                for place in range(PATTERN_SLOTS)
            ]
            typical_by_bar[bar] = np.median(jumps, axis=1)
        return typical_by_bar[bar]

    plays = np.zeros(len(slots), dtype=bool)
    for index, slot in enumerate(slots):
        bar, place = divmod(int(slot), PATTERN_SLOTS)
        typical = typical_jumps(bar)
        on_pattern = (
            typical[place] > PLAYS_SHARE and typical[place] >= PATTERN_SLOT_SHARE * typical.max()
        )
        plays[index] = on_pattern and middle_jumps[index] > ON_PATTERN_PLAYS_SHARE
    return plays


def middle_repeats(middle_jumps: np.ndarray, plays: np.ndarray) -> bool:
    """Whether the middle drum mostly keeps to its pattern, so middle_on_pattern can be trusted."""
    total = middle_jumps.sum()
    return total > 0 and middle_jumps[plays].sum() / total >= REPEATING_SHARE
