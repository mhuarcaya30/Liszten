# Local Forecast - Elevator

Kevin MacLeod's "Local Forecast - Elevator": a real recording, added 2026-11-30 because its feel and syncopation differ from challenge and Sneaky Snitch. 164 BPM, 4/4, about 3 minutes. Audio: `Local Forecast - Elevator.mp3` (kept locally, not in git). Answer key: `Local Forecast - Elevator.mid`.

## Lining up the answer key

The downloaded MIDI starts on its first note, while the MP3's music starts 0.42 seconds in (its first note at 0.4166 s). The MIDI is in the recording's tempo with no drift, and in its key (pitch classes correlate 0.92 with the audio unshifted, and worse at every other shift).

The committed answer key has one bar added at the start, at 576 BPM so it lasts exactly 0.4166 s; everything after it is the original at 164 BPM. So the notes line up with the MP3, and the bar lines still fall on the music's bars, but **measure numbers are one higher than in the original MIDI** (the music's first bar is measure 2 for `--measures`).

**Corrected 2026-11-30.** The first version put the lead-in at 1.88 s, one bar (1.46 s) too late. That came from matching note starts to the audio's attacks, which can't tell one bar from the next in a song that repeats every bar. Scoring with the key one bar earlier lifts every melodic score (Flute 2 to 19%, Brass 2 to 29%, Bass 44 to 53%), with lower scores one bar either side of it, and matches where the MP3's sound begins (0.35 s above -26 dB). Local Forecast scores from before this correction are one bar off.

## Tracks

| MIDI track | Instrument | Notes | Range | Comes in |
|---|---|---|---|---|
| 1 | Flute | 134 | 71-84 | start |
| 2 | Violin | 32 | 60-67 | start |
| 3 | Bass Guitar | 236 | 31-46 | start |
| 4 | Electric Piano | 805 | 25-71 | start |
| 5 | Muted Electric Guitar | 448 | 31-48 | 0:14 |
| 6 | Bass (synth) | 224 | 31-36 | 0:25 |
| 7 | Smooth Synth | 198 | 72-79 | 0:25 |
| 8 | Electric Drum Kit | 1050 | GM drums | start |
| 9 | Brass | 68 | 67-79 | 1:01 |
| 10 | French Horn | 6 | 79-84 | 1:52 |
| 11 | Grand Piano | 144 | 48-70 | 2:22 |

Times are in the MP3. The drum kit has several drums per hit (kick, snare, hats), so its rhythmic score is capped below 100% while Liszten writes one placeholder note per hit.
