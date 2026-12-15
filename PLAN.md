# Project Plan

<!-- Claude keeps this file current; see "Keeping PLAN.md" in CLAUDE.md. -->

Tidied on 2026-12-09. The long write-ups behind each entry (every measurement, done line, and listen) are in this file as of commit `c7e119b` (`git show c7e119b:PLAN.md`).

## The App

**Liszten** takes a full song as a WAV, MP3, or MP4 and breaks it into its parts (melody, harmony, bass, percussion, and anything else a generic MIDI instrument can play), each as its own MIDI track with a General MIDI instrument, and opens the result in FL Studio. The author produces music in FL Studio and wants to pull the parts out of songs they hear. Existing tools stop at a few fixed stems (drums, vocals, bass, other) or give audio rather than clean MIDI.

**Final goal:** drag in a song and get every part on its own accurate MIDI track, laid out in FL Studio. A file-based app first, a real FL Studio plugin (VST3) later if possible.

**Not tied to a genre (the author, 2026-12-08):** Liszten should work on any song. The test songs were picked because they are available and have answer keys, not for their styles, so rules tuned on them must not drop the bench.

**How it works:** Demucs separates the song into stems (BS-RoFormer SW for the piano); Basic Pitch reads the notes of the bass and piano stems; YourMT3+ reads and names the instruments in the Other stem; onset detection and NMF find and name the drum hits; then cleanup rules (bleed gate, ghost notes, melody extraction, phrase voting, and more) and a grid fitted to the song's tempo and bars turn the notes into tracks.

## Where It Stands (2026-12-09)

Fresh run of today's code (with the beat_this tempo) on the three test songs, scored with `liszten-score` against each song's answer key. Rhythmic % / melodic %; targets are 95 / 90 (the milestone), and the author's working target is about 80 / 80 for parts other than the lead.

| Song | Part | Liszten track | Rhythmic / melodic |
|---|---|---|---|
| challenge | Piano | Piano | **91.3 / 85.4** |
| challenge | Bass | Bass | **81.1 / 81.1** |
| challenge | Pad | Soprano Sax (Trumpet holds a third of it) | 61.9 / 28.4 |
| challenge | Chords | String Ensemble 1 | 46.6 / 26.6 |
| challenge | Plucked strings | Trumpet | 34.9 / 6.7 |
| challenge | Lead | Pad 1 (its notes are mostly on String Ensemble 1) | 28.8 / 10.6 |
| challenge | Strings | no track | 0 / 0 |
| challenge | Drums (two drum samples) | Drums | 52.0 rhythmic |
| Sneaky Snitch | Melody (high pizzicato) | Pizzicato Strings melody | **90.7 / 84.3** |
| Sneaky Snitch | Bass | Bass | **84.0 / 80.7** |
| Sneaky Snitch | Lead (oboe) | Soprano Sax | **77.5 / 75.5** |
| Sneaky Snitch | Second pizzicato (chords) | Pizzicato Strings | 70.0 / 58.9 |
| Sneaky Snitch | Drums (snare-only key) | Drums | 79.5 rhythmic (snares 77.9) |
| Local Forecast | Electric Piano | Piano | 67.2 / 55.7 |
| Local Forecast | Bass (synth) | Bass | 62.5 / 57.1 |
| Local Forecast | Bass Guitar | Second Bass | 49.1 / 43.7 |
| Local Forecast | Brass | Trumpet | 46.1 / 34.2 |
| Local Forecast | Smooth Synth | Piccolo | 41.0 / 14.5 |
| Local Forecast | Flute | Soprano Sax | 23.9 / 18.3 |
| Local Forecast | Muted E-Guitar, French Horn, Violin, Grand Piano | doubled on other tracks, or no track | under 12 |
| Local Forecast | Drums | Drums | 76.1 rhythmic (rim click 72.8, hats/ride/shakers 72.9) |

Bold: at or near the author's 80 / 80 working target. No part reaches the milestone's 95 / 90 yet; the closest are challenge's Piano and Sneaky Snitch's melody. Track counts: challenge 8 for 9 parts, Sneaky Snitch 5 for 5, Local Forecast 9 for 11. Tempo is found correctly on all three (90, 87, and 82 BPM, the last two at half of the written tempo, so 16ths are the song's 8ths).

**Test bench, 10 songs** (2026-12-09, after the beat_this tempo, `uv run liszten-bench --only-original`, 327 s). Final melodic % (rhythmic for drums); the three pop songs, then one per genre:

| Song | Tempo found | Bass | Drums | Other parts |
|---|---|---|---|---|
| pop (112, 4/4) | right | 93.0 | 100.0 | Piano 59.9, Flute 74.8, String Ensemble 45.2 |
| pluck (96) | right | 92.4 | 99.3 | Pizzicato 38.5, Clarinet 13.5 |
| duet (84, no bass or drums) | right | - | - | Piano 98.1, Violin 71.7 |
| swing (132, swung 8ths) | right (was 99) | 62.2 on Second Bass (was 68.9 at the wrong tempo) | 100.0 | Electric Piano 89.9, Tenor Sax 92.1 |
| waltz (150, **3/4**) | right, but notes moved a beat | 50.0 (was 61.1) | - | Accordion 53.3, Oboe 40.5 |
| latin (104, clave) | right | 44.2 | 100.0 | Piano 92.3, Trumpet 93.6 |
| edm (150) | right | 94.7 | 71.7 | Warm Pad 64.5, Saw Lead 46.6 |
| metal (170) | right (was 85) | 53.6 (was 23.0) | 87.7 | Distortion Guitar 48.3 (was 13.0), Overdriven Guitar 57.5 (was 69.4) |
| orchestral (76, no drums) | right (was 152) | - | - | Cello 35.2, Harp 36.5, French Horn 66.7, Strings 67.4 (were 0-7) |
| folk (92) | right | 80.5 | - | Acoustic Guitar 100.0, Harmonica 72.5 |

What it shows: the tempo is now right on all ten (and the three test songs), and when it is, most parts do well even in new styles (latin's piano and trumpet, swing's sax and electric piano, folk's guitar at 100). (Metal's first report said Bass 7.6 because the scorer slid its notes one 16th; fixed the same day, see Done.) Left: swing's bass and metal's Overdriven Guitar dropped once the tempo was right; the waltz is moved a beat because Liszten assumes 4/4; a made-up Drums track on orchestral; EDM's synth drums lose 26 points in separation; latin's off-the-beat bass reads badly even on clean audio (26.6%); and Harmonica, Tenor Sax, Accordion, and Oboe are all named Soprano Sax.

In short: bass, piano, drum timing, tempo (now on every bench style but 3/4), and bar lines work well; the Other stem (one part split over several instrument names, or several parts on one track) is what's left, and the fine-tuning attempt to fix it didn't hold up on real recordings.

## Done

- 2026-10-06: Soundtrack Scanner (a song-recognition web app) chosen and set up.
- 2026-10-19: Pivoted to Liszten; Soundtrack Scanner kept on the `soundtrack-scanner` branch.
- 2026-10-19: Python project (uv, Python 3.11, Demucs, Basic Pitch) running on the author's M5 Pro GPU.
- 2026-10-19: `liszten-score`: rhythmic and melodic score per part against an answer key, parts paired by their notes; `--measures` scores one section.
- 2026-10-19: First pipeline, `uv run liszten song.wav`: Basic Pitch on the whole mix, one piano track (challenge's intro 85.2 / 75.4).
- 2026-10-19: Demucs separation: Bass, Piano, Other, and Drums tracks, each with its own General MIDI sound; each stem's audio saved for listening.
- 2026-10-21: Bleed gate: notes more than 30 dB below their stem's playing level are dropped (challenge's piano 38.5 to 79.5 rhythmic); Demucs's random shift turned off so runs repeat.
- 2026-10-26: MP4 input (needs ffmpeg).
- 2026-10-26: Empty-track check: a stem far quieter than the loudest one is left out as "not heard in this song".
- 2026-10-26: Bass cleanup: quiet notes on snare hits and octave ghosts dropped (the author heard snare "dribbles" in Sneaky Snitch's bass).
- 2026-10-26: Drum rolls filled with even strokes (Sneaky Snitch's drums 66.3 to 84.3 rhythmic).
- 2026-10-27: Grid snapping: tempo fitted to the song, notes snapped to 16ths or eighth-note triplets, tempo written into the MIDI.
- 2026-11-02: Ghost-note merge (a pitch repeated a 16th later with no rest becomes one held note) and a run report beside each MIDI (`liszten-report`).
- 2026-11-10: The Liszten app (`uv run liszten-app`): drop a song, watch the steps, and the MIDI opens in FL Studio; "Lost contact" message if the engine stops; first browser tests.
- 2026-11-10: Other stem split by instrument with YourMT3+, each instrument on its own track.
- 2026-11-10: Automated test bench (`uv run liszten-bench`).
- 2026-11-21: Puzzle-piece merge: Other tracks that take turns playing are merged into one part.
- 2026-11-21: One piano track: piano notes Demucs left in Other fold into the Piano track.
- 2026-11-30: Melody pulled out of the busiest Other track onto its own track; notes far from the melody's range moved down an octave or given back.
- 2026-11-30: Bass locked to the drums: a bass note heard just after a drum hit moves onto it (Sneaky Snitch's bass 70.6 / 66.8 to 75.9 / 73.1).
- 2026-11-30: Third test song, Kevin MacLeod's "Local Forecast - Elevator", with its answer key lined up to the MP3.
- 2026-11-30: Tempo checked against related tempos (double, half, 3/2...): Local Forecast found at 82 BPM instead of 106.
- 2026-11-30: Bars line up with FL's bar lines (beat_this finds where bars start); drum hits stay on time in busy beats.
- 2026-11-30: Sample songs in the app for demos, and a quiet terminal while it runs.
- 2026-12-01: Accuracy tab: after a sample song, the app shows each part's scores against its answer key.
- 2026-12-01: The app restyled as a dark, plugin-like 880x560 panel with a status light and Tracks and Accuracy tabs.
- 2026-12-02: Licensed GPL-3.0.
- 2026-12-04: Melody notes panned away from an off-centre melody go back to the accompaniment.
- 2026-12-05: Lonely melody notes (no other melody note within 2 beats) go back to the accompaniment (Sneaky Snitch's melody 87.1 / 81.0 to 90.7 / 84.3).
- 2026-12-05: A "Second Bass" track for a bass line Demucs put in the piano stem (Local Forecast's Bass Guitar from no track to 49.1 / 43.7).
- 2026-12-05: Piano stem from BS-RoFormer SW, run through audio-separator with `uvx` (challenge's Piano 80.8 / 74.3 to 91.1 / 85.1).
- 2026-12-06: Drum hits named by sound: kick, snare or rim click, and closed hi-hat for steady high sounds.
- 2026-12-06: The rim click follows the bar's repeating pattern (Local Forecast's clave 60.2 to 72.3%).
- 2026-12-08: Repeated 2-bar phrases vote on their notes (Bass, Drums, Piano, Other), keeping what two thirds of the repeats agree on (Bass up 2.4-4.4 points on every song).
- 2026-12-08: `liszten-score` shows where each part's notes landed and names parts from each song's notes file.
- 2026-12-08: Fine-tuning tools for YourMT3+ (`liszten-training-data`, `liszten-finetune`, the `LISZTEN_INSTRUMENT_MODEL` switch); no fine-tuned model was good enough to use (see Tried).
- 2026-12-09: Bad songs fail cleanly: silence (peak below -60 dB) says "No music heard in <song>." and a file that isn't audio says "<song> isn't audio Liszten can read. Drop a valid WAV, MP3, or MP4." (the author's wording), before the models run; an error with no message shows its kind instead of nothing. The decoders' own complaints about a bad file (librosa's fallback warnings, libsndfile's "Illegal Audio-MPEG-Header") are kept out of the terminal while a song is read. Before, silence crashed inside librosa and a fake MP3 showed an empty error. Challenge's notes unchanged. The author tried both files in the app.
- 2026-12-09: Merge tracks in the app: tick two or more tracks, click Merge selected, and they become one track under the name and sound of the busiest one (a note on both is kept once); the MIDI and its report are rewritten, scored again, and reopened in FL. Running the song again undoes it. Challenge with Soprano Sax and Trumpet merged: 7 tracks, Pad 62.1 / 28.5 to 62.6 / 35.9 (Plucked strings loses its pairing, which was Trumpet at 6.7% melodic). The author merged them in the app and soloed it in FL: "sounds better".
- 2026-12-09: Quiet model loading: the notices Basic Pitch and its libraries print on first load (scikit-learn converter, TensorFlow/TFLite/ONNX "not installed", resampy's pkg_resources warning) are hidden by exact message in `liszten/__init__.py`, which runs before any of them is imported; a test checks that loading the models prints nothing. The author checked: the terminal shows only the app's own line.
- 2026-12-09: Test bench widened to 10 songs: swing (swung eighths), a 3/4 waltz, latin (3-2 clave, tumbao bass), EDM at 150 BPM, metal at 170 BPM (double kick), orchestral, and folk, with instruments the bench never had (Tenor Sax, Accordion, Tuba, Oboe, Saw Lead, Distortion Guitar, Cello, Harp, French Horn, Harmonica). The original three songs are note for note the same. The author asked for genres beyond pop, especially EDM and metal (Liszten shouldn't be tied to a genre). Results under Where It Stands.
- 2026-12-09: Tempo from beat_this: the tempo comes from beat_this's beats (the model already used for bar starts), fitted through the note starts plus those beats, instead of librosa's beat tracker and a check of double, half, and 3/2 tempos. All 13 songs within 1%: metal 170 (was 85), orchestral 76 (was 152), swing 132 (was 99), the rest unchanged to 0.01 BPM. Orchestral's four parts went from 0-7 to 35-67, metal's Bass 23 to 54 and Distortion Guitar 13 to 48 (scored at the right alignment); swing's Bass fell 69 to 34 and metal's Overdriven Guitar 69 to 58 (see Decisions). The author opened metal in FL: the bars line up with the kick and snare.
- 2026-12-09: The scorer lines notes up by pitch: when it slides Liszten's notes to line them up with the answer key, a note now counts only against a note of the same pitch, and a drum hit against any drum hit (kits differ in which drum plays). Before, any two starts counted, so on metal, with a kick on every 16th, a slide one 16th off won and every part scored near 0. Metal now lines up at 0 ms (Bass 53.6, Distortion Guitar 48.3, Overdriven Guitar 57.5); the other 12 songs' scores are unchanged to the decimal. The author ran the metal bench and saw +0 ms and Bass 53.6.
- 2026-12-09: A walking bass in the piano stem gets its Second Bass track again: the "plays like a bass line" limit went from notes 1.0 to 1.2 beats apart. Swing's bass plays exactly one note per beat, and rounding made that 1.0000000000000002 beats, so at the right tempo the track was never made (Bass 68.9 to 34.4). Now 52.1; no other part on the 13 songs changed. Short of the author's done line (68): 10 of its notes are heard about 60 ms late, which is past half a 16th at 132 BPM, so they snap a 16th late (next step in Next).
- 2026-12-09: Late Second Bass notes move back onto the drum hit before them, as Bass notes already did (heard within 0.6 of a 16th after it). Swing's bass 52.1 to 62.2 (12 notes moved); Local Forecast's Second Bass moved 6 notes with no change to its score; nothing else on the 13 songs changed. The author accepted 62 against the done line's 68: the rest are heard over 68 ms late, and widening the window to 0.75 would be tuned to this one song (on 2026-11-30, 0.75 cost challenge's on-time bass 2 points). The author opened swing in FL: the Second Bass notes sit on the beats.
- 2026-12-09: First release, **v0.1.0** ("Liszten 0.1.0", on commit `8500a36`; the author chose to start at 0.1): the README now covers the tempo from beat_this, the merge button, and the bench's measured time; `.gitignore` lost unused Android, iOS, and Node lines; a fresh clone from GitHub installs with `uv sync` and passes all 131 tests. The release notes list what works and the known limits (the Other stem's parts, 3/4, Mac only).

## Tried and Not Kept

Each was measured against the answer keys and dropped; nothing in Liszten changed.

- 2026-11-21: Telling which Other tracks are one part by their sound: challenge's tracks all sound alike (2-9 dB apart), so no line separates same-part from different-part pairs.
- 2026-11-30: A 180 BPM grid for challenge, and YourMT3+ on the full mix (see Decisions).
- 2026-12-04: Stereo position (pan) as a check on which tracks to merge or split: most tracks sit centred, so it can't tell them apart (one narrow use, the melody give-back, was built).
- 2026-12-05: Playing Liszten's notes back through a soundfont to catch made-up notes: no better than 73% at telling right from wrong, and never raised a score.
- 2026-12-05: Telling Local Forecast's two basses apart by sound: 74% at best, which would cost the synth Bass more than it gains.
- 2026-12-05: Basic Pitch's settings, octave-high fixes, and YourMT3+ on the piano stem: no change lifted one song's piano without dropping another's.
- 2026-12-06: BS-RoFormer's guitar stem in Other: Sneaky Snitch's lead fell from 74.4 to 18.0 melodic.
- 2026-12-06: YourMT3+'s drum names: it hears a pop kit (kicks and snares) where Local Forecast has bossa nova percussion.
- 2026-12-08: Fine-tuning YourMT3+ on generated songs, three ways (full 5,000 steps, an early stop at 600, decoder only). Each learns the training soundfonts (challenge's Pad from 59% to 95% of its notes on one track) but forgets real recordings (Sneaky Snitch's lead 77.5 to 58.3 melodic). Liszten keeps the original model.
- 2026-12-09: Tempo fixes for the genre songs, measured offline on what the tempo step sees in all 13 songs (the author's done line: metal, orchestral, and swing within 1% of their tempo, no other song's tempo changing, no part down more than 2). No rule met it. Letting each candidate tempo fit as triplets too finds swing's 132 (it fit 0.47 against 0.24 with 16ths only) but moves Local Forecast from 82 to 109 and the waltz from 150 to 154. Metal at 85 fits 0.31 against 0.27 at 170, and its share of notes halfway between 16th lines (0.14) matches Sneaky Snitch's (0.13), which must stay at 87, so note positions can't tell them apart. Orchestral and the waltz give the tempo step only 20 notes each (the others 84-2,648), because it leaves out the Other stem. (Solved the same day by taking the tempo from beat_this; see Done.)

## Next

Since 2026-12-09 these are also GitHub issues 1-9 in the repo (visible to its members), each with where to start and a done line: Other stem 1, 3/4 2, late notes 3, ghost notes 4, slow attacks 5, drums 6, a Liszten.app launcher 7, testing 8, FL patterns and VST3 9.

The order is Claude's suggestion.

1. **What the right tempo uncovered** (2026-12-09; the scorer's one-16th slide on metal is fixed). (b) **Swing's bass** is at 62.2 (68.9 at the wrong tempo): 16 of its 55 Second Bass notes are heard over 68 ms late and stay a 16th late, a note-reading problem (the piano stem hears the soft bass late). (c) **Metal's Overdriven Guitar** fell from 69.4 to 57.5, likely the same story. (d) The waltz (3/4) needs time signatures; its Bass fell 61 to 50. (e) The ghost-note merge swallowing evenly repeated notes is still untested at the right tempo.
2. **One part per track in Other** (the biggest gap on the test songs). YourMT3+ splits one part over several instrument names (challenge's Pad over Soprano Sax and Trumpet), makes up extra tracks, and calls Clarinet and Violin "Soprano Sax". Since 2026-12-09 a person can merge such tracks by hand in the app; the next try at doing it automatically: fine-tune again with **replay**, keeping real recordings (such as Slakh2100) in the training mix so the model can't forget them. The tools are built; it needs the dataset downloaded, a charger above 68 W for a long run, and only one training process at a time.
3. **Ghost notes and questionable rhythms.** The ghost-note merge drops some real notes and misses others (Sneaky Snitch's bass at 0:34). The author's idea: a "questionable rhythms" measure that doesn't come from the rule that removes them.
4. **Late slow-attack parts.** Challenge's strings are heard about 60 ms late, but correcting them needs them on their own track first (item 2).
5. **Drums.** Local Forecast's clave isn't clean yet (rim click 72.3%); whether Sneaky Snitch's 170 kicks are real is untested.
6. **Smaller items:** bars on songs without drums (the bench's duet); Local Forecast's Bass Guitar after 2:09 stays on the Bass track; a scorer mode that compares one track with several parts combined; triplets and 3/4 are only in the bench (its swing and waltz songs).
7. **Testing still planned:** the rest of the journey tests (a text file dropped on the page, the FL and Finder buttons, a model failure, a second song while one runs, a slow real-song run); fault injection (bad files are handled since 2026-12-09; left: a step failing partway, no FL Studio, an unwritable output folder); mutation testing with mutmut.
8. **Later:** an FL Studio project with short patterns instead of one long timeline, then a VST3 plugin (JUCE) that shows the app's page and talks to the same local engine.

**Open questions:** the BS-RoFormer SW model's license is unclear (unknown on Hugging Face, CC-BY-NC-SA-4.0 in one listing), so Liszten is treated as non-commercial for now (the author: fine for now). The answer keys for Sneaky Snitch and Local Forecast are fan transcriptions with no license stated (see Test songs), so they stay out of the repository.

## Validation

How Liszten is checked, fastest first.

- **Unit and engine tests** (`uv run pytest`, under a minute): each cleanup rule on small made-up notes or audio, the scorer, the report, the bench's logic, the training-data round trip, the app's engine over HTTP with stand-in models, and the page in WebKit (choosing a song, a sample song, lost contact, details).
- **Scores against answer keys** (`uv run liszten-score original.mid output.mid`): rhythmic and melodic F-measures from mir_eval (a note counts if it starts within 50 ms; melodic also needs the exact pitch), per part, after undoing Liszten's shift onto FL's bar lines, plus where each part's notes landed.
- **Test bench** (`uv run liszten-bench --only-original`, about 6 minutes for all ten songs; without the flag each song also runs in three changed versions, about four times as long): ten generated songs (three pop pieces, then swing, waltz, latin, EDM, metal, orchestral, and folk) rendered with FluidSynth, each also quieter, cut, and a semitone higher. For each part it scores note reading on the clean part, on the Demucs stem, and on Liszten's final track, so it names where the part is lost. Easier than real songs: a part failing there will fail on real songs, but passing there proves less.
- **A listen in FL Studio:** every feature ends with the author hearing the result, because the scores miss things.

### Test songs

| Song | What it is | Answer key from |
|---|---|---|
| challenge | The author's own FL Studio piece, 180 BPM, 9 parts (`test-tracks/challenge.md`) | The author's own MIDI export |
| Sneaky Snitch | Kevin MacLeod, real recording (CC BY 4.0, incompetech.com) | Fan MIDI from midishow.com (`kevin-macleod-sneaky-snitch-midi-download-132399`); no license stated |
| Local Forecast - Elevator | Kevin MacLeod, real recording, 164 BPM, 11 parts (`test-tracks/Local Forecast - Elevator.md`) | Fan sequence by "MexicanDude" on onlinesequencer.net (`4215752`); no license stated |

The audio stays out of git, and so do the two fan answer keys; only `challenge.mid` is committed. To score the Kevin MacLeod songs, download their MIDIs from the sources above into `test-tracks/`.

## Decisions

- 2026-10-06: **Start fresh** instead of continuing the claude.ai prototype (a Dropbox-like storage service): the author would actually use a song finder.
- 2026-10-19: **Pivot to Liszten.** The author wanted something more technical and unique, still about music, and connected to their own DAW.
- 2026-10-19: **Build on pretrained models** (Demucs, Basic Pitch, later YourMT3+, BS-RoFormer, beat_this) instead of training from scratch, which needs far more data and computing power.
- 2026-10-19: **A file-based tool before a plugin.** A VST3 plugin means C++ and running the models inside it; a MIDI file gets the same result into FL Studio.
- 2026-10-19: **Generic MIDI instruments, not the original sounds,** which would likely raise legal problems.
- 2026-10-19: **Measured scoring with mir_eval F-measures,** separately for rhythm and pitch, parts paired by their notes (FL names every exported track after its plugin).
- 2026-10-19: **uv with Python 3.11,** since the Mac's Python 3.14 is too new for Basic Pitch.
- 2026-10-19: **One track per instrument in a fixed layout** (Drums, Bass, Piano, then the rest), not a copy of any one song's channel rack.
- 2026-10-19: **Separate before finishing the piano.** The author: with everything on one piano track "it's impossible for me to check what's wrong". Demucs's 6-stem model, since it gives the piano its own stem.
- 2026-10-26: **Rolls filled by rule,** not stroke by stroke, because the strokes blur together on the drum stem.
- 2026-10-27: **Snap to a grid fitted to the song,** with eighth-note triplets added at the author's request ("they're too common").
- 2026-11-10: **An app, not a website** (early testers preferred an app), built as **a web page in a native window** (pywebview) served by a local Python engine, so the same page can later sit inside a JUCE plugin. The engine opens the MIDI in FL itself, since dragging out of a web page is hard.
- 2026-11-21: **One piano track, trusting Demucs** (the author's choice); whether an Other piano is real is decided by shared notes, not loudness.
- 2026-11-21: **Fine-tune YourMT3+ to keep one part on one track,** after timing rules and a sound check couldn't tell which tracks belong together. The author chose several soundfonts including their own, and Demucs Other stems as input. Tried 2026-12-08; it forgot real recordings (see Tried).
- 2026-11-30: **Keep challenge's 90 BPM grid, not 180:** the fine grid dropped Bass 77.8 to 60.1 and Drums 71.4 to 55.4.
- 2026-11-30: **YourMT3+ on the Other stem, not the full mix:** on the full mix Sneaky Snitch's lead fell 71.5 to 43.0 and nearly everything became one track.
- 2026-11-30: **Bass-drum lock window 0.6 of a 16th** (the author: "we wanna make sure this works for theoretically any song"): wider windows helped Sneaky Snitch but cost challenge.
- 2026-11-30: **beat_this for where bars start, not for the tempo,** which it also gets wrong on half-time feels.
- 2026-12-01: **Restyle the app as a plugin now, build the JUCE plugin later:** a real plugin was a session or two with a real chance of not working before a demo deadline, and the page carries over.
- 2026-12-02: **GPL-3.0.** The author wants people to use Liszten for their own producing, and YourMT3+ (GPL-3.0) is "too important of a part of this project to leave out when distributing".
- 2026-12-04: **Keep the pan give-back though it's 0.9 short of its done line** (the author's choice): it costs nothing elsewhere.
- 2026-12-05: **Piano stem from BS-RoFormer SW,** run in its own `uvx` environment because it needs a newer PyTorch than Liszten's. About 80 s more per song; non-commercial until its license is settled.
- 2026-12-06: **Ride, cabasa, and maracas written as one closed hi-hat:** the author heard Local Forecast's ride and cabasa as the same sound.
- 2026-12-06: **The rim click follows the bar's pattern only in songs whose middle drum repeats,** so Sneaky Snitch's snare is left alone.
- 2026-12-08: **Repeated phrases vote rather than copy one phrase,** since copying one also copies its mistakes; the author chose a two-thirds vote over a majority (bigger gains, but it erased the bench's real drum fills).
- 2026-12-08: **Keep the original YourMT3+.** All three fine-tuned models failed the done line on real recordings.
- 2026-12-09: **A merge button in the app,** the alternative set aside on 2026-11-21 because Liszten wouldn't get smarter. The author chose it as the reliable fix for one part on several tracks. The merged track keeps the busiest track's name (Claude's pick), and there's no undo beyond running the song again.
- 2026-12-09: **Kept the beat_this tempo though two parts dropped,** breaking the "nothing drops more than 2" part of the author's done line (swing's Bass 69 to 34, metal's Overdriven Guitar 69 to 58). The case Claude made and the author accepted ("in that case, let's keep it"): with the old rule the losses are built in (wrong bars in FL, orchestral near 0), while with the new one the tempo and bars are right and the drops come from later steps that can still be fixed, and swing's 69 was partly luck from the wrong grid. Alternative: revert to `32c1b43`. The author also asked about sliding to 32nd notes; the scorer already slides in 5 ms steps, so the step size isn't the problem, and a 32nd-note snapping grid wasn't tried (44 ms at 170 BPM is close to how late the models hear notes).
- 2026-12-15: **The fan answer keys left out of the repository, history rewritten before publishing.** The author chose to keep it safe: the two transcriptions have no license, so sharing them would redistribute someone else's work. Removing them in a new commit would have left them in the first one, so the two commits were rewritten and the private GitHub repo deleted and recreated, with the commits under GitHub's noreply address instead of a personal email. Using them as answer keys to measure and tune Liszten stays fine: none of their notes is in Liszten.

## Problems

- 2026-10-19: Basic Pitch failed to import (`No module named 'pkg_resources'`): its pinned resampy needs `pkg_resources`, which setuptools 81 removed. Fixed by pinning setuptools below 81.
- 2026-10-19: The author's MIDI read 1.5 times too long: FL writes the tempo into the second track and pretty_midi only reads the first. Fixed in `read_midi`, with a regression test.
- 2026-10-19: Held notes chopped into repeats after the intro, from drums and vibrato on the full mix. Improved by separation, the bleed gate, and the ghost-note merge.
- 2026-10-21: Results changed every run because Demucs shifts the audio randomly. Fixed with `shifts=0`.
- 2026-10-26: Demucs on the Mac's GPU still differs by tiny rounding between runs (scores move about half a point). Not fixed; compare code changes on the same saved stems.
- 2026-10-26: After the project folder moved, `uv run pytest` failed because `.venv` pointed at the old path. Fixed with `uv sync --reinstall`.
- 2026-11-30: Local Forecast's answer key was one bar late (a song that repeats every bar fooled the alignment). Corrected to a 0.42 s lead-in; earlier Local Forecast scores are one bar off.
- 2026-12-05: audio-separator writes all six stems even when asked for one, and Liszten first read the bass stem as the piano (challenge's Piano fell to 0.0). Fixed by picking the file named "(piano)".
- 2026-12-08: A long fine-tuning run needs more power than the author's 68 W charger supplies. Run it on a charged Mac, and check that only one training process is running.
