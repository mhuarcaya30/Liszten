# Liszten

Liszten turns a full song (WAV, MP3, or the audio of an MP4) into a MIDI file with each part on its own track: melody, chords, bass, drums, and the other instruments it hears, each with a General MIDI sound. It is for music producers who use FL Studio and want to pull the parts out of a song they hear, instead of working them out by ear. It runs on a Mac and opens the result in FL Studio by itself.

![The Liszten window after a song: five tracks found in Sneaky Snitch, opened in FL Studio](docs/screenshot.png)

## Try it

You need a Mac, FL Studio, and [Homebrew](https://brew.sh).

```bash
brew install uv ffmpeg
git clone https://github.com/mhuarcaya30/Liszten.git
cd Liszten
uv sync
uv run liszten-app
```

A Liszten window opens. Drop a song on it, watch each step, and the MIDI opens in FL Studio, with the tracks Liszten found listed in the window. If one part came out split over several tracks, tick them and click **Merge selected**.

The first run downloads about 1.4 GB of models.

To try it on a real recording, download "Sneaky Snitch" or "Local Forecast - Elevator" by Kevin MacLeod from [incompetech.com](https://incompetech.com) (free under Creative Commons: By Attribution 4.0) and save it in `test-tracks/` as `Sneaky Snitch.mp3` or `Local Forecast - Elevator.mp3`. Run it from **Or try a sample song** to hear how Liszten splits it. The **Accuracy** tab also needs a MIDI transcription of the song saved beside it (`Sneaky Snitch.mid` or `Local Forecast - Elevator.mid`); the fan transcriptions Liszten was measured against have no license, so they aren't included here. [PLAN.md](PLAN.md) says where they came from.

**How well it works:** bass, piano, drum timing, tempo, and bar lines come out well. Other instruments are weaker: one part is often split over several tracks, or several parts end up on one track. Songs in 3/4 come out a beat off. [PLAN.md](PLAN.md) has the measured scores for every test song.

## Run it from the code

```bash
uv run liszten path/to/song.mp3    # writes output/song.mid, the separated stems, and a report
uv run playwright install webkit   # once, for the page tests
uv run pytest                      # the tests
uv run liszten-score original.mid output/song.mid   # score a result against a MIDI answer key
uv run liszten-bench --only-original   # 10 generated songs, about 6 minutes (needs brew install fluid-synth)
```

## Built with

Python 3.11 and [uv](https://docs.astral.sh/uv/), with pretrained open-source models rather than ones trained from scratch:

- [Demucs](https://github.com/facebookresearch/demucs) separates the song into stems, and BS-RoFormer SW (through [audio-separator](https://github.com/nomadkaraoke/python-audio-separator)) separates the piano more cleanly.
- [Basic Pitch](https://github.com/spotify/basic-pitch) reads the notes of the bass and piano.
- [YourMT3+](https://github.com/mimbres/YourMT3) reads and names the other instruments.
- [beat_this](https://github.com/CPJKU/beat_this) finds the beats, bars, and tempo.
- [mir_eval](https://github.com/craffel/mir_eval) scores results; the window is a web page in a native window ([pywebview](https://pywebview.flowrl.com)).

I built Liszten as my CS 124 MP, which involved directing [Claude Code](https://claude.com/claude-code): I chose what to build, set what done meant for each feature, and checked each result by listening in FL Studio, and Claude Code wrote the code. [PLAN.md](PLAN.md) records each feature, decision, and dead end along the way.

## License

GPL-3.0, because YourMT3+'s code (in `src/liszten/vendor/yourmt3/`) is GPL-3.0. The BS-RoFormer SW model's license isn't clearly stated (one listing gives CC-BY-NC-SA-4.0), so treat Liszten as non-commercial: fine for personal use, not for paid work. Liszten downloads the models when it runs and doesn't include them.
