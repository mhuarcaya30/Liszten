# Liszten

## Project

- **Vision:** drag in a WAV, MP3, or MP4 of a full song and get every part (melody, harmony, bass, percussion, and any other part a generic MIDI instrument can stand in for) back as separate MIDI tracks with General MIDI instruments (piano, drums, strings), laid out in FL Studio. Unlike existing tools, it is not limited to the drums/vocals/bass/other stems. It builds on pretrained open-source models rather than training from scratch. Recreating the original sounds (soundfonts) is out of scope, partly for legal reasons. (Pivoted from Soundtrack Scanner on 2026-10-19; that work is on the `soundtrack-scanner` branch.)
- **Platform:** a local tool for macOS (developed on an M5 Pro). A Python engine runs the models and writes a multi-track `.mid` file, which it opens in FL Studio. The interface is a web page shown in a native window (pywebview), served by that engine, so the same page can later sit inside a real FL Studio plugin (VST3, JUCE).
- **Stack:** Python 3.11 managed with uv. Demucs separates the stems, BS-RoFormer SW the piano (run through audio-separator with `uvx`, in its own environment because it needs a newer PyTorch); Basic Pitch reads the notes of the bass and piano stems; YourMT3+ (vendored, GPL-3.0, in `src/liszten/vendor/yourmt3/`) reads and names the instruments in the Other stem; beat_this finds the beats, bars, and tempo; mir_eval scores the results.
- **Current milestone:** fully recreate a simple piece made in FL Studio (simple soundfonts, clear melody, harmony, and percussion) from its WAV export. `liszten-score` compares the output to the original MIDI and reports melodic and rhythmic alignment for each part; a part is done at 90% melodic and 95% rhythmic alignment. Steps: melody, then harmony and bass, then drums.

## Run and test

```bash
uv sync                               # install everything (Python 3.11 included)
uv run playwright install webkit      # once, for the page tests
uv run liszten-app                    # the app window
uv run liszten test-tracks/challenge.wav   # one song from the terminal, writes output/
uv run pytest                         # unit, engine, and page tests
uv run liszten-score test-tracks/challenge.mid output/challenge.mid   # score against an answer key
uv run liszten-bench --only-original  # the 10-song test bench, about 6 minutes
uv run ruff format && uv run ruff check
```

ffmpeg is needed for MP4 input and FluidSynth for the bench (`brew install ffmpeg fluid-synth`). Song audio in `test-tracks/` stays out of git, and so do the two fan-made answer keys (`Sneaky Snitch.mid`, `Local Forecast - Elevator.mid`), which have no license; only `challenge.mid` is committed. Demucs on the Mac's GPU varies by about half a point between runs, so compare code changes on the same saved stems.

## Keeping PLAN.md

`PLAN.md` is the project's running plan and history, and Claude keeps it. Read it at the start of every session. Update it whenever something below changes, and always before committing at the end of a session, so a reader who never saw the conversation can follow the project from it.

- **The app:** what it does, who it is for, and why.
- **Done:** features that work, newest last, one line each.
- **Next:** what to build next, in order.
- **Decisions:** each significant choice with the reason and the alternatives considered. Record the user's reasoning in their own terms.
- **Problems:** bugs or obstacles that took real effort, what caused them, and how they were resolved.

Keep entries short and dated. Do not invent progress or reasons; if a reason is unclear, ask.

## Preferences

- **Explain as you go:** explain what you are doing and why, and review new code block by block, because the user wants to understand every line.
- **Done lines:** the user will say what done looks like before asking for a change. If a request is missing it, ask before building.
- **Check understanding:** after a major feature, ask a question or two of the form "x feature in y file uses z in order to k".
- **Finishing a feature:** check what you can yourself (tests, scores, the bench), then name one quick check for the user to do in the app or in FL Studio, usually a listen, and ask what happened. A feature is not done, in `PLAN.md` or in a commit message, until they have tried it, unless they say to skip it.
- **When something is wrong:** if the user reports a cause, first ask what they saw and test the diagnosis against that.
- **When you make a choice they did not ask for,** say so in a sentence so they can overrule it.
- **Not tied to a genre:** Liszten should work on any song. Rules tuned on the test songs must not drop the bench.

## Committing and pushing

- Commit when something works: it builds, passes its tests, and the user has tried it. Then push right away.
- At the end of a session, or when the user says they are stopping: update `PLAN.md`, commit, and push, even if something is unfinished, saying what is unfinished in the commit message and under **Next**. Check that `git status` says the branch is up to date with `origin`.
- Never force-push, rewrite history, or delete branches. Never commit secrets (`.env` files, keys, tokens), song audio, or `output/`.
- One logical change per commit, with a message that explains why.

## Code quality

- Format with `ruff format`; keep imports sorted (`ruff check` enforces it). Line length 100. Leave `src/liszten/vendor/` in its authors' style.
- Treat warnings as bugs: fix the cause rather than suppressing it. If one really is a false positive, add a comment saying why.
- Descriptive names, no dead code, no `TODO`s that won't get done. Extract a helper when five or more lines repeat; don't over-abstract.

## Testing

- Add at least one test with each feature, and a regression test with each bug fix. Test what matters to a user (a song in, the right tracks out; bad files rejected cleanly), not every internal function, and never write tests that assert nothing.
- Run `uv run pytest` before committing. If it breaks, fix it before adding features.
- Scores against the answer keys and the bench are part of checking any change to the pipeline; report before and after numbers.

## Usability

- Handle every state on a screen: loading, empty, populated, and error. Every action gives visible feedback; errors say what went wrong and what to try.
- Someone opening the app with no context should know what to do. Point out missing labels or hidden actions as they come up.

## Security

- No hardcoded secrets; keep them in `.env`, which git ignores.
- Validate input: check files are audio Liszten can read before the models run.
- Use HTTPS for network requests, and don't log personal data.

## Working habits

- One feature at a time, end to end, before starting the next.
- Run the app and the tests after each significant change, and check that existing features still work.
- If the build or the app breaks, stop and fix it. If you get stuck, say so plainly, with what you tried and the errors.
- Summarize what changed and why before each commit.
