"""Liszten's app: a window where you drop a song, watch each step, and get its
MIDI opened in FL Studio.

The window shows a web page (static/index.html) served by a small engine that
runs on this Mac. The page talks to the engine only over HTTP, so both can move
into an FL Studio plugin later: a JUCE plugin's window can show a web page too,
and the models stay in Python either way.
"""

import json
import subprocess
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pretty_midi
import webview

from liszten.errors import MergeProblem, SongProblem
from liszten.report import format_run_report
from liszten.scoring import (
    MELODIC_TARGET,
    RHYTHMIC_TARGET,
    part_names,
    read_midi,
    score_midi,
    unmatched_tracks,
)

# File types Liszten can read: WAV and FLAC directly, the rest through ffmpeg.
AUDIO_EXTENSIONS = {".wav", ".mp3", ".mp4", ".m4a", ".flac", ".aif", ".aiff"}
MAX_SONG_BYTES = 500 * 1024 * 1024  # a 30-minute WAV is about 320 MB
# FL Studio's ID on macOS, so it opens whichever version is installed.
FL_STUDIO_BUNDLE_ID = "com.image-line.flstudio"
PAGE = Path(__file__).with_name("static") / "index.html"
WINDOW_SIZE = (880, 600)  # the page's 560 px plus the window's title bar
TEST_TRACKS = Path(__file__).parents[2] / "test-tracks"

TranscribeSong = Callable[[Path, Path, Callable[[str], None]], pretty_midi.PrettyMIDI]


def transcribe_with_models(
    song: Path, midi_path: Path, progress: Callable[[str], None]
) -> pretty_midi.PrettyMIDI:
    progress("Loading the models...")
    # Imported here rather than at the top: loading Demucs and Basic Pitch
    # takes several seconds, and the window should open right away.
    from liszten.transcribe import transcribe_to_file

    return transcribe_to_file(song, midi_path, progress)


def open_in_fl_studio(midi_path: Path) -> bool:
    """Open the MIDI file in FL Studio. Returns False if FL Studio isn't installed."""
    command = ["open", "-b", FL_STUDIO_BUNDLE_ID, str(midi_path)]
    return subprocess.run(command, check=False).returncode == 0


def show_in_finder(path: Path) -> None:
    subprocess.run(["open", "-R", str(path)], check=False)


def accuracy_against_key(answer_key: Path, midi_path: Path) -> dict:
    """Score Liszten's MIDI against the song's original MIDI, as `liszten-score` does."""
    result = score_midi(
        read_midi(str(answer_key)),
        read_midi(str(midi_path)),
        names=part_names(answer_key),
    )
    return {
        "parts": [
            {
                "part": score.original,
                "track": score.matched,
                # The scores are NumPy numbers, which json can't write.
                "rhythmic": float(score.rhythmic),
                "melodic": float(score.melodic),
                "done": bool(score.done),
            }
            for score in result.scores
        ],
        "targets": {"rhythmic": RHYTHMIC_TARGET, "melodic": MELODIC_TARGET},
        "unmatchedTracks": unmatched_tracks(result.scores, result.estimates),
        "trackCount": {"liszten": result.output_tracks, "key": result.original_tracks},
    }


def track_list(midi: pretty_midi.PrettyMIDI) -> list[dict]:
    """Each track's name and note count, as the window lists them."""
    return [{"name": track.name, "notes": len(track.notes)} for track in midi.instruments]


def merge_tracks(midi: pretty_midi.PrettyMIDI, positions: list[int]) -> str:
    """Merge the tracks at these positions into one, in place, and say what was merged.

    For one part that Liszten split over several tracks. The merged track keeps
    the name and sound of the track with the most notes, where it already sits.
    A note on two of the tracks at once (same pitch and start) is kept once.
    """
    chosen = sorted(set(positions))
    if len(chosen) < 2:
        raise MergeProblem("Tick at least two tracks to merge.")
    if not all(0 <= position < len(midi.instruments) for position in chosen):
        raise MergeProblem("Those tracks aren't in this song. Run it again and try once more.")
    tracks = [midi.instruments[position] for position in chosen]
    if len({track.is_drum for track in tracks}) > 1:
        raise MergeProblem("Drums can't be merged with pitched tracks.")

    keeper = max(tracks, key=lambda track: len(track.notes))  # the first one wins a tie
    notes: dict[tuple[int, float], pretty_midi.Note] = {}
    for track in tracks:
        for note in track.notes:
            # Snapped notes on the same grid line can differ by a hair of rounding.
            same = (note.pitch, round(note.start, 3))
            if same not in notes or note.end > notes[same].end:
                notes[same] = note
    keeper.notes = sorted(notes.values(), key=lambda note: (note.start, note.pitch))
    merged_away = [track for track in tracks if track is not keeper]
    midi.instruments = [
        track for track in midi.instruments if all(track is not gone for gone in merged_away)
    ]
    return f"Merged {', '.join(track.name for track in merged_away)} into {keeper.name}"


@dataclass
class SampleSong:
    """A song a classmate can try with one click. Its audio stays on this Mac, not in git."""

    id: str
    title: str
    credit: str
    listen_for: str
    path: Path
    answer_key: Path | None = None  # the song's original MIDI, to score Liszten against

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "credit": self.credit,
            "listenFor": self.listen_for,
            "available": self.path.is_file(),
        }


KEVIN_MACLEOD = "Kevin MacLeod (incompetech.com), Creative Commons: By Attribution 4.0"
LIBRARY = [
    SampleSong(
        "challenge",
        "challenge",
        "An original piece, made in FL Studio",
        "Piano and bass come out closest to the original, about 80% of their notes.",
        TEST_TRACKS / "challenge.wav",
        TEST_TRACKS / "challenge.mid",
    ),
    SampleSong(
        "sneaky-snitch",
        "Sneaky Snitch",
        KEVIN_MACLEOD,
        "The plucked-string melody gets a track of its own, apart from its chords.",
        TEST_TRACKS / "Sneaky Snitch.mp3",
        TEST_TRACKS / "Sneaky Snitch.mid",
    ),
    SampleSong(
        "local-forecast",
        "Local Forecast - Elevator",
        KEVIN_MACLEOD,
        "Fast, syncopated elevator jazz, a hard one. Its bars still line up with FL's.",
        TEST_TRACKS / "Local Forecast - Elevator.mp3",
        TEST_TRACKS / "Local Forecast - Elevator.mid",
    ),
]


@dataclass
class Job:
    """One song's trip through Liszten, as the window shows it."""

    state: str = "idle"  # idle, working, done, or error
    song: str = ""
    steps: list[str] = field(default_factory=list)
    tracks: list[dict] = field(default_factory=list)
    midi_path: Path | None = None
    opened_in_fl: bool = False
    accuracy: dict | None = None  # only for songs with an answer key
    error: str = ""
    answer_key: Path | None = None  # kept to score again after a merge; not shown

    def to_json(self) -> dict:
        return {
            "state": self.state,
            "song": self.song,
            "steps": list(self.steps),
            "tracks": self.tracks,
            "midi": self.midi_path.name if self.midi_path else None,
            "openedInFl": self.opened_in_fl,
            "accuracy": self.accuracy,
            "error": self.error,
        }


class Engine:
    """Runs one song at a time in the background and keeps track of its steps."""

    def __init__(
        self,
        output_dir: Path,
        transcribe_song: TranscribeSong = transcribe_with_models,
        open_midi: Callable[[Path], bool] = open_in_fl_studio,
        library: list[SampleSong] = LIBRARY,
    ):
        self.output_dir = output_dir
        self.transcribe_song = transcribe_song
        self.open_midi = open_midi
        self.library = {song.id: song for song in library}
        self.job = Job()
        self.lock = threading.Lock()

    def start(self, filename: str, audio: bytes, answer_key: Path | None = None) -> str | None:
        """Start on a song in the background. Returns why it can't start, or None.

        With an answer key, the finished MIDI is also scored against it.
        """
        name = Path(filename).name  # never a path: the name comes from the page
        if Path(name).suffix.lower() not in AUDIO_EXTENSIONS:
            return f"Liszten can't read {name or 'that file'}. Drop a WAV, MP3, or MP4."
        if not audio:
            return f"{name} is empty."
        with self.lock:
            if self.job.state == "working":
                return f"Liszten is still working on {self.job.song}. Try again when it's done."
            self.job = Job(state="working", song=name, answer_key=answer_key)
        thread = threading.Thread(target=self.run, args=(self.job, audio), daemon=True)
        thread.start()
        return None

    def start_sample(self, song_id: str) -> str | None:
        """Start on a sample song. Returns why it can't start, or None."""
        song = self.library[song_id]
        if not song.path.is_file():
            return f"{song.title} isn't on this Mac. Drop a song of your own instead."
        return self.start(song.path.name, song.path.read_bytes(), song.answer_key)

    def merge(self, positions: list[int]) -> str | None:
        """Merge tracks of the finished song's MIDI, then score it again and reopen it in FL.

        Returns why the tracks can't be merged, or None. The MIDI file is
        rewritten, so Show in Finder and Open in FL Studio use the merged one;
        running the song again brings back the tracks as Liszten heard them.
        """
        with self.lock:
            job = self.job
            if job.state != "done" or job.midi_path is None:
                return "There's no finished song to merge tracks in."
            midi = pretty_midi.PrettyMIDI(str(job.midi_path))
            try:
                merged = merge_tracks(midi, positions)
            except MergeProblem as problem:
                return str(problem)
            midi.write(str(job.midi_path))
            report = job.midi_path.with_name(f"{job.midi_path.stem}-report.txt")
            report.write_text(format_run_report(midi) + "\n")
            job.tracks = track_list(midi)
            job.steps.append(merged)
            if job.answer_key and job.answer_key.is_file():
                job.accuracy = accuracy_against_key(job.answer_key, job.midi_path)
            job.opened_in_fl = self.open_midi(job.midi_path)
        return None

    def run(self, job: Job, audio: bytes) -> None:
        try:
            with tempfile.TemporaryDirectory() as folder:
                song = Path(folder) / job.song
                song.write_bytes(audio)
                midi_path = self.output_dir / f"{song.stem}.mid"
                midi = self.transcribe_song(song, midi_path, job.steps.append)
            job.tracks = track_list(midi)
            job.midi_path = midi_path
            if job.answer_key and job.answer_key.is_file():
                job.steps.append("Scoring against the original MIDI...")
                job.accuracy = accuracy_against_key(job.answer_key, midi_path)
            job.steps.append("Opening in FL Studio...")
            job.opened_in_fl = self.open_midi(midi_path)
            job.state = "done"
        except SongProblem as problem:  # already says what to do
            job.error = str(problem)
            job.state = "error"
        # Any failure inside the models has to reach the window, or the
        # window would say "working" forever; nothing is hidden, since the
        # error's message (or, if it has none, its kind) is shown.
        except Exception as error:  # noqa: BLE001
            job.error = f"Liszten couldn't finish {job.song}: {str(error) or type(error).__name__}"
            job.state = "error"


def make_handler(engine: Engine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/status":
                self.reply_json(engine.job.to_json())
            elif path == "/library":
                self.reply_json({"songs": [song.to_json() for song in engine.library.values()]})
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            url = urlparse(self.path)
            midi_path = engine.job.midi_path
            sample = url.path.removeprefix("/library/")
            if url.path == "/songs":
                self.receive_song(parse_qs(url.query).get("name", [""])[0])
            elif url.path.startswith("/library/") and sample in engine.library:
                self.reply_started(engine.start_sample(sample))
            elif url.path == "/open-in-fl" and midi_path:
                engine.job.opened_in_fl = engine.open_midi(midi_path)
                self.reply_json(engine.job.to_json())
            elif url.path == "/merge":
                self.merge_tracks()
            elif url.path == "/show-in-finder" and midi_path:
                show_in_finder(midi_path)
                self.reply_json(engine.job.to_json())
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def receive_song(self, filename: str) -> None:
            length = int(self.headers.get("Content-Length", 0))
            if length > MAX_SONG_BYTES:
                problem = "That file is over 500 MB, too big for a song."
            else:
                problem = engine.start(filename, self.rfile.read(length))
            self.reply_started(problem)

        def merge_tracks(self) -> None:
            """Body: {"tracks": [positions in the track list]}."""
            length = int(self.headers.get("Content-Length", 0))
            try:
                positions = json.loads(self.rfile.read(length))["tracks"]
            except (ValueError, KeyError, TypeError):
                positions = None
            if not isinstance(positions, list) or not all(
                type(position) is int for position in positions
            ):
                problem = "Tick the tracks to merge."
            else:
                problem = engine.merge(positions)
            if problem:
                self.reply_json({"error": problem}, HTTPStatus.BAD_REQUEST)
            else:
                self.reply_json(engine.job.to_json())

        def reply_started(self, problem: str | None) -> None:
            if problem:
                self.reply_json({"error": problem}, HTTPStatus.BAD_REQUEST)
            else:
                self.reply_json(engine.job.to_json(), HTTPStatus.ACCEPTED)

        def reply_json(self, body: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
            self.reply(json.dumps(body).encode(), "application/json", status)

        def reply(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass  # the page asks for /status twice a second; don't print each one

    return Handler


def start_engine(engine: Engine) -> ThreadingHTTPServer:
    """Serve the page and engine on a free port, reachable only from this Mac."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> None:
    server = start_engine(Engine(Path("output")))
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Liszten is open in its own window (the page is also at {url})")
    # A fixed size, like a plugin's window; the page is laid out for exactly this.
    webview.create_window(
        "Liszten", url, width=WINDOW_SIZE[0], height=WINDOW_SIZE[1], resizable=False
    )
    webview.start()
    server.shutdown()
