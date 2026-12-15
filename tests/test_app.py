"""The app's engine, with a stand-in for the models so the tests run in a moment."""

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pretty_midi
import pytest

from liszten.app import Engine, SampleSong, merge_tracks, start_engine
from liszten.errors import MergeProblem, SongProblem


def fake_transcribe(song: Path, midi_path: Path, progress) -> pretty_midi.PrettyMIDI:
    progress("Separating instruments...")
    midi = pretty_midi.PrettyMIDI()
    bass = pretty_midi.Instrument(program=33, name="Bass")
    bass.notes = [pretty_midi.Note(90, 40, 0.0, 0.5), pretty_midi.Note(90, 43, 0.5, 1.0)]
    midi.instruments.append(bass)
    midi_path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(midi_path))
    return midi


def track(name: str, program: int, notes: list[tuple[int, float]], is_drum=False):
    """A track whose notes have these pitches and start times, each a quarter second long."""
    instrument = pretty_midi.Instrument(program=program, name=name, is_drum=is_drum)
    instrument.notes = [pretty_midi.Note(90, pitch, start, start + 0.25) for pitch, start in notes]
    return instrument


def split_part_midi() -> pretty_midi.PrettyMIDI:
    """One part split over Soprano Sax and Trumpet, as Liszten does with challenge's Pad."""
    midi = pretty_midi.PrettyMIDI()
    midi.instruments = [
        track("Bass", 33, [(40, 0.0)]),
        track("Soprano Sax", 64, [(72, 0.0), (74, 0.5), (76, 1.0)]),
        track("Trumpet", 56, [(77, 1.5), (76, 1.0)]),  # one note also on Soprano Sax
        track("Drums", 0, [(36, 0.0)], is_drum=True),
    ]
    return midi


def split_part_transcribe(song: Path, midi_path: Path, progress) -> pretty_midi.PrettyMIDI:
    midi = split_part_midi()
    midi_path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(midi_path))
    return midi


def broken_transcribe(song: Path, midi_path: Path, progress) -> pretty_midi.PrettyMIDI:
    progress("Separating instruments...")
    raise RuntimeError("no audio stream found")


def silent_transcribe(song: Path, midi_path: Path, progress) -> pretty_midi.PrettyMIDI:
    progress("Separating instruments...")
    raise SongProblem(f"No music heard in {song.name}.")


def nameless_failure(song: Path, midi_path: Path, progress) -> pretty_midi.PrettyMIDI:
    raise EOFError  # some audio decoders fail with no message at all


@pytest.fixture
def opened():
    return []


def serve(tmp_path: Path, opened: list, transcribe=fake_transcribe, library=()) -> str:
    engine = Engine(tmp_path, transcribe, lambda path: opened.append(path) or True, list(library))
    server = start_engine(engine)
    return f"http://127.0.0.1:{server.server_address[1]}"


def request(url: str, data: bytes | None = None) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data)) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def wait_until_finished(url: str) -> dict:
    for _ in range(100):
        status = request(f"{url}/status")[1]
        if status["state"] != "working":
            return status
        time.sleep(0.02)
    raise AssertionError("still working after 2 seconds")


def test_page_loads(tmp_path, opened):
    with urllib.request.urlopen(serve(tmp_path, opened)) as response:
        assert "Drop a song here" in response.read().decode()


def test_dropped_song_is_transcribed_and_opened_in_fl(tmp_path, opened):
    url = serve(tmp_path, opened)
    code, _ = request(f"{url}/songs?name=Sneaky%20Snitch.mp3", b"fake audio")
    assert code == 202

    status = wait_until_finished(url)
    assert status["state"] == "done"
    assert status["steps"] == ["Separating instruments...", "Opening in FL Studio..."]
    assert status["tracks"] == [{"name": "Bass", "notes": 2}]
    assert status["midi"] == "Sneaky Snitch.mid"
    assert status["openedInFl"]
    assert status["accuracy"] is None  # a song of your own has no answer key
    assert opened == [tmp_path / "Sneaky Snitch.mid"]


def test_file_that_isnt_audio_is_turned_down(tmp_path, opened):
    url = serve(tmp_path, opened)
    code, body = request(f"{url}/songs?name=notes.txt", b"hello")
    assert code == 400
    assert "can't read notes.txt" in body["error"]
    assert request(f"{url}/status")[1]["state"] == "idle"


def test_song_name_cant_point_outside_the_output_folder(tmp_path, opened):
    url = serve(tmp_path / "output", opened)
    request(f"{url}/songs?name=../../escape.wav", b"fake audio")
    wait_until_finished(url)
    assert opened == [tmp_path / "output" / "escape.mid"]


def test_failure_in_the_models_shows_as_an_error(tmp_path, opened):
    url = serve(tmp_path, opened, broken_transcribe)
    request(f"{url}/songs?name=song.wav", b"fake audio")
    status = wait_until_finished(url)
    assert status["state"] == "error"
    assert "no audio stream found" in status["error"]
    assert status["steps"] == ["Separating instruments..."]
    assert opened == []


def test_problem_with_the_song_shows_its_own_message(tmp_path, opened):
    url = serve(tmp_path, opened, silent_transcribe)
    request(f"{url}/songs?name=silence.wav", b"fake audio")
    status = wait_until_finished(url)
    assert status["state"] == "error"
    assert status["error"] == "No music heard in silence.wav."
    assert opened == []  # nothing to open in FL


def test_failure_with_no_message_still_says_what_went_wrong(tmp_path, opened):
    url = serve(tmp_path, opened, nameless_failure)
    request(f"{url}/songs?name=song.wav", b"fake audio")
    status = wait_until_finished(url)
    assert status["error"] == "Liszten couldn't finish song.wav: EOFError"


def write_answer_key(path: Path) -> Path:
    """An original MIDI whose bass starts with fake_transcribe's but has one pitch wrong,
    and a lead that fake_transcribe never finds."""
    midi = pretty_midi.PrettyMIDI()
    bass = pretty_midi.Instrument(program=33, name="Bass")
    bass.notes = [pretty_midi.Note(90, 40, 0.0, 0.5), pretty_midi.Note(90, 45, 0.5, 1.0)]
    lead = pretty_midi.Instrument(program=0, name="Lead")
    lead.notes = [pretty_midi.Note(90, 72, 3.0, 3.5), pretty_midi.Note(90, 74, 4.0, 4.5)]
    midi.instruments.extend([bass, lead])
    midi.write(str(path))
    return path


def sample_library(tmp_path: Path) -> list[SampleSong]:
    on_this_mac = tmp_path / "Sneaky Snitch.mp3"
    on_this_mac.write_bytes(b"fake audio")
    answer_key = write_answer_key(tmp_path / "Sneaky Snitch.mid")
    return [
        SampleSong(
            "sneaky-snitch",
            "Sneaky Snitch",
            "Kevin MacLeod",
            "The melody.",
            on_this_mac,
            answer_key,
        ),
        SampleSong("gone", "Gone", "Someone", "Nothing.", tmp_path / "missing.wav"),
    ]


def test_library_lists_its_songs_and_which_are_on_this_mac(tmp_path, opened):
    url = serve(tmp_path / "output", opened, library=sample_library(tmp_path))
    code, body = request(f"{url}/library")
    assert code == 200
    assert [(song["id"], song["available"]) for song in body["songs"]] == [
        ("sneaky-snitch", True),
        ("gone", False),
    ]
    assert body["songs"][0]["listenFor"] == "The melody."


def test_sample_song_is_transcribed_and_opened_in_fl(tmp_path, opened):
    url = serve(tmp_path / "output", opened, library=sample_library(tmp_path))
    code, _ = request(f"{url}/library/sneaky-snitch", b"")
    assert code == 202

    status = wait_until_finished(url)
    assert status["state"] == "done"
    assert status["song"] == "Sneaky Snitch.mp3"
    assert opened == [tmp_path / "output" / "Sneaky Snitch.mid"]


def test_sample_song_is_scored_against_its_answer_key(tmp_path, opened):
    url = serve(tmp_path / "output", opened, library=sample_library(tmp_path))
    request(f"{url}/library/sneaky-snitch", b"")

    status = wait_until_finished(url)
    assert "Scoring against the original MIDI..." in status["steps"]
    accuracy = status["accuracy"]
    # Both bass notes start on time, but only one has the right pitch.
    assert accuracy["parts"] == [
        {
            "part": "1. Bass",
            "track": "1. Bass",
            "rhythmic": 1.0,
            "melodic": 0.5,
            "done": False,
        },
        {"part": "2. Lead", "track": None, "rhythmic": 0.0, "melodic": 0.0, "done": False},
    ]
    assert accuracy["targets"] == {"rhythmic": 0.95, "melodic": 0.90}
    assert accuracy["unmatchedTracks"] == []
    assert accuracy["trackCount"] == {"liszten": 1, "key": 2}


def test_sample_song_missing_from_this_mac_is_turned_down(tmp_path, opened):
    url = serve(tmp_path / "output", opened, library=sample_library(tmp_path))
    code, body = request(f"{url}/library/gone", b"")
    assert code == 400
    assert body["error"] == "Gone isn't on this Mac. Drop a song of your own instead."
    assert request(f"{url}/status")[1]["state"] == "idle"


def test_unknown_sample_song_is_not_found(tmp_path, opened):
    url = serve(tmp_path / "output", opened, library=sample_library(tmp_path))
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(urllib.request.Request(f"{url}/library/../songs", data=b""))
    assert error.value.code == 404


def test_merge_keeps_the_busiest_tracks_name_and_each_note_once():
    midi = split_part_midi()
    merged = merge_tracks(midi, [2, 1])
    assert merged == "Merged Trumpet into Soprano Sax"
    assert [instrument.name for instrument in midi.instruments] == ["Bass", "Soprano Sax", "Drums"]
    sax = midi.instruments[1]
    assert sax.program == 64
    assert [(note.pitch, note.start) for note in sax.notes] == [
        (72, 0.0),
        (74, 0.5),
        (76, 1.0),
        (77, 1.5),
    ]


@pytest.mark.parametrize(
    ("positions", "problem"),
    [
        ([1], "Tick at least two tracks"),
        ([1, 1], "Tick at least two tracks"),
        ([1, 9], "aren't in this song"),
        ([1, 3], "Drums can't be merged"),
    ],
)
def test_merge_turns_down_what_it_cant_do(positions, problem):
    midi = split_part_midi()
    with pytest.raises(MergeProblem, match=problem):
        merge_tracks(midi, positions)
    assert len(midi.instruments) == 4  # nothing changed


def test_merged_tracks_are_saved_and_reopened_in_fl(tmp_path, opened):
    url = serve(tmp_path, opened, split_part_transcribe)
    request(f"{url}/songs?name=challenge.wav", b"fake audio")
    wait_until_finished(url)

    code, status = request(f"{url}/merge", json.dumps({"tracks": [1, 2]}).encode())
    assert code == 200
    assert status["tracks"] == [
        {"name": "Bass", "notes": 1},
        {"name": "Soprano Sax", "notes": 4},
        {"name": "Drums", "notes": 1},
    ]
    assert status["steps"][-1] == "Merged Trumpet into Soprano Sax"
    saved = pretty_midi.PrettyMIDI(str(tmp_path / "challenge.mid"))
    assert [instrument.name for instrument in saved.instruments] == ["Bass", "Soprano Sax", "Drums"]
    assert "Soprano Sax: 4 notes" in (tmp_path / "challenge-report.txt").read_text()
    assert opened == [tmp_path / "challenge.mid"] * 2  # once when done, again after the merge


def test_merge_is_scored_again_against_the_answer_key(tmp_path, opened):
    library = sample_library(tmp_path)
    url = serve(tmp_path / "output", opened, split_part_transcribe, library)
    request(f"{url}/library/sneaky-snitch", b"")
    assert wait_until_finished(url)["accuracy"]["trackCount"]["liszten"] == 4

    status = request(f"{url}/merge", json.dumps({"tracks": [1, 2]}).encode())[1]
    assert status["accuracy"]["trackCount"]["liszten"] == 3


def test_merge_of_tracks_no_longer_there_is_turned_down(tmp_path, opened):
    url = serve(tmp_path, opened)  # fake_transcribe writes one track
    request(f"{url}/songs?name=song.wav", b"fake audio")
    wait_until_finished(url)
    code, body = request(f"{url}/merge", json.dumps({"tracks": [0, 1]}).encode())
    assert code == 400
    assert body["error"] == "Those tracks aren't in this song. Run it again and try once more."


@pytest.mark.parametrize("body", [b"", b"not json", b'{"tracks": "1,2"}', b'{"tracks": [true]}'])
def test_merge_request_without_tracks_is_turned_down(tmp_path, opened, body):
    url = serve(tmp_path, opened, split_part_transcribe)
    request(f"{url}/songs?name=challenge.wav", b"fake audio")
    wait_until_finished(url)
    code, reply = request(f"{url}/merge", body)
    assert code == 400
    assert reply["error"] == "Tick the tracks to merge."


def test_merge_before_any_song_is_turned_down(tmp_path, opened):
    code, body = request(f"{serve(tmp_path, opened)}/merge", b'{"tracks": [0, 1]}')
    assert code == 400
    assert body["error"] == "There's no finished song to merge tracks in."
