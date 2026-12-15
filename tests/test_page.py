"""The app's page in a real browser (WebKit, as in the app window), with stand-in models.

Needs WebKit for Playwright, downloaded once with `uv run playwright install webkit`.
"""

import threading
from pathlib import Path

import pretty_midi
import pytest
from playwright.sync_api import Page, expect, sync_playwright
from test_app import fake_transcribe, sample_library, split_part_transcribe

from liszten.app import Engine, start_engine

LOST_CONTACT = "Lost contact with Liszten. Restart the app."


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        browser = playwright.webkit.launch()
        yield browser
        browser.close()


@pytest.fixture
def page(browser):
    page = browser.new_page()
    yield page
    page.close()


def choose_song(page: Page, tmp_path: Path, name: str) -> None:
    song = tmp_path / name
    song.write_bytes(b"fake audio")
    page.set_input_files("#file-input", song)


def test_chosen_song_shows_its_tracks(page, tmp_path):
    opened = []
    server = start_engine(
        Engine(tmp_path / "output", fake_transcribe, lambda path: opened.append(path) or True)
    )
    page.goto(f"http://127.0.0.1:{server.server_address[1]}/")

    choose_song(page, tmp_path, "Sneaky Snitch.mp3")

    expect(page.locator("#tracks li")).to_have_text(["Bass2 notes"])
    expect(page.locator("#fl-note")).to_have_text("Opened Sneaky Snitch.mid in FL Studio.")
    expect(page.locator("#error")).to_be_hidden()
    server.shutdown()
    server.server_close()


def test_engine_going_away_mid_song_shows_lost_contact(page, tmp_path):
    release = threading.Event()

    def slow_transcribe(song: Path, midi_path: Path, progress) -> pretty_midi.PrettyMIDI:
        progress("Separating instruments...")
        release.wait(timeout=10)
        raise RuntimeError("stopped")

    server = start_engine(Engine(tmp_path / "output", slow_transcribe, lambda path: True))
    page.goto(f"http://127.0.0.1:{server.server_address[1]}/")
    choose_song(page, tmp_path, "song.wav")
    expect(page.locator("#steps li.current")).to_have_text("Separating instruments...")

    # The fault: the engine stops answering and its port closes, as when
    # Liszten is quit while the page is open in a browser tab.
    server.shutdown()
    server.server_close()

    expect(page.locator("#error")).to_have_text(LOST_CONTACT, timeout=2000)
    # The steps stay up to show where it stopped, but nothing still spins.
    expect(page.locator("#steps li")).to_have_text(["Separating instruments..."])
    expect(page.locator("#steps li.current")).to_have_count(0)
    release.set()


def test_sample_song_runs_with_one_click(page, tmp_path):
    opened = []
    engine = Engine(
        tmp_path / "output",
        fake_transcribe,
        lambda path: opened.append(path) or True,
        sample_library(tmp_path),
    )
    server = start_engine(engine)
    page.goto(f"http://127.0.0.1:{server.server_address[1]}/")

    samples = page.locator("#samples li")
    expect(samples).to_have_count(2)
    expect(samples.nth(0)).to_contain_text("Sneaky Snitch")
    expect(samples.nth(1).get_by_role("button")).to_have_text("Not on this Mac")
    expect(samples.nth(1).get_by_role("button")).to_be_disabled()

    samples.nth(0).get_by_role("button", name="Run").click()

    expect(page.locator("#tracks li")).to_have_text(["Bass2 notes"])
    expect(page.locator("#fl-note")).to_have_text("Opened Sneaky Snitch.mid in FL Studio.")
    expect(page.locator("#accuracy-rows tr")).to_have_text(
        ["1. Bass1. Bass100.0%50.0%", "2. Leadno track——"]
    )
    expect(page.locator("#accuracy-summary")).to_contain_text("Tracks: Liszten 1, original 2.")
    # Tracks show first; the Accuracy tab switches to the scores.
    expect(page.locator("#tracks-panel")).to_be_visible()
    page.locator("#tab-accuracy").click()
    expect(page.locator("#accuracy")).to_be_visible()
    expect(page.locator("#tracks-panel")).to_be_hidden()
    assert opened == [tmp_path / "output" / "Sneaky Snitch.mid"]
    server.shutdown()
    server.server_close()


def test_what_liszten_noticed_goes_under_details(page, tmp_path):
    def chatty_transcribe(song: Path, midi_path: Path, progress) -> pretty_midi.PrettyMIDI:
        progress("Separating instruments...")
        progress("Piano: not heard in this song, so its track is left out")
        progress("Telling the instruments in Other apart...")
        progress("Other: heard Pizzicato Strings (546 notes), Soprano Sax (93 notes)")
        progress("Tempo: 86.99 BPM; notes snapped to 16th notes and triplets")
        return fake_transcribe(song, midi_path, lambda step: None)

    server = start_engine(Engine(tmp_path / "output", chatty_transcribe, lambda path: True, []))
    page.goto(f"http://127.0.0.1:{server.server_address[1]}/")
    choose_song(page, tmp_path, "Sneaky Snitch.mp3")

    expect(page.locator("#steps li")).to_have_text(
        [
            "Separating instruments...",
            "Telling the instruments in Other apart...",
            "Tempo: 86.99 BPM; notes snapped to 16th notes and triplets",
            "Opening in FL Studio...",
        ]
    )
    # Once done, the steps fold into one line with the tempo.
    expect(page.locator("#steps")).to_be_hidden()
    expect(page.locator("#summary")).to_have_text("✓ Finished · Tempo: 86.99 BPM")
    expect(page.locator("#status-text")).to_have_text("Done")
    # A song with no original MIDI has no Accuracy tab.
    expect(page.locator("#tab-accuracy")).to_be_hidden()
    details = page.locator("#details")
    expect(details).to_be_visible()
    expect(details).not_to_have_attribute("open", "")
    expect(page.locator("#detail-lines li")).to_have_count(2)
    page.get_by_text("Details").click()
    expect(page.locator("#detail-lines li").nth(1)).to_be_visible()
    server.shutdown()
    server.server_close()


def test_ticked_tracks_merge_into_one(page, tmp_path):
    opened = []
    server = start_engine(
        Engine(tmp_path / "output", split_part_transcribe, lambda path: opened.append(path) or True)
    )
    page.goto(f"http://127.0.0.1:{server.server_address[1]}/")
    choose_song(page, tmp_path, "challenge.wav")
    expect(page.locator("#tracks li")).to_have_count(4)
    merge = page.locator("#merge")
    expect(merge).to_be_disabled()

    page.get_by_label("Merge Soprano Sax").check()
    expect(merge).to_be_disabled()  # one track alone can't merge
    page.get_by_label("Merge Trumpet").check()
    merge.click()

    expect(page.locator("#tracks li")).to_have_text(
        ["Bass1 notes", "Soprano Sax4 notes", "Drums1 notes"]
    )
    expect(page.locator("#merge-note")).to_have_text("Merged Trumpet into Soprano Sax.")
    expect(merge).to_be_disabled()  # the ticks are cleared
    assert len(opened) == 2
    server.shutdown()
    server.server_close()
