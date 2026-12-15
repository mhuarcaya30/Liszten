"""Fine-tune YourMT3+ on the training songs, and check it on songs it never trains on.

Each training song (see training_data.py) is a Demucs Other stem with the notes
that belong on it. Training shows the model a few 2-second segments at a time
with their right answer and nudges its weights toward it. A few songs are held
out: the model never trains on them, so their loss shows whether it is
learning instruments in general or only memorizing the training songs.

Liszten keeps using the original model; the fine-tuned weights are saved in
the cache, never in git, until a fine-tuned model passes its done line.
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf
import torch

from liszten.instruments import download_checkpoint, load_model, notes_to_tokens, segment_seconds

DATA_DIR = Path.home() / ".cache" / "liszten" / "training-data"
OUTPUT_PATH = Path.home() / ".cache" / "liszten" / "yourmt3-finetuned.ckpt"
HELD_OUT_SONGS = 10  # about 200 segments: enough to tell learning from noise
BATCH_SIZE = 4  # segments per training step: about 0.4 s and 9 GB on the Mac's GPU
LEARNING_RATE = 1e-5  # small, to adjust the trained model rather than overwrite it
MAX_GRADIENT_NORM = 1.0  # caps one bad batch's pull on the weights
EVAL_EVERY = 100  # steps
TRAIN_SAMPLE_SEGMENTS = 64  # training segments measured alongside the held-out ones
SEED = 0
# The half of the model that hears the audio. --decoder-only leaves it as
# trained, so only the half that writes notes and instrument names learns: the
# full fine-tune (2026-12-08) learned the training soundfonts but forgot real
# recordings' instruments.
LISTENING_PARTS = ("spectrogram", "pre_encoder", "encoder")


@dataclass
class Song:
    name: str
    segments: torch.Tensor  # (n, 1, samples): the Other stem, one 2-second segment per row
    tokens: torch.Tensor  # (n, 1, length): the notes each segment should be heard as


def load_song(folder: Path) -> Song:
    """A training song's Other stem cut into segments, with each segment's tokens."""
    audio, sample_rate = sf.read(folder / "other.wav", dtype="float32")
    labels = json.loads((folder / "labels.json").read_text())
    notes = {
        int(program): [pretty_midi.Note(100, pitch, start, end) for pitch, start, end in notes]
        for program, notes in labels["notes"].items()
    }
    length = round(segment_seconds() * sample_rate)
    count = -(-len(audio) // length)  # segments, rounding up
    padded = np.zeros(count * length, dtype="float32")
    padded[: len(audio)] = audio
    tokens = notes_to_tokens(notes, count)
    return Song(
        folder.name,
        torch.from_numpy(padded.reshape(count, 1, length)),
        torch.from_numpy(tokens.astype("int64")),
    )


def split_songs(folders: list[Path], held_out: int) -> tuple[list[Path], list[Path]]:
    """Training and held-out songs: the last `held_out` by name are held out."""
    ordered = sorted(folders, key=lambda folder: folder.name)
    if len(ordered) <= held_out:
        raise ValueError(f"Need more than {held_out} songs, found {len(ordered)}")
    return ordered[:-held_out], ordered[-held_out:]


def stack(songs: list[Song]) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.cat([song.segments for song in songs]), torch.cat([song.tokens for song in songs])


def trainable_model(device: torch.device):
    """The YMT3+ model, ready to train on this Mac.

    Two changes from how YourMT3 trains, both needed on this PyTorch version:
    the model's training-only compiled code path runs uncompiled (the same
    computation), and its spectrogram runs on the CPU.
    """
    model = load_model(download_checkpoint(print))
    for module in model.modules():
        if hasattr(module, "_forward_no_compile"):
            module._forward_compile = module._forward_no_compile
    model.to(device)
    model.spectrogram = SpectrogramOnCpu(model.spectrogram.to("cpu"), device)
    return model


class SpectrogramOnCpu(torch.nn.Module):
    def __init__(self, spectrogram: torch.nn.Module, device: torch.device):
        super().__init__()
        self.spectrogram = spectrogram
        self.device = device

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return self.spectrogram(audio.cpu()).to(self.device)


def freeze_listening_parts(model: torch.nn.Module) -> int:
    """Keep the parts that hear the audio as trained; say how many weights still learn."""
    for name, part in model.named_children():
        if name in LISTENING_PARTS:
            part.requires_grad_(False)
    return sum(weight.numel() for weight in model.parameters() if weight.requires_grad)


def start_training_step(model: torch.nn.Module, decoder_only: bool) -> None:
    """Training mode, except frozen listening parts, which hear as they do in Liszten (no dropout)."""
    model.train()
    if decoder_only:
        for name, part in model.named_children():
            if name in LISTENING_PARTS:
                part.eval()


def saved_weights(model) -> dict[str, torch.Tensor]:
    """The model's weights under their original names, so load_model can read them."""
    wrapped = "spectrogram.spectrogram."
    return {
        ("spectrogram." + key[len(wrapped) :] if key.startswith(wrapped) else key): value.cpu()
        for key, value in model.state_dict().items()
    }


def mean_loss(model, segments: torch.Tensor, tokens: torch.Tensor, device: torch.device) -> float:
    """The model's loss on these segments, averaged, without training on them."""
    model.eval()
    total = 0.0
    with torch.no_grad():
        for first in range(0, len(segments), BATCH_SIZE):
            batch = slice(first, first + BATCH_SIZE)
            loss = model(segments[batch], tokens[batch].to(device))["loss"]
            total += loss.item() * len(segments[batch])
    return total / len(segments)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YourMT3+ on Liszten's training songs.")
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="folder of training songs")
    parser.add_argument("--steps", type=int, default=600, help="training steps")
    parser.add_argument(
        "--out", type=Path, default=OUTPUT_PATH, help="where to save the best weights"
    )
    parser.add_argument(
        "--decoder-only",
        action="store_true",
        help="train only the half that writes notes; keep the half that hears the audio as is",
    )
    args = parser.parse_args()

    folders = [folder for folder in args.data.iterdir() if (folder / "labels.json").is_file()]
    train_folders, held_out_folders = split_songs(folders, HELD_OUT_SONGS)
    print(f"{len(train_folders)} training songs, held out: {[f.name for f in held_out_folders]}")
    train_segments, train_tokens = stack([load_song(folder) for folder in train_folders])
    held_segments, held_tokens = stack([load_song(folder) for folder in held_out_folders])
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(train_segments), TRAIN_SAMPLE_SEGMENTS, replace=False)
    print(f"{len(train_segments)} training segments, {len(held_segments)} held out")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = trainable_model(device)
    if args.decoder_only:
        learning = freeze_listening_parts(model)
        print(f"Decoder only: {learning / 1e6:.1f}M weights learn, the listening half stays as is")
    learning_weights = [weight for weight in model.parameters() if weight.requires_grad]
    optimizer = torch.optim.AdamW(learning_weights, lr=LEARNING_RATE)

    def measure(step: int) -> float:
        held = mean_loss(model, held_segments, held_tokens, device)
        train = mean_loss(model, train_segments[sample], train_tokens[sample], device)
        print(
            f"step {step:5d}: held-out loss {held:.4f}, training-songs loss {train:.4f}", flush=True
        )
        log.append({"step": step, "held_out": held, "train": train})
        return held

    log: list[dict] = []
    best = measure(0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for step in range(1, args.steps + 1):
        start_training_step(model, args.decoder_only)
        batch = rng.choice(len(train_segments), BATCH_SIZE, replace=False)
        loss = model(train_segments[batch], train_tokens[batch].to(device))["loss"]
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(learning_weights, MAX_GRADIENT_NORM)
        optimizer.step()
        if step % EVAL_EVERY == 0 or step == args.steps:
            held = measure(step)
            if held < best:
                best = held
                torch.save(
                    {"state_dict": saved_weights(model), "step": step, "held_out_loss": held},
                    args.out,
                )
    minutes = (time.time() - started) / 60
    args.out.with_suffix(".log.json").write_text(json.dumps(log, indent=2) + "\n")
    print(
        f"Done in {minutes:.1f} min. Best held-out loss {best:.4f} (start {log[0]['held_out']:.4f})."
    )
    if best < log[0]["held_out"]:
        print(f"Best weights: {args.out}")
    else:
        print("Held-out loss never went below where it started; nothing saved.")


if __name__ == "__main__":
    main()
