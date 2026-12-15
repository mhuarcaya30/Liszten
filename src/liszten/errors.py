"""Errors Liszten explains to the person using it, kept apart from the models so
the app can recognise them without loading PyTorch."""


class SongProblem(ValueError):
    """Something wrong with the song itself, explained so the person who dropped it can act."""


class MergeProblem(ValueError):
    """Tracks that can't be merged as asked, explained for the person who asked."""
