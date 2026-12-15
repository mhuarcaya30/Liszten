"""Liszten: turn a song into MIDI tracks, one per part, for FL Studio.

When the models first load, Basic Pitch and the libraries under it print
notices about optional parts Liszten never uses (TensorFlow, TFLite, ONNX, the
scikit-learn converter) and resampy warns about an old setuptools API. None of
them is a problem, so they're hidden here, before any of those libraries is
imported: every Liszten command imports this package first. Only these exact
notices are hidden; anything else those libraries say still shows.
"""

import logging
import warnings

UNUSED_PARTS_NOTICES = (
    "is not installed. If you plan to use",  # Basic Pitch: TF, TFLite, ONNX, CoreML
    "Disabling scikit-learn conversion API",  # coremltools
)


class HideUnusedPartsNotices(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not any(notice in message for notice in UNUSED_PARTS_NOTICES)


# Basic Pitch logs on the root logger, coremltools on its own.
for logger_name in ("", "coremltools"):
    logging.getLogger(logger_name).addFilter(HideUnusedPartsNotices())
warnings.filterwarnings("ignore", message="pkg_resources is deprecated", category=UserWarning)
