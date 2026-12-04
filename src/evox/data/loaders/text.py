"""Text modality loader for EVOX-AI."""

import codecs
from pathlib import Path


class TextLoadError(RuntimeError):
    """Raised when a text file or inline text payload is missing, unreadable, or empty."""


def load_text(
    *,
    path: str | Path | None = None,
    inline_text: str | None = None,
    encoding: str = "utf-8",
) -> str:
    """Load text from a file path or validate an inline text string.

    Args:
        path: Optional path to a UTF-8 encoded text file.
        inline_text: Optional inline text string.
        encoding: Text encoding used when reading ``path``.

    Returns:
        Validated non-empty text string.

    Raises:
        TextLoadError: If neither or both inputs are missing, file cannot be
            decoded as UTF-8, or the resulting text is empty/whitespace-only.
    """
    if path is None and inline_text is None:
        raise TextLoadError("Either 'path' or 'inline_text' must be provided.")
    if not isinstance(encoding, str) or not encoding.strip():
        raise TextLoadError("'encoding' must be a non-empty codec name.")
    try:
        codecs.lookup(encoding)
    except LookupError as exc:
        raise TextLoadError(f"Unsupported text encoding {encoding!r}.") from exc

    if path is not None:
        text_path = Path(path)
        if not text_path.is_file():
            raise TextLoadError(f"Text file not found: '{text_path}'.")
        try:
            content = text_path.read_text(encoding=encoding)
        except (LookupError, UnicodeDecodeError, OSError) as exc:
            raise TextLoadError(
                f"Failed to read text from '{text_path}' using encoding {encoding!r}: {exc}"
            ) from exc
    else:
        if not isinstance(inline_text, str):
            raise TextLoadError("'inline_text' must be a string.")
        content = inline_text

    if not content.strip():
        raise TextLoadError("Text content is empty or whitespace-only.")

    return content
