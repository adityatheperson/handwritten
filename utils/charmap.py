"""Character-to-index and index-to-character mapping utilities for MNIST (10 classes)
and EMNIST Balanced (47 classes: digits 0–9, uppercase A–Z, and 11 distinct lowercase letters).
"""

from __future__ import annotations

import numpy as np

MNIST_CHARS: str = "0123456789"
EMNIST_BALANCED_CHARS: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"
EMNIST_BYCLASS_CHARS: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
EMNIST_LETTERS_CHARS: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def get_vocabulary(num_classes: int = 47) -> str:
    """Return the ordered character vocabulary string for a given class count."""
    if num_classes == 10:
        return MNIST_CHARS
    if num_classes == 47:
        return EMNIST_BALANCED_CHARS
    if num_classes == 62:
        return EMNIST_BYCLASS_CHARS
    if num_classes == 26:
        return EMNIST_LETTERS_CHARS
    # Fallback for custom class counts in unit tests
    if num_classes <= len(EMNIST_BYCLASS_CHARS):
        return EMNIST_BYCLASS_CHARS[:num_classes]
    return "".join(chr(33 + i) for i in range(num_classes))


def index_to_char(index: int, num_classes: int = 47) -> str:
    """Convert a class index in ``[0, num_classes - 1]`` to its display character."""
    vocab = get_vocabulary(num_classes)
    if index < 0 or index >= len(vocab):
        return str(index)
    return vocab[index]


def char_to_index(char_or_digit: int | str, num_classes: int = 47) -> int:
    """Convert a character ('0'–'9', 'A'–'Z', 'a'–'z') or integer index to a class index.

    For EMNIST Balanced (47 classes), the 15 lowercase letters whose handwritten shapes
    are indistinguishable from uppercase ('c', 'i', 'j', 'k', 'l', 'm', 'o', 'p', 's',
    'u', 'v', 'w', 'x', 'y', 'z') are merged with their uppercase class indices so any
    English word or alphanumeric string can be synthesized seamlessly.
    """
    if isinstance(char_or_digit, bool):
        raise ValueError(f"Character/digit cannot be a boolean, got {char_or_digit!r}.")

    if isinstance(char_or_digit, (int, np.integer)):
        idx = int(char_or_digit)
        if idx < 0 or idx >= num_classes:
            raise ValueError(
                f"Digit/class index must be between 0 and {num_classes - 1}, got {idx}."
            )
        return idx

    if isinstance(char_or_digit, str):
        s = char_or_digit.strip()
        if len(s) == 0:
            raise ValueError("Character string cannot be empty.")

        vocab = get_vocabulary(num_classes)
        if len(s) == 1:
            if s in vocab:
                return vocab.index(s)
            # In EMNIST Balanced (47 classes) or Letters (26 classes), map merged lowercase to uppercase
            if s.upper() in vocab:
                return vocab.index(s.upper())
            if s.lower() in vocab:
                return vocab.index(s.lower())

        # Also support multi-character labels like "12" or "A (10)" from UI dropdowns
        if " (" in s and s.endswith(")"):
            char_part = s.split(" (", 1)[0]
            if len(char_part) == 1 and char_part in vocab:
                return vocab.index(char_part)

        try:
            idx = int(s)
        except ValueError as exc:
            raise ValueError(
                f"Character {char_or_digit!r} is not supported by the {num_classes}-class vocabulary."
            ) from exc

        if idx < 0 or idx >= num_classes:
            raise ValueError(
                f"Digit/class index must be between 0 and {num_classes - 1}, got {idx}."
            )
        return idx

    raise ValueError(f"Unsupported character/digit type: {type(char_or_digit).__name__}.")


def is_merged_lowercase(ch: str, num_classes: int = 47) -> bool:
    """Return True if ``ch`` is a lowercase letter mapped to an uppercase class in EMNIST Balanced."""
    if num_classes != 47 or len(ch) != 1 or not ch.islower():
        return False
    return ch not in EMNIST_BALANCED_CHARS
