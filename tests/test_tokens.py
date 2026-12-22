import pytest

from ditdaam.tokens import WordNotFound, word_token_positions

PROMPT = "a dog wearing a red hat"
# Offsets as a byte-level BPE tokenizer reports them (leading space belongs to the token).
# Index 0 is a template token (no prompt span), the last one is a suffix token.
OFFSETS = [None, (0, 1), (1, 5), (5, 13), (13, 15), (15, 19), (19, 23), None]


def test_single_words():
    pos = word_token_positions(PROMPT, OFFSETS, ["dog", "hat"])
    assert pos == {"dog": [2], "hat": [6]}


def test_repeated_word_collects_every_occurrence():
    assert word_token_positions(PROMPT, OFFSETS, ["a"])["a"] == [1, 4]


def test_case_insensitive_and_phrase():
    pos = word_token_positions(PROMPT, OFFSETS, ["Red Hat"])
    assert pos == {"Red Hat": [5, 6]}


def test_no_partial_word_matches():
    prompt = "that hat"
    offsets = [(0, 4), (4, 8)]
    assert word_token_positions(prompt, offsets, ["hat"]) == {"hat": [1]}


def test_word_split_into_subword_tokens():
    prompt = "a capybara"
    offsets = [(0, 1), (1, 5), (5, 8), (8, 10)]  # " cap", "yb", "ara"
    assert word_token_positions(prompt, offsets, ["capybara"]) == {"capybara": [1, 2, 3]}


def test_missing_word_raises_with_helpful_message():
    with pytest.raises(WordNotFound, match="cat"):
        word_token_positions(PROMPT, OFFSETS, ["cat"])


def test_word_cut_off_by_truncation_raises():
    # tokenizer truncated the prompt after "dog"
    offsets = [(0, 1), (1, 5)]
    with pytest.raises(WordNotFound, match="truncat"):
        word_token_positions(PROMPT, offsets, ["hat"])
