from pathlib import Path

import pytest

from ditdaam.align import context_offsets, piece_offsets, token_pieces, word_positions

FIX = Path(__file__).parent / "fixtures"
PROMPT = "A dog wearing a red hat, sitting next to a red-brick wall"
KREA_TEMPLATE = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
MOSS_TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"

needs = pytest.mark.skipif(
    not (FIX / "tok_krea2" / "tokenizer.json").exists(), reason="run scripts/fetch_test_tokenizers.sh"
)


def test_token_pieces_join_back_to_the_text():
    vocab = {1: "a ", 2: "dog", 3: " runs"}
    decode = lambda ids: "".join(vocab[i] for i in ids)
    assert token_pieces(decode, [1, 2, 3]) == ["a ", "dog", " runs"]


def test_token_pieces_give_a_split_character_to_the_token_that_completes_it():
    raw = {1: b"hi ", 2: "\U0001F436".encode()[:2], 3: "\U0001F436".encode()[2:], 4: b"!"}
    decode = lambda ids: b"".join(raw[i] for i in ids).decode("utf-8", errors="replace")
    assert token_pieces(decode, [1, 2, 3, 4]) == ["hi ", "", "\U0001F436", "!"]


def test_token_pieces_treat_non_token_entries_as_empty():
    decode = lambda ids: "x" * len(ids)
    assert token_pieces(decode, [1, {"type": "image"}, 2]) == ["x", "", "x"]


def test_piece_offsets_cover_only_the_prompt():
    pieces = ["<s>", "user:", " a", " dog", " runs", "</s>"]
    assert piece_offsets(pieces, "a dog runs") == [None, None, (0, 1), (1, 5), (5, 10), None]


def test_piece_offsets_fall_back_to_stripped_and_case_insensitive_matches():
    assert piece_offsets(["A", " Dog"], " a dog ") == [(1, 2), (2, 6)]  # spans index the prompt as given
    assert piece_offsets(["cat"], "a dog") is None


def test_context_offsets_drop_a_template_prefix_or_add_tokens_before_the_prompt():
    offsets = [None, None, (0, 1), (1, 5)]
    assert context_offsets(offsets, 2) == [(0, 1), (1, 5)]
    assert context_offsets(offsets, 6) == [None, None] + offsets  # e.g. reference-image tokens in the user turn
    assert context_offsets(offsets, 4) == offsets


def test_a_prompt_that_also_occurs_in_the_template_is_found_where_it_was_inserted():
    pieces = ["system: color and background", "\nuser\n", "background", "\nend"]
    template = "system: color and background\nuser\n\nend"
    assert piece_offsets(pieces, "background", template) == [None, None, (0, 10), None]
    assert piece_offsets(pieces, "background")[0] is not None  # without the template: the first match


def test_word_positions_report_missing_words_and_keep_the_rest():
    offsets = [(0, 1), (1, 5), (5, 10)]
    found, missing = word_positions("a dog runs", offsets, ["dog", "cat", "runs"])
    assert found == {"dog": [1], "runs": [2]} and missing == ["cat"]


@needs
def test_krea2_template_as_comfyui_feeds_it():
    """ComfyUI tokenises the whole template and drops the first 34 tokens from the encoder output."""
    from transformers import AutoTokenizer

    from ditdaam.models.krea2 import krea2_prompt_offsets

    tok = AutoTokenizer.from_pretrained(FIX / "tok_krea2")
    ids = tok(KREA_TEMPLATE.format(PROMPT)).input_ids
    pieces = token_pieces(lambda i: tok.decode(i, clean_up_tokenization_spaces=False), ids)
    offsets = context_offsets(piece_offsets(pieces, PROMPT), len(ids) - 34)
    found, missing = word_positions(PROMPT, offsets, ["dog", "hat", "red"])
    reference = krea2_prompt_offsets(tok, PROMPT)
    n_prompt = sum(o is not None for o in reference)
    assert missing == [] and offsets[:n_prompt] == reference[:n_prompt]
    assert [tok.decode([ids[34 + p]]).strip() for p in found["red"]] == ["red", "red"]


@needs
def test_moss_template_as_comfyui_feeds_it():
    from transformers import AutoTokenizer

    from ditdaam.models.moss import moss_prompt_offsets

    tok = AutoTokenizer.from_pretrained(FIX / "tok_moss")
    ids = tok(MOSS_TEMPLATE.format(PROMPT)).input_ids
    pieces = token_pieces(lambda i: tok.decode(i, clean_up_tokenization_spaces=False), ids)
    offsets = context_offsets(piece_offsets(pieces, PROMPT), len(ids))
    assert offsets == moss_prompt_offsets(tok, PROMPT)
    found, _ = word_positions(PROMPT, offsets, ["dog"])
    assert tok.decode([ids[p] for p in found["dog"]]).strip() == "dog"


def _tok(name):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(FIX / name)


@needs
@pytest.mark.parametrize("prompt, word", [("background", "background"), ("the objects and background", "objects")])
def test_krea2_prompt_made_of_template_words(prompt, word):
    tok = _tok("tok_krea2")
    ids = tok(KREA_TEMPLATE.format(prompt)).input_ids
    decode = lambda i: tok.decode(i, clean_up_tokenization_spaces=False)
    template = decode(tok(KREA_TEMPLATE.format("")).input_ids)
    offsets = context_offsets(piece_offsets(token_pieces(decode, ids), prompt, template), len(ids) - 34)
    found, missing = word_positions(prompt, offsets, [word])
    assert missing == [] and decode([ids[34 + p] for p in found[word]]).strip() == word


@needs
def test_aitk_krea2_offsets_put_the_prompt_after_reference_image_tokens():
    from types import SimpleNamespace

    from ditdaam.aitk import krea2_offsets

    sd = SimpleNamespace(tokenizer=_tok("tok_krea2"))
    n = len(sd.tokenizer(KREA_TEMPLATE.format(PROMPT)).input_ids) - 34  # prompt + 5 suffix tokens
    plain = krea2_offsets(sd, PROMPT, n)
    assert plain[-5:] == [None] * 5 and plain[0] is not None
    assert krea2_offsets(sd, PROMPT, n + 40) == [None] * 40 + plain  # 40 vision tokens ahead of the prompt
    found, missing = word_positions("background", krea2_offsets(sd, "background", 6), ["background"])
    assert missing == [] and found["background"] == [0]
