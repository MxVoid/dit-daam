from pathlib import Path

import pytest
from transformers import AutoTokenizer

from ditdaam.models.krea2 import (
    KREA2_PREFIX,
    KREA2_START_IDX,
    KREA2_SUFFIX_TOKENS,
    krea2_prompt_offsets,
)
from ditdaam.models.moss import moss_prompt_offsets
from ditdaam.tokens import word_token_positions

FIX = Path(__file__).parent / "fixtures"
PROMPT = "A dog wearing a red hat, sitting next to a red-brick wall"

needs = pytest.mark.skipif(
    not (FIX / "tok_krea2" / "tokenizer.json").exists(), reason="run scripts/fetch_test_tokenizers.sh"
)


@needs
def test_krea2_offsets_line_up_with_pipeline_tokenization():
    tok = AutoTokenizer.from_pretrained(FIX / "tok_krea2")
    offsets = krea2_prompt_offsets(tok, PROMPT, max_sequence_length=512)
    # the pipeline's own call (pipeline_krea2.get_text_hidden_states)
    ids = tok(KREA2_PREFIX + PROMPT, truncation=True, padding="max_length",
              max_length=512 + KREA2_START_IDX - KREA2_SUFFIX_TOKENS).input_ids[KREA2_START_IDX:]
    pos = word_token_positions(PROMPT, offsets, ["dog", "hat", "red"])
    assert tok.decode([ids[p] for p in pos["dog"]]).strip() == "dog"
    assert tok.decode([ids[p] for p in pos["hat"]]).strip() == "hat"
    assert [tok.decode([ids[p]]).strip() for p in pos["red"]] == ["red", "red"]
    # prompt tokens start right after the dropped 34-token system prefix
    assert offsets[0] is not None and offsets[0][0] == 0


@needs
def test_moss_offsets_line_up_with_pipeline_tokenization():
    tok = AutoTokenizer.from_pretrained(FIX / "tok_moss")
    offsets = moss_prompt_offsets(tok, PROMPT)
    formatted = tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=True)
    ids = tok(formatted, truncation=True, max_length=4096).input_ids
    assert len(offsets) == len(ids)
    pos = word_token_positions(PROMPT, offsets, ["dog", "wall"])
    assert tok.decode([ids[p] for p in pos["dog"]]).strip() == "dog"
    assert tok.decode([ids[p] for p in pos["wall"]]).strip() == "wall"
    # template tokens carry no span
    assert offsets[0] is None and offsets[-1] is None


@needs
@pytest.mark.parametrize("prompt", ["user", "im", "a", "  a dog  ", "  user  "])
def test_moss_marks_only_user_content(prompt):
    tok = AutoTokenizer.from_pretrained(FIX / "tok_moss")
    offsets = moss_prompt_offsets(tok, prompt)
    formatted = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=True)
    ids = tok(formatted).input_ids
    selected = [i for i, off in enumerate(offsets) if off is not None]
    assert selected[0] == 3
    assert tok.decode([ids[i] for i in selected]) == prompt.strip()
    assert prompt[offsets[selected[0]][0]:offsets[selected[-1]][1]] == prompt.strip()
