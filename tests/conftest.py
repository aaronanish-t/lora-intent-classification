import pytest


class FakeTokenizer:
    """Whitespace tokenizer with the bits of the Hugging Face API the code uses."""

    eos_token_id = 1
    pad_token_id = 0

    def __init__(self):
        self.vocab = {"<pad>": 0, "<eos>": 1}

    def _id(self, word: str) -> int:
        return self.vocab.setdefault(word, len(self.vocab))

    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": [self._id(w) for w in text.split()]}

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        body = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return body + ("<assistant>" if add_generation_prompt else "")


@pytest.fixture
def tok():
    return FakeTokenizer()
