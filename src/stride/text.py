import codecs
import json
import re
from pathlib import Path

from tokenizers import Tokenizer

DEFAULT_SYSTEM_PATTERN = re.compile(r"<\|im_start\|>system\\n(?P<text>[^<{'\\]+)<\|im_end\|>\\n")


class TextError(ValueError):
    pass


def byte_level_alphabet() -> dict[str, int]:
    printable = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    alphabet = {chr(byte): byte for byte in printable}
    remaining = [byte for byte in range(256) if byte not in printable]
    alphabet |= {chr(256 + index): byte for index, byte in enumerate(remaining)}
    return alphabet


def read_default_system(directory: Path) -> str:
    config = json.loads((directory / "tokenizer_config.json").read_text(encoding="utf-8"))
    matches = DEFAULT_SYSTEM_PATTERN.findall(config.get("chat_template", ""))
    if len(matches) != 1:
        raise TextError("the chat template does not define one default system message")
    return matches[0]


class TextCodec:
    def __init__(self, directory: Path):
        self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self._default_system = read_default_system(directory)
        added = self._tokenizer.get_added_tokens_decoder()
        self._control_ids = {token for token, entry in added.items() if entry.special}
        self._added_content = [entry.content for entry in added.values()]
        self._alphabet = byte_level_alphabet()
        mapped_ids = set(self._tokenizer.get_vocab(with_added_tokens=True).values())
        self.mapped_tokens = len(mapped_ids)
        if mapped_ids != set(range(self.mapped_tokens)):
            raise TextError("tokenizer IDs are not contiguous")

    def encode(self, text: str) -> list[int]:
        try:
            text.encode("utf-8")
        except UnicodeEncodeError as error:
            raise TextError("text is not valid Unicode") from error
        return self._tokenizer.encode(text, add_special_tokens=False).ids

    def token_bytes(self, token: int) -> bytes:
        piece = self._tokenizer.id_to_token(token)
        if piece is None:
            raise TextError(f"token ID {token} has no text mapping")
        if token in self._control_ids:
            return b""
        return bytes(self._alphabet[character] for character in piece)

    def render_chat(self, messages: object) -> str:
        if not isinstance(messages, list) or not messages:
            raise TextError("chat must be a nonempty list of messages")
        for message in messages:
            if not isinstance(message, dict) or set(message) != {"role", "content"}:
                raise TextError("each message needs exactly a role and content")
            if not isinstance(message["content"], str):
                raise TextError("message content must be text")
            if any(control in message["content"] for control in self._added_content):
                raise TextError("message content contains a reserved control string")
        roles = [message["role"] for message in messages]
        turns = roles[1:] if roles[0] == "system" else roles
        expected = ["user" if index % 2 == 0 else "assistant" for index in range(len(turns))]
        if turns != expected or len(turns) % 2 == 0:
            raise TextError(
                "messages must be an optional system message, then alternating user and "
                "assistant messages ending with user"
            )
        if roles[0] != "system":
            messages = [{"role": "system", "content": self._default_system}, *messages]
        rendered = "".join(
            f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
            for message in messages
        )
        return rendered + "<|im_start|>assistant\n"


class TextStream:
    def __init__(self, codec: TextCodec, stop_strings: tuple[str, ...] = ()):
        if any(not stop for stop in stop_strings):
            raise TextError("stop strings must not be empty")
        self._codec = codec
        self.mapped_tokens = codec.mapped_tokens
        self._stop_strings = stop_strings
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._held = ""
        self.stopped = False

    def push(self, token: int) -> str:
        if self.stopped:
            raise RuntimeError("the stream already reached a stop string")
        for character in self._decoder.decode(self._codec.token_bytes(token)):
            self._held += character
            matches = [stop for stop in self._stop_strings if self._held.endswith(stop)]
            if matches:
                emitted = self._held[: -max(map(len, matches))]
                self._held = ""
                self.stopped = True
                return emitted
        emitted_length = len(self._held) - self._possible_stop_length()
        emitted, self._held = self._held[:emitted_length], self._held[emitted_length:]
        return emitted

    def finish(self) -> str:
        emitted, self._held = self._held, ""
        return emitted

    def _possible_stop_length(self) -> int:
        longest = max((len(stop) - 1 for stop in self._stop_strings), default=0)
        for length in range(min(longest, len(self._held)), 0, -1):
            if any(stop.startswith(self._held[-length:]) for stop in self._stop_strings):
                return length
        return 0
