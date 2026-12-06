from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pypdf

from services import Nexus


class Reasoning:
    """Manages a multi-turn conversation session using a Nexus API client."""

    SYSTEM_PROMPT = (
        "You are a helpful assistant that reasons clearly and answers questions "
        "based on the conversation and any provided context."
    )

    def __init__(
        self,
        client: Nexus | None = None,
        api_key: str | None = None,
        invoke_url: str | None = None,
        stream: bool = True,
        max_usage: int = 100,
        system_prompt: str | None = None,
    ) -> None:
        self.client = client or Nexus(api_key=api_key, invoke_url=invoke_url)
        self.stream = stream
        self.max_usage = max_usage
        self.usage_count = 0
        self.system_prompt = system_prompt or self.SYSTEM_PROMPT
        self.messages: list[dict[str, str]] = self._initial_messages()

    def _initial_messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": self.system_prompt}]

    def has_remaining_usage(self) -> bool:
        return self.usage_count < self.max_usage

    def reset(self) -> None:
        """Clear conversation history while keeping the system prompt."""
        self.messages = self._initial_messages()

    def reply(
        self,
        user_input: str,
        on_chunk: Callable[[str], None] | None = None,
    ) -> str:
        """Send a user message, stream or collect the reply, and update history."""
        cleaned = user_input.strip()
        if not cleaned:
            return "Please enter a message."
        if not self.has_remaining_usage():
            return "Usage limit reached. Please start a new session."

        self.messages.append({"role": "user", "content": cleaned})
        try:
            if self.stream:
                chunks: list[str] = []
                for chunk in self.client.stream_chat(self.messages):
                    chunks.append(chunk)
                    if on_chunk is not None:
                        on_chunk(chunk)
                assistant_reply = "".join(chunks)
            else:
                assistant_reply = self.client.chat(self.messages)
                if on_chunk is not None and assistant_reply:
                    on_chunk(assistant_reply)
        except Exception:
            self.messages.pop()
            raise

        self.usage_count += 1
        self.messages.append({"role": "assistant", "content": assistant_reply})
        return assistant_reply


class ReasoningWithPDF(Reasoning):
    """Multi-turn conversation session grounded in extracted PDF text."""

    DEFAULT_MAX_PDF_CHARS = 24_000

    def __init__(
        self,
        pdf_path: str | Path | None = None,
        max_pdf_chars: int = DEFAULT_MAX_PDF_CHARS,
        **kwargs,
    ) -> None:
        self.max_pdf_chars = max_pdf_chars
        self.pdf_path: Path | None = None
        self.pdf_text: str = ""
        self.pdf_truncated: bool = False
        super().__init__(**kwargs)
        if pdf_path is not None:
            self.load_pdf(pdf_path)

    def _initial_messages(self) -> list[dict[str, str]]:
        messages = super()._initial_messages()
        if self.pdf_text:
            source_name = self.pdf_path.name if self.pdf_path else "document"
            messages.append(
                {
                    "role": "system",
                    "content": f"Context from PDF ({source_name}):\n\n{self.pdf_text}",
                }
            )
        return messages

    def extract_pdf_text(self, pdf_path: str | Path) -> tuple[str, bool]:
        """Extract text from a PDF file, truncating if it exceeds max_pdf_chars."""
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")

        reader = pypdf.PdfReader(path)
        pages = [page.extract_text() or "" for page in reader.pages]
        full_text = "\n\n".join(p.strip() for p in pages if p.strip())

        if len(full_text) > self.max_pdf_chars:
            return full_text[: self.max_pdf_chars], True
        return full_text, False

    def load_pdf(self, pdf_path: str | Path) -> int:
        """Load a PDF into system context (once) without duplicating it across turns."""
        text, truncated = self.extract_pdf_text(pdf_path)
        self.pdf_path = Path(pdf_path)
        self.pdf_text = text
        self.pdf_truncated = truncated

        # Replace any existing PDF system message while preserving chat history.
        non_pdf_messages = [
            m
            for m in self.messages
            if not (m["role"] == "system" and m["content"].startswith("Context from PDF ("))
        ]
        if self.pdf_text:
            pdf_msg = {
                "role": "system",
                "content": f"Context from PDF ({self.pdf_path.name}):\n\n{self.pdf_text}",
            }
            non_pdf_messages.insert(1, pdf_msg)
        self.messages = non_pdf_messages
        return len(self.pdf_text)
