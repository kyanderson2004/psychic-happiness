from __future__ import annotations

import argparse
import logging
import sys

from dotenv import load_dotenv

from arc import ReasoningWithPDF
from services import Nexus

HELP_TEXT = """Commands:
  /pdf <path>   Load a PDF file into the conversation context
  /clear        Clear chat history (keeps any loaded PDF)
  /status       Show session usage and active settings
  /help         Show this help message
  /exit         Quit the chatbot (or press Ctrl+C / Ctrl+D)
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive AI Chatbot")
    parser.add_argument("--pdf", help="Optional path to a PDF file to load as context")
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Wait for the complete response instead of streaming tokens",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable model thinking mode (chat_template_kwargs.enable_thinking)",
    )
    parser.add_argument(
        "--max-usage",
        type=int,
        default=100,
        help="Maximum number of turns per session (default: 100)",
    )
    return parser.parse_args()


def handle_command(raw_input: str, bot: ReasoningWithPDF) -> bool:
    """Handle slash commands. Returns False if the chat loop should exit."""
    parts = raw_input.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip().strip('"').strip("'") if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit"):
        print("Goodbye!")
        return False

    if cmd == "/help":
        print(HELP_TEXT)
        return True

    if cmd == "/clear":
        bot.reset()
        print("Conversation history cleared.\n")
        return True

    if cmd == "/status":
        pdf_info = str(bot.pdf_path) if bot.pdf_path else "None"
        print(
            f"Turns used: {bot.usage_count}/{bot.max_usage} | "
            f"Streaming: {bot.stream} | PDF: {pdf_info}\n"
        )
        return True

    if cmd == "/pdf":
        if not arg:
            print("Usage: /pdf <path-to-file.pdf>\n")
            return True
        try:
            chars = bot.load_pdf(arg)
            note = " (truncated to fit context limit)" if bot.pdf_truncated else ""
            print(f"Loaded PDF '{bot.pdf_path.name}' ({chars:,} chars{note}).\n")
        except Exception as exc:
            print(f"Could not load PDF: {exc}\n")
        return True

    print(f"Unknown command: {cmd}. Type /help for available commands.\n")
    return True


def main() -> None:
    load_dotenv()
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    args = parse_args()
    client = Nexus(enable_thinking=args.thinking)

    try:
        client.validate_config()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        bot = ReasoningWithPDF(
            client=client,
            stream=not args.no_stream,
            max_usage=args.max_usage,
            pdf_path=args.pdf,
        )
    except Exception as exc:
        print(f"Startup error: {exc}", file=sys.stderr)
        sys.exit(1)

    print("Interactive AI Chatbot ready! Type /help for commands, /exit to quit.")
    if bot.pdf_path:
        note = " (truncated)" if bot.pdf_truncated else ""
        print(f"Loaded PDF: {bot.pdf_path.name} ({len(bot.pdf_text):,} chars{note})")
    print()

    while True:
        try:
            user_input = input("You> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            if not handle_command(user_input, bot):
                break
            continue

        print("Bot> ", end="", flush=True)
        streamed = False

        def emit(chunk: str) -> None:
            nonlocal streamed
            streamed = True
            print(chunk, end="", flush=True)

        try:
            reply = bot.reply(user_input, on_chunk=emit)
            if not streamed:
                print(reply or "(empty response)")
            else:
                print()
        except Exception as exc:
            print()
            logging.error("Request failed: %s", exc)
            print(f"Error: {exc}")
        print()


if __name__ == "__main__":
    main()
