# Interactive AI Chatbot

A simple Python CLI chatbot powered by the NVIDIA NIM Chat Completions API, with multi-turn conversation memory, live token streaming, and optional PDF Q&A.

## Features

- **Multi-turn conversation** with in-memory history and automatic rollback if a request fails
- **Live streaming** responses token-by-token (or full responses with `--no-stream`)
- **PDF context support** to ask questions about a PDF file (loaded at startup or mid-chat)
- **Interactive slash commands** for managing the session

## Project Structure

- `main.py` — Interactive CLI loop, argument parsing, and slash commands
- `arc.py` — Conversation management (`Reasoning`) and PDF context extraction (`ReasoningWithPDF`)
- `services.py` — NVIDIA NIM API client (`Nexus`) handling requests and SSE streaming

## Setup

1. Install dependencies (Python 3.10+):

   ```bash
   pip install requests python-dotenv pypdf
   ```

2. Create a `.env` file in the project root:

   ```env
   NVIDIA_API_KEY=your_api_key_here
   INVOKE_URL=https://integrate.api.nvidia.com/v1/chat/completions
   ```

## Usage

Start the chatbot:

```bash
python main.py
```

Optional CLI flags:

```bash
python main.py --pdf path/to/document.pdf   # Load a PDF at startup
python main.py --no-stream                  # Wait for full response instead of streaming
python main.py --thinking                   # Enable model thinking mode
python main.py --max-usage 50               # Set max turns per session (default: 100)
```

### Interactive Commands

| Command | Description |
| --- | --- |
| `/pdf <path>` | Load a PDF file into the conversation context |
| `/clear` | Clear chat history (keeps any loaded PDF) |
| `/status` | Show turns used, streaming mode, and active PDF |
| `/help` | Show available commands |
| `/exit` or `/quit` | Exit the chatbot (or press `Ctrl+C` / `Ctrl+D`) |
