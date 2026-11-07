# Jarvus

Local-first, security-minded personal assistant — JARVIS-style voice control, 100% local inference. Optimized for Apple Silicon, portable to a private server.

> **Status: hobby project, macOS / Apple Silicon.** Jarvus can run commands, write files and control apps on your Mac when you approve them, so read the [Security model](#security-model) before using it. It is not affiliated with Ollama, OpenAI, or any model vendor. No warranty (see [LICENSE](LICENSE)).

## Stack (all local)

| Layer | Default | Fallback / options |
|---|---|---|
| **LLM** | Ollama, `gpt-oss:20b` by default (set `JARVUS_LLM_MODEL`; native API, thinking off) | any Ollama model; any OpenAI-compatible endpoint (llama.cpp, LM Studio, vLLM); OpenAI via `--openai` |
| **STT** | mlx-whisper `large-v3-turbo` (GPU on Apple Silicon) | faster-whisper (`JARVUS_STT_ENGINE=faster-whisper`), smaller models via `JARVUS_STT_MODEL` |
| **TTS** | Kokoro-82M via mlx-audio (`af_heart`) | macOS `say` (`JARVUS_TTS_ENGINE=say`) |
| **Memory** | SQLite (`~/.jarvus/jarvus.db`): chats, audit, long-term facts | — |
| **Remote** | built-in HTTP server (`POST /chat`) | client mode via `--remote-url` |

## Architecture

```
mic ──> VoiceListener ──> STT (mlx-whisper) ──> JarvusAgent ──> LocalProvider (Ollama)
                                                  │
                                   ToolRouter ────┴── policy + confirm + audit
                                                  │
                            allowlisted tools (fs, shell, macOS, web, memory…)
                                                  │
reply ──> clean_for_speech ──> TTS (Kokoro/say) ──> speaker
```

- The model only proposes structured `tool_calls`; the router validates, applies risk policy, asks for confirmation on HIGH-risk tools (typed `yes` in text mode, spoken `yes` in voice mode), executes, and writes an audit row.
- A deterministic fast path (`app/assistant/intents.py`) answers the most common commands — timers, clock, notifications, screenshot, music, volume, weather, open-app, **daily brief**, plus math (`"what's 15 percent of 80"`), unit & currency conversion, dates (`"how many days until christmas"`), crypto/stock prices, news, jokes, Wikipedia lookups, file search, dark mode, lock screen, coin flips, passwords, and URL opening — without an LLM round-trip. Everything else goes to the model; if the model promises an action without calling a tool, the agent nudges it once to actually call it.
- A conservative keyword prefilter (`JARVUS_TOOL_PREFILTER`) shrinks the ~60 tool schemas sent to the local model; turns expand to the full set after the first tool round so nothing is ever unrecoverable.
- **Daily tasks**: `list_reminders` / `calendar_read` read macOS Reminders & Calendar; `daily_brief` merges them with the persisted todo list (`todo_write`) and latest notes into one spoken digest. Say "brief me on my day", or let the morning auto-brief speak it on the first session of the day (`JARVUS_AUTO_BRIEF=auto|on|off`).
- While Jarvus speaks, the mic loop drains and discards audio — it can't hear itself.
- Long-term facts (`remember`/`recall`/`forget` tools) persist in SQLite and are injected into the system prompt. Todos and plans persist too; internal state (e.g. last brief date) lives in a separate `meta` table that never reaches the prompt.
- `read_notifications` needs Full Disk Access granted to your terminal app (System Settings → Privacy & Security → Full Disk Access), then restart Jarvus. `list_reminders`/`calendar_read`/`daily_brief`/`empty_trash` trigger a one-time macOS Automation permission prompt on first use.
- Live-fact skills use free key-less endpoints: weather (wttr.in), currency (Frankfurter), crypto (CoinGecko), stocks (Yahoo Finance), news (Hacker News), Wikipedia summaries, jokes (icanhazdadjoke), IP/network info (ip-api.com). All degrade to a one-line error when offline.

## Setup (macOS)

```bash
cd /path/to/Jarvus
python3.14 -m venv .venv && source .venv/bin/activate
pip install -e ".[voice,dev]"

brew install espeak-ng        # phonemizer for Kokoro
brew services start ollama    # local LLM server, auto-starts at login
ollama pull gpt-oss:20b       # default; for less RAM/latency: ollama pull qwen3:4b-instruct-2507-q4_K_M
                              # and set JARVUS_LLM_MODEL to it (see .env.example)
```

## Run

```bash
./jarvus.sh                    # text chat, local model
./jarvus_voice.sh              # continuous voice control
./jarvus_voice_wake.sh         # wake-word mode: "hey jarvis, ..."
./jarvus_fast.sh               # text chat with qwen3:4b (faster)
# or: python -m app.main [--voice] [--wake-word] [--no-speak] [--model X]
```

Voice tips:
- Say **"Jarvis"** alone → it answers "Yes?", then just speak the command.
- HIGH-risk tools ask for confirmation — answer **"yes"** out loud.
- Say **"go to sleep"** to stop listening.

## Remote access / future server

```bash
python -m app.main --serve --host 0.0.0.0 --port 8765   # on the server
JARVUS_SERVER_TOKEN=secret                              # required off-localhost
python -m app.main --voice --remote-url http://server:8765   # Mac client
```

`POST /chat {"text": "...", "confirm": true}` — `confirm` pre-approves HIGH-risk tools for that single request. `GET /health` for monitoring. When you move the brain to your private server, set `JARVUS_LLM_BASE_URL` on it (Ollama/llama.cpp/vLLM all work) and keep the Mac as the voice + macOS-control client.

## Config

Everything is env-driven (`JARVUS_*`, see `.env.example`): LLM URL/model/ctx/think, STT engine+model, TTS engine+voice, wake words, server host/port/token, `JARVUS_FS_ROOTS` for extra file-sandbox roots, `JARVUS_AUTO_BRIEF` for the morning digest, `JARVUS_TOOL_PREFILTER` for the schema prefilter.

## Security model

- Tools are an explicit allowlist; model text is never executed.
- HIGH risk (run_command, python_exec, write_file, open_app, message, email, web_fetch, safe_shell) requires confirmation — typed or spoken.
- File tools are sandboxed to `$HOME`, `/tmp`, and `JARVUS_FS_ROOTS`, and always refuse credential locations (`~/.ssh`, `~/.aws`, `~/.gnupg`, keychains, browser data, `.env` files, …).
- `shell_read` runs a small read-only command set without a shell (no pipes, chaining or substitution); file arguments go through the same sandbox.
- Treat everything the model reads from the web or files as untrusted: a malicious page could try to steer the assistant. Confirmations are your last line of defence — read what you approve.
- If you run the HTTP server beyond localhost, set `JARVUS_SERVER_TOKEN` and keep it behind a firewall/VPN. `"confirm": true` on a request pre-approves HIGH-risk tools.
- Every tool call is audit-logged with args and outcome.

## Optional: Devin integration

If you have the [Devin CLI](https://devin.ai) installed and logged in, Jarvus can dispatch prompts to Devin sessions (`devin_project`, `devin_projects`, `devin_send` tools). It simply shells out to your own `devin` binary - no API key is stored or needed by Jarvus. If `devin` isn't installed the tools just report an error; everything else works unchanged. Optionally seed projects with `JARVUS_DEVIN_PROJECTS="name=/abs/path,other=/abs/path2"`.

## Contributing & security

See [CONTRIBUTING.md](CONTRIBUTING.md). Report vulnerabilities privately per [SECURITY.md](SECURITY.md).

## Tests

```bash
pytest    # 90+ tests incl. sandbox boundaries, memory, voice confirmer, new skills
```
