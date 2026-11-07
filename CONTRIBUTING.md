# Contributing to Jarvus

Thanks for your interest! Jarvus is a hobby project (macOS / Apple Silicon first), so please keep changes focused.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Voice extras: `pip install -e ".[voice,dev]"` (see README for system packages).

## Guidelines

- Open an issue first for large changes or new tools.
- Add tests for new behavior; CI runs `pytest` on Python 3.11 and 3.13.
- New tools must be on the explicit allowlist, declare a risk level, and go through the router's policy/confirmation/audit path. Anything that can write, execute, send or fetch is HIGH risk.
- File access must go through the sandbox helpers; never bypass the credential-location deny list.
- Keep everything local by default: no telemetry, no required cloud services or API keys.
- Never commit `.env`, databases, or personal data.

## Pull requests

Branch from `master`, keep commits small with clear messages, and describe what changed and how you tested it.
