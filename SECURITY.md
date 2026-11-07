# Security Policy

Jarvus can execute commands, write files and control apps on your machine (with confirmation for HIGH-risk tools), so security reports are taken seriously. See the "Security model" section of the README for the design.

## Reporting a vulnerability

Please **do not open a public issue**. Use GitHub's private reporting: the repository's **Security** tab -> **Report a vulnerability**. Include steps to reproduce, affected version/commit, and impact.

I'll aim to acknowledge reports within a few days. This is a hobby project without a bounty program.

## In scope

- Sandbox escapes (file tools, `shell_read`), bypassing HIGH-risk confirmation, prompt-injection paths that run tools without approval, and HTTP server auth bypass.

## Hardening tips for users

- Read every confirmation before approving it.
- If you run `--serve` beyond localhost, set `JARVUS_SERVER_TOKEN` and keep it behind a firewall/VPN.
- Treat web pages and files the model reads as untrusted input.
