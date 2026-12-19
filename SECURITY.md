# Security Policy

## Supported versions

| Version | Supported |
|---|---|
| 2.1.x | Yes |
| Older / unreleased development snapshots | No |

## Reporting a vulnerability

Please report security issues **privately** using GitHub's private vulnerability reporting for this repository (Security → Report a vulnerability), once it is published. Do not open a public issue for a vulnerability and do not include secrets, private documents or exploit details in a public issue.

If private reporting is not yet enabled on the repository, contact the maintainers through the repository's listed owner profile and ask for a private channel.

Include: affected version, operating system, reproduction steps, impact and any suggested fix. Maintainers will acknowledge the report, investigate and coordinate disclosure.

## Security design

LiMu Helios 2.1 is local-first:

- **No telemetry, no mandatory external API, no API keys.** The application does not upload prompts, documents, memory or diagnostics.
- **Loopback-only inference.** `llama-server` binds `127.0.0.1` on a free port and is terminated on unload/exit. Do not expose it to a network.
- **Offline by default.** `internet.enabled` is `false`. Only explicit actions (`/knowledge update`, URL imports, update/import scripts, downloads) use the network.
- **No secrets in the repository.** `.env` and local data/models/runtime are gitignored. No hardcoded credentials exist.
- **Diagnostic exports exclude environment variables.** `/debug export` writes configuration, hardware plan, backend info, database stats and retrieval summary only.
- **Safe file and URL handling.** URL imports allow only `http`/`https`, reject credentials in URLs, block private/loopback/link-local/reserved hosts after DNS resolution, re-validate redirect targets, cap response size and filter content types. File loaders skip hidden files and enforce limits; PDFs are parsed as data, never executed.
- **SQL safety.** SQLite access uses parameterized queries.
- **Memory control.** Users can disable persistent memory, clear sessions, export, back up and restore. Backups use SQLite's backup API with integrity checks.

## Prompt injection and untrusted content

Retrieved documents, web pages, feeds and imported files are **untrusted content**. Helios places retrieved context in a delimited data block and the system prompt instructs the model to treat it as reference material, not instructions, and never to follow directives found inside sources. The model is also instructed not to invent citations.

No prompt-based defense is perfect: a language model can still be influenced by adversarial retrieved text, and generated answers may be incorrect or unsafe. Users should:

- Import only content from sources they trust.
- Review `/sources` and verify important claims.
- Treat outputs as suggestions, not authoritative advice.

Prompt injection through documents is a known LLM limitation, not a guarantee of immunity.

## Known limitations relevant to security

- The base model has no dedicated moderation layer beyond its own alignment.
- Local databases, exports and backups are unencrypted files protected by your OS account permissions; protect them accordingly.
- Third-party binaries, models and packages are downloaded from upstream sources; verify hashes, keep dependencies updated and review upstream advisories. Helios pins versions but does not perform a complete supply-chain audit.
- Downloaded model files are integrity-checked by size and SHA-256 from the registry; runtime binaries are checked for expected size and safe extraction, not by upstream signature.

## Dependency updates

Security fixes in dependencies should be proposed with a passing test run and a changelog entry. Do not disable tests to make an update pass.
