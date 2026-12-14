# Darija-French TTS Phonetics Compiler (`darija-fr-tts-phonetics`)

[![CI](https://github.com/tarikra1/darija-fr-tts-phonetics/actions/workflows/ci.yml/badge.svg)](https://github.com/tarikra1/darija-fr-tts-phonetics/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/tarikra1/darija-fr-tts-phonetics?include_prereleases)](https://github.com/tarikra1/darija-fr-tts-phonetics/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)

> Deterministic phonetic vocalizer and code-switching linter preparing mixed Moroccan Darija + French scripts for neural Text-to-Speech engines without homograph or acronym stutters.

---

## Why `darija-fr-tts-phonetics` Exists

Multilingual neural TTS models (ElevenLabs v3/v4, OpenAI TTS, XTTS) frequently mispronounce unvocalized Moroccan Darija words that share spelling with Classical Standard Arabic homographs (e.g., reading Darija `تقدر` as Classical `تُقَدِّرُ`, or `بلا` as `بَلَى`), produce harsh glottal stutters on consecutive sukūns (`CْCْ`), and spell French acronyms (`CIN`, `RIB`, `GPS`, `QR`) with English letter names. `darija-fr-tts-phonetics` is a zero-dependency deterministic phonological compiler and linter that prepares natural, continuous Darija + French voiceover scripts.

---

## Architecture

```mermaid
flowchart LR
    A["Raw Darija + French Script"] --> B["Mid-Sentence Tag Unwrapper"]
    B --> C["Moroccan Proclitic & Numeral Normalizer"]
    C --> D["Contextual Loanword Resolver (Singular vs Plural)"]
    D --> E["French Hiatus-Safe Acronym Expander"]
    E --> F["Smooth CVC Darija Homograph Vocalizer"]
    F --> G["Phonetic Trap Auditor (--check / --json)"]
```

---

## Installation

```bash
# Core lightweight CLI & library
pip install git+https://github.com/tarikra1/darija-fr-tts-phonetics.git

# Local editable development setup with test suite
git clone https://github.com/tarikra1/darija-fr-tts-phonetics.git
cd darija-fr-tts-phonetics
pip install -e ".[dev]"
```

Optional runtime extras (when applicable):

```bash
pip install darija-fr-tts-phonetics
```

---

## Quick Start

### Command-Line Interface (`darija-tts-prep`)

```bash
# Inspect version and structured package diagnostics
darija-tts-prep --version
darija-tts-prep --info-json

# Vocalize and normalize a mixed Moroccan Darija + French voiceover script
darija-tts-prep script_raw.txt -o script_tts_ready.txt --report

# Run strict CI phonetic lint check (non-zero exit if unresolved traps remain)
darija-tts-prep script_tts_ready.txt --check --json
```

### Python API

```python
import darija_fr_tts_phonetics

print(darija_fr_tts_phonetics.__version__)
```

---

## Maintainer Workflow & OpenAI Codex Automation

This repository includes an explicit [`AGENTS.md`](AGENTS.md) operational contract designed for **OpenAI Codex** and automated maintainer workflows:

- **Automated Pull Request Verification:** Multi-version Python matrix (`3.10`, `3.11`, `3.12`) executes `pytest` on every push and pull request via [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
- **Zero-Touch Tag & Release Publishing:** Merging a version bump into `main` triggers [`.github/workflows/release.yml`](.github/workflows/release.yml) to verify tests, create an annotated Git tag, and publish official GitHub Release notes.
- **Triage & Security Guardrails:** Contributors and Codex agents follow strict zero-PII, cross-platform path portability, and deterministic unit-test coverage rules documented in [`AGENTS.md`](AGENTS.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## Running Tests

```bash
pytest
```

## License

Released under the [MIT License](LICENSE). Maintained by [@tarikra1](https://github.com/tarikra1).
