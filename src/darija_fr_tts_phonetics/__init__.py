"""Darija-French TTS Phonetics Compiler — Deterministic phonetic vocalizer and code-switching linter preparing mixed Moroccan Darija + French scripts for neural Text-to-Speech engines without homograph or acronym stutters."""

__version__ = "0.2.0"
from . import v2_extensions
__all__ = ['compiler', 'v2_extensions', '__version__']
