"""Tier 8 CLI package exposing parser builder and lazy main entrypoint."""

from __future__ import annotations

from .parser import SUBCOMMANDS, build_parser, main

__all__ = ["SUBCOMMANDS", "build_parser", "main"]
