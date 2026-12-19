# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

The shared agent instructions (commands, architecture, rules) live in AGENTS.md so that Codex and other agents
read the same rules:

@AGENTS.md

## Claude Code specifics

- Prefer the Edit tool for tracked files: it keeps their CRLF line endings.
- Run the full suite in the foreground. It takes minutes, not tens of minutes.
- Subagents share this machine. Give at most one of them the full suite or a GPU job, and keep the others to
  static or single-file work.
