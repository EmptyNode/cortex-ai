# CortexAI CLI Guide

Run locally with `python -m cortex.cli`:

```sh
python -m cortex.cli seed
python -m cortex.cli ingest path/to/doc.md --strategy markdown
python -m cortex.cli stats
python -m cortex.cli query "How often should API keys be rotated?" --format markdown
python -m cortex.cli eval --format markdown
```

Use `--snapshot path/to/file.json` before the subcommand to manage separate local index snapshots.
