import json
from cortex.cli import main


def test_cli_seed_stats_query_and_eval(tmp_path, capsys):
    snap = str(tmp_path / "idx.snapshot.json")
    assert main(["--snapshot", snap, "seed"]) == 0
    seeded = json.loads(capsys.readouterr().out)
    assert seeded["seeded_documents"] == 3

    assert main(["--snapshot", snap, "stats"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["index"]["sources"] == 3

    assert main(["--snapshot", snap, "query", "How often rotate API keys?", "--format", "json"]) == 0
    ans = json.loads(capsys.readouterr().out)
    assert ans["mode"] == "extractive"
    assert ans["citations"][0]["source"] == "security-guide.md"

    assert main(["--snapshot", snap, "eval", "--format", "markdown"]) == 0
    assert "# CortexAI Evaluation Report" in capsys.readouterr().out
