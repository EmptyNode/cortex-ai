import pytest
from cortex.config import Settings


def test_settings_defaults():
    cfg = Settings.from_env({})
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8000
    assert cfg.chunk_size == 100
    assert cfg.chunk_overlap == 20
    assert cfg.min_score == pytest.approx(0.12)
    assert cfg.openai_api_key is None


def test_settings_parses_custom_env():
    cfg = Settings.from_env({
        "CORTEX_PORT": "9001",
        "CHUNK_SIZE": "160",
        "CHUNK_OVERLAP": "40",
        "HYBRID_ALPHA": "0.7",
        "OPENAI_API_KEY": " sk-demo ",
    })
    assert cfg.port == 9001
    assert cfg.chunk_size == 160
    assert cfg.chunk_overlap == 40
    assert cfg.hybrid_alpha == pytest.approx(0.7)
    assert cfg.openai_api_key == "sk-demo"


def test_settings_rejects_invalid_values():
    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        Settings.from_env({"CHUNK_SIZE": "50", "CHUNK_OVERLAP": "50"})
    with pytest.raises(ValueError, match="CORTEX_PORT"):
        Settings.from_env({"CORTEX_PORT": "99999"})
    with pytest.raises(ValueError, match="MIN_SCORE"):
        Settings.from_env({"MIN_SCORE": "1.5"})
