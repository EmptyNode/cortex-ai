import pytest
from cortex.profiles import get_profile, PROFILES


def test_get_profile_returns_copy_and_rejects_unknown():
    cfg = get_profile("diverse")
    assert cfg["mmr"] is True
    cfg["top_k"] = 99
    assert PROFILES["diverse"]["top_k"] == 6
    with pytest.raises(ValueError, match="Unknown retrieval profile"):
        get_profile("nonexistent")
