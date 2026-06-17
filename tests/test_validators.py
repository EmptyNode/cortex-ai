import pytest
from cortex.validators import sanitize_source_name, is_safe_source_token


def test_sanitize_source_name():
    assert sanitize_source_name("  docs/guide.md  ") == "docs/guide.md"
    assert is_safe_source_token("refund-policy.md") is True
    assert is_safe_source_token("../secret") is False
    with pytest.raises(ValueError):
        sanitize_source_name("../etc/passwd")
