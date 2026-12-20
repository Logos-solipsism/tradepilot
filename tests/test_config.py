import pytest

from app.config import Settings


@pytest.mark.parametrize("field", ["llm_timeout_seconds", "embedding_timeout_seconds"])
@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0])
def test_settings_reject_invalid_timeouts(field, timeout):
    with pytest.raises(ValueError, match=field.upper()):
        Settings(**{field: timeout})


def test_settings_accept_positive_fractional_timeouts():
    settings = Settings(llm_timeout_seconds=0.1, embedding_timeout_seconds=0.2)
    assert (settings.llm_timeout_seconds, settings.embedding_timeout_seconds) == (0.1, 0.2)
