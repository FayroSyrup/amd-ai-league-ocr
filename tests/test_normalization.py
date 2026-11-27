import pytest

from app.normalization import normalize_for_scoring


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("7ABC123", "7ABC123"),
        ("7abc123", "7ABC123"),
        ("7-ABC-123", "7ABC123"),
        ("7 ABC 123", "7ABC123"),
        ("京 A·12345", "京A12345"),
        ("沪 B·88888", "沪B88888"),
        ("SPEED LIMIT 65", "SPEEDLIMIT65"),
        ("ROAD_WORK-AHEAD", "ROADWORKAHEAD"),
        ("35", "35"),
    ],
)
def test_challenge_normalization(raw: str, expected: str) -> None:
    assert normalize_for_scoring(raw) == expected


def test_reject_non_string() -> None:
    with pytest.raises(TypeError):
        normalize_for_scoring(None)  # type: ignore[arg-type]
