"""Tests for the .env settings reader."""

from __future__ import annotations

from emc.settings import get_setting, read_env_file


def test_read_env_file_parses_names_values_comments_and_quotes(tmp_path):
    f = tmp_path / ".env"
    f.write_text('# comment\n\nA=1\nB = "two words" \nC=\'x=y\'\nbad line\n', encoding="utf-8")
    assert read_env_file(f) == {"A": "1", "B": "two words", "C": "x=y"}


def test_missing_file_gives_nothing(tmp_path):
    assert read_env_file(tmp_path / "nope") == {}


def test_environment_wins_over_file_and_empty_is_none(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("EMC_TEST_X=from_file\nEMC_TEST_Y=\n", encoding="utf-8")
    monkeypatch.delenv("EMC_TEST_X", raising=False)
    monkeypatch.delenv("EMC_TEST_Y", raising=False)
    assert get_setting("EMC_TEST_X", f) == "from_file"
    assert get_setting("EMC_TEST_Y", f) is None
    monkeypatch.setenv("EMC_TEST_X", "from_env")
    assert get_setting("EMC_TEST_X", f) == "from_env"
