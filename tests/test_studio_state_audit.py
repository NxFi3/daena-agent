"""Workspace runtime overrides preserve future memory configuration fields."""

import pytest

from src.studio.state import StudioStore, default_config, validate_config


def test_studio_runtime_preserves_memory_options_without_mutating_profile(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    store = StudioStore(tmp_path / "workspace")
    config = default_config()
    config["memory"] = {"database": "old.sqlite3", "retrieval": {"enabled": False}}
    runtime = store.runtime_config(config)
    assert runtime["memory"] == {
        "database": str(store.memory_database),
        "retrieval": {"enabled": False},
    }
    runtime["memory"]["retrieval"]["enabled"] = True
    assert config["memory"] == {
        "database": "old.sqlite3",
        "retrieval": {"enabled": False},
    }


def test_studio_rejects_nonobject_memory_config_before_starting_agent():
    config = default_config()
    config["memory"] = "invalid"
    with pytest.raises(ValueError, match="memory must be an object"):
        validate_config(config)


def test_studio_memory_database_is_global_across_workspaces(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    first = StudioStore(tmp_path / "project-a")
    second = StudioStore(tmp_path / "project-b")
    assert first.memory_database == second.memory_database
    assert first.runtime_config(default_config())["memory"]["database"] == str(first.memory_database)
    assert first.memory_database.parent == tmp_path / "data" / "daena" / "studio"


def test_legacy_workspace_memory_is_backed_up_and_migrated_once(tmp_path, monkeypatch):
    import sqlite3
    from src.memories.stm.stmdatabase import STMDatabase

    data_home = tmp_path / "data"
    monkeypatch.setenv("XDG_DATA_HOME", str(data_home))
    workspace = tmp_path / "project-legacy"
    legacy_path = workspace / ".daena" / "studio" / "history.sqlite3"
    legacy = STMDatabase(legacy_path)
    legacy.connection.execute(
        "INSERT INTO context_events VALUES (?,?,?,?,?,?,?,?,?)",
        ("event-1", "session-1", "user", "message", "old chat", "normal", 1, "2026-01-01T00:00:00", "{}"),
    )
    legacy.connection.execute(
        "INSERT INTO context_events_fts(event_id,session_id,content) VALUES(?,?,?)",
        ("event-1", "session-1", "old chat"),
    )
    legacy.connection.commit()
    legacy.close()

    store = StudioStore(workspace)
    with sqlite3.connect(store.memory_database) as db:
        assert db.execute("SELECT content FROM context_events WHERE id='event-1'").fetchone() == ("old chat",)
        assert db.execute("SELECT COUNT(*) FROM studio_memory_migrations").fetchone() == (1,)
    backups = list((store.chat_root / "legacy-backups").glob("*.sqlite3"))
    assert len(backups) == 1
    assert legacy_path.exists()
    # A legacy Studio process may still write to its old DB after first migration.
    legacy = STMDatabase(legacy_path)
    legacy.connection.execute(
        "INSERT INTO context_events VALUES (?,?,?,?,?,?,?,?,?)",
        ("event-2", "session-1", "assistant", "message", "later reply", "normal", 2, "2026-01-01T00:00:01", "{}"),
    )
    legacy.connection.commit()
    legacy.close()

    StudioStore(workspace)
    with sqlite3.connect(store.memory_database) as db:
        assert db.execute("SELECT COUNT(*) FROM context_events WHERE session_id='session-1'").fetchone() == (2,)
        assert db.execute("SELECT COUNT(*) FROM context_events_fts WHERE event_id='event-2'").fetchone() == (1,)
