"""Versioned local profiles and run archives; no Qt dependency."""

from __future__ import annotations

from copy import deepcopy
import json
import os
import sqlite3
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from src.security.Policy import SecurityPolicy


def default_config():
    return json.loads(
        (Path(__file__).resolve().parents[1] / "default_config.json").read_text()
    )


def validate_config(value):
    if not isinstance(value, dict):
        raise ValueError("Configuration must be a JSON object")
    from src.tools.builtin.browser_use.contracts import (
        validate_config as validate_browser,
    )

    validate_browser(value.get("browser", {}))
    for section in (
        "llm",
        "context",
        "memory",
        "security",
        "skills",
        "subagents",
        "runtime",
        "studio",
    ):
        if section in value and not isinstance(value[section], dict):
            raise ValueError(f"{section} must be an object")
    llm = value.get("llm", {})
    from src.studio.provider_catalog import provider_names

    available = provider_names()
    selected = llm.get("provider", "ollama")
    if selected not in available:
        raise ValueError(f"Provider {selected!r} is unavailable. Discovered: {available}")
    if not isinstance(llm.get("provider_config", {}), dict):
        raise ValueError("provider_config must be an object")
    provider = llm.get("provider_config", {})
    if not isinstance(provider.get("generation_config", {}), dict):
        raise ValueError("generation_config must be an object")
    if not isinstance(provider.get("model_name", ""), str):
        raise ValueError("model_name must be a string")
    generation = provider.get("generation_config", {})
    if "num_predict" in generation and (
        type(generation["num_predict"]) is not int or generation["num_predict"] <= 0
    ):
        raise ValueError("generation_config.num_predict must be a positive integer")
    from src.agent.subagents import SubagentManager
    from src.skills.registry import SkillRegistry

    SecurityPolicy.from_config(value.get("security"))
    SubagentManager(value)
    SkillRegistry(value)
    context = value.get("context", {})
    for key in ("max_prompt_tokens", "recent_event_limit", "compaction_target_tokens"):
        minimum = 4 if key == "recent_event_limit" else 128
        if key in context and (type(context[key]) is not int or context[key] < minimum):
            raise ValueError(f"context.{key} is too small or not an integer")
    protocol = value.get("runtime", {}).get("completion_protocol", "implicit")
    if protocol not in {"implicit", "explicit"}:
        raise ValueError("Invalid completion_protocol")
    retries = value.get("runtime", {}).get("generation_retries", 2)
    if type(retries) is not int or not 0 <= retries <= 5:
        raise ValueError("runtime.generation_retries must be an integer from 0 to 5")
    if (
        protocol == "explicit"
        and "task_finish"
        not in SecurityPolicy.from_config(value.get("security")).allowed_tools
    ):
        raise ValueError("Explicit completion requires task_finish")
    if (
        type(value.get("max_agent_iterations", 100)) is not int
        or not 1 <= value.get("max_agent_iterations", 100) <= 1000
    ):
        raise ValueError("max_agent_iterations must be 1–1000")
    return deepcopy(value)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = stream.name
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary and Path(temporary).exists():
            Path(temporary).unlink()


class StudioStore:
    def __init__(self, workspace):
        self.root = Path(workspace).expanduser().resolve() / ".daena" / "studio"
        self.root.mkdir(parents=True, exist_ok=True)
        data_home = Path(
            os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
        )
        self.chat_root = data_home.expanduser() / "daena" / "studio"
        self.chat_root.mkdir(parents=True, exist_ok=True)
        self.memory_database = self.chat_root / "history.sqlite3"
        self._register_workspace()
        self._migrate_workspace_memory_databases()

    def _register_workspace(self):
        registry = self.chat_root / "workspaces.json"
        try:
            locations = (
                json.loads(registry.read_text(encoding="utf-8"))
                if registry.exists()
                else []
            )
            if not isinstance(locations, list):
                locations = []
            directory = str(self.root.parents[1])
            if directory not in locations:
                write_json(registry, locations + [directory])
        except (OSError, ValueError):
            pass

    @property
    def profile(self):
        return self.root / "profile.json"

    def load_config(self, fallback=None):
        config = (
            json.loads(self.profile.read_text())
            if self.profile.exists()
            else (fallback if fallback is not None else default_config())
        )
        return validate_config(config)

    def save_config(self, config):
        write_json(self.profile, validate_config(config))

    def runtime_config(self, config):
        result = deepcopy(config)
        result["workspace"] = {"directory": str(self.root.parents[1])}
        result["memory"] = {
            **result.get("memory", {}),
            "database": str(self.memory_database),
        }
        return result

    def _known_workspaces(self):
        registry = self.chat_root / "workspaces.json"
        try:
            locations = json.loads(registry.read_text(encoding="utf-8")) if registry.exists() else []
        except (OSError, ValueError):
            locations = []
        if not isinstance(locations, list):
            locations = []
        current = str(self.root.parents[1])
        if current not in locations:
            locations.append(current)
        return [Path(item).expanduser().resolve() for item in locations if isinstance(item, str)]

    def _migrate_workspace_memory_databases(self):
        """Merge legacy workspace-local STM stores into the global Studio store.

        Sources are never modified or deleted. A SQLite-consistent backup is
        retained before importing. Sources are incrementally synchronized so
        an older Studio process can finish writing before the next restart.
        """
        self.memory_database.parent.mkdir(parents=True, exist_ok=True)
        # Ensure the complete STM schema (including FTS5) exists before import.
        from src.memories.stm.stmdatabase import STMDatabase
        with STMDatabase(self.memory_database):
            pass
        target = sqlite3.connect(str(self.memory_database))
        target.execute("PRAGMA journal_mode=WAL")
        target.executescript("""
            CREATE TABLE IF NOT EXISTS studio_memory_migrations (
                source_path TEXT PRIMARY KEY, migrated_at TEXT NOT NULL, event_count INTEGER NOT NULL
            );
        """)
        target.commit()
        changed = False
        try:
            for workspace in self._known_workspaces():
                source = workspace / ".daena" / "studio" / "history.sqlite3"
                if not source.is_file() or source.resolve() == self.memory_database.resolve():
                    continue
                source_key = str(source.resolve())
                backup_dir = self.chat_root / "legacy-backups"
                backup_dir.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256(source_key.encode("utf-8")).hexdigest()[:16]
                backup_path = backup_dir / f"{workspace.name}-{digest}.sqlite3"
                if not backup_path.exists():
                    source_db = sqlite3.connect(f"file:{source.resolve()}?mode=ro", uri=True)
                    backup_db = sqlite3.connect(str(backup_path))
                    try:
                        source_db.backup(backup_db)
                    finally:
                        backup_db.close()
                        source_db.close()
                alias = "legacy_stm"
                target.execute(f"ATTACH DATABASE ? AS {alias}", (str(source),))
                try:
                    tables = {row[0] for row in target.execute(
                        f"SELECT name FROM {alias}.sqlite_master WHERE type='table'"
                    )}
                    target.execute("BEGIN")
                    event_count = 0
                    if "context_events" in tables:
                        event_count = target.execute(f"SELECT COUNT(*) FROM {alias}.context_events").fetchone()[0]
                        target.execute(f"INSERT OR IGNORE INTO main.context_events SELECT * FROM {alias}.context_events")
                    if "context_session_revisions" in tables:
                        target.execute(f"""
                            INSERT INTO main.context_session_revisions
                            SELECT * FROM {alias}.context_session_revisions WHERE 1
                            ON CONFLICT(session_id) DO UPDATE SET revision=MAX(revision, excluded.revision)
                        """)
                    if "context_file_reads" in tables:
                        target.execute(f"""
                            INSERT INTO main.context_file_reads
                            SELECT * FROM {alias}.context_file_reads WHERE 1
                            ON CONFLICT(session_id,path,file_sha256) DO UPDATE SET spans=excluded.spans
                        """)
                    if "context_checkpoints" in tables:
                        target.execute(f"""
                            INSERT INTO main.context_checkpoints
                            SELECT * FROM {alias}.context_checkpoints WHERE 1
                            ON CONFLICT(session_id) DO UPDATE SET summary=excluded.summary, covered_groups=excluded.covered_groups
                        """)
                    from datetime import datetime, timezone
                    target.execute(
                        "INSERT INTO studio_memory_migrations(source_path,migrated_at,event_count) VALUES(?,?,?) "
                        "ON CONFLICT(source_path) DO UPDATE SET migrated_at=excluded.migrated_at,event_count=excluded.event_count",
                        (source_key, datetime.now(timezone.utc).isoformat(), int(event_count)),
                    )
                    target.commit()
                    changed = True
                except Exception:
                    target.rollback()
                    raise
                finally:
                    target.execute(f"DETACH DATABASE {alias}")
            if changed:
                # Rebuild FTS from the canonical event table. This avoids duplicate
                # index rows when an older still-running Studio process adds events.
                target.execute("DELETE FROM context_events_fts")
                target.execute("""
                    INSERT INTO context_events_fts(event_id,session_id,content)
                    SELECT id,session_id,content FROM context_events
                """)
                target.commit()
        finally:
            target.close()

    def save_run(self, session, title, events, metrics):
        ident = uuid4().hex
        write_json(
            self.chat_root / "runs" / (ident + ".json"),
            {
                "schema_version": 1,
                "id": ident,
                "session_id": str(session),
                "workspace": str(self.root.parents[1]),
                "title": title[:160],
                "events": events,
                "metrics": metrics,
            },
        )
        return ident

    def save_automation_run(self, title, blueprint, events, metrics):
        """Automation receipts never become chat history entries."""
        ident = uuid4().hex
        write_json(
            self.root / "automation_runs" / (ident + ".json"),
            {
                "schema_version": 1,
                "id": ident,
                "title": title[:160],
                "blueprint": blueprint,
                "events": events,
                "metrics": metrics,
            },
        )
        return ident

    def delete_session(self, session_id):
        """Delete every archived turn for one conversation session."""
        target = str(session_id)
        deleted = 0
        matching = [
            (path, run)
            for path, run in self.runs(limit=None)
            if str(run.get("session_id")) == target
        ]
        from src.memories.stm.stmdatabase import STMDatabase

        if self.memory_database.is_file():
            with STMDatabase(self.memory_database) as memory:
                memory.clear_session(target)
        for path, run in matching:
            if str(run.get("session_id")) != target:
                continue
            try:
                path.unlink()
                deleted += 1
            except FileNotFoundError:
                continue
        return deleted

    def runs(self, limit=500):
        # New archives are global; older workspace-local archives remain readable.
        roots = [self.chat_root / "runs", self.root / "runs"]
        registry = self.chat_root / "workspaces.json"
        try:
            known = (
                json.loads(registry.read_text(encoding="utf-8"))
                if registry.exists()
                else []
            )
            if isinstance(known, list):
                for location in known:
                    if isinstance(location, str):
                        roots.append(Path(location) / ".daena" / "studio" / "runs")
        except (OSError, ValueError):
            pass
        paths = {}
        for root in roots:
            for path in root.glob("*.json"):
                try:
                    paths[str(path)] = (path.stat().st_mtime, path)
                except OSError:
                    continue
        entries = []
        for _, path in sorted(paths.values(), key=lambda item: item[0], reverse=True):
            if limit is not None and len(entries) >= limit:
                break
            try:
                run = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(run, dict) or "session_id" not in run:
                    continue
                if "workspace" not in run and path.parent != self.chat_root / "runs":
                    run["workspace"] = str(path.parent.parent.parent.parent)
                entries.append((path, run))
            except (OSError, ValueError):
                continue
        return entries
