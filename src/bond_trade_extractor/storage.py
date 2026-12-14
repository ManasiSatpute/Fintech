"""Backend selection for application database operations."""

from typing import Any, Dict, Optional

from sqlalchemy.engine import make_url

from . import config, db, mysql_db


def _configured_url() -> str:
    return config.DATABASE_URL


def _backend(url: Optional[str] = None) -> str:
    driver = make_url(url or _configured_url()).drivername
    if driver == "sqlite":
        return "sqlite"
    if driver == "mysql+pymysql":
        return "mysql"
    raise ValueError(
        "DATABASE_URL must use sqlite:/// or mysql+pymysql://."
    )


def _sqlite_path(url: Optional[str] = None) -> str:
    database = make_url(url or _configured_url()).database
    if not database:
        raise ValueError("SQLite DATABASE_URL must include a database path.")
    return database


def init_db() -> None:
    url = _configured_url()
    if _backend(url) == "sqlite":
        db.init_db(_sqlite_path(url))
    else:
        mysql_db.init_db(url)


def persist_upload(
    chat_id: str,
    parsed_messages: list,
    validated_deals: list,
    context_message_maps: Optional[Dict[str, Dict[str, str]]] = None,
    prompt_version: Optional[str] = None,
    model_name: Optional[str] = None,
    source_hash: Optional[str] = None,
    update_existing: bool = False,
    defer_bond_creation: bool = False,
    identification_results: Optional[list] = None,
) -> Dict[str, Any]:
    url = _configured_url()
    arguments = {
        "chat_id": chat_id,
        "parsed_messages": parsed_messages,
        "validated_deals": validated_deals,
        "context_message_maps": context_message_maps,
        "prompt_version": prompt_version,
        "model_name": model_name,
        "source_hash": source_hash,
        "update_existing": update_existing,
        "defer_bond_creation": defer_bond_creation,
        "identification_results": identification_results,
    }
    if _backend(url) == "sqlite":
        return db.persist_upload(db_path=_sqlite_path(url), **arguments)
    return mysql_db.persist_upload(database_url=url, **arguments)


def fetch_database_data() -> Dict[str, Any]:
    url = _configured_url()
    if _backend(url) == "sqlite":
        return db.fetch_database_data(_sqlite_path(url))
    return mysql_db.fetch_database_data(url)


def health_db() -> Dict[str, Any]:
    url = _configured_url()
    backend = _backend(url)
    try:
        if backend == "sqlite":
            db.init_db(_sqlite_path(url))
            connection = db.get_db_connection(_sqlite_path(url))
            try:
                row = connection.execute(
                    "SELECT version FROM schema_version "
                    "ORDER BY rowid DESC LIMIT 1"
                ).fetchone()
                version = row["version"] if row is not None else None
            finally:
                connection.close()
        else:
            version = mysql_db.schema_version(url)
        return {
            "backend": backend,
            "ok": version is not None,
            "schema_version": version,
        }
    except Exception:
        return {
            "backend": backend,
            "ok": False,
            "schema_version": None,
        }
