import os
import uuid
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, select, text

from bond_trade_extractor import config, storage
from bond_trade_extractor.bond_matching import BondMatchResult, BondMatchStatus
from bond_trade_extractor.mysql_db import schema_version_table


def _message(message_id):
    return {
        "message_id": message_id,
        "sender": "Synthetic trader",
        "message_text": "Synthetic trade message",
        "timestamp": "2026-10-26T10:00:00",
        "chat_key": "CHAT:storage-test",
        "chat_name": "Synthetic chat",
        "chat_type": "GROUP",
        "direction": "INCOMING",
        "is_own": False,
        "is_media": False,
        "sender_number": "synthetic-number",
    }


def _deal(context_id, message_id):
    return {
        "context_id": context_id,
        "chat_key": "CHAT:storage-test",
        "message_ids": [message_id],
        "message_number_map": {"#1": message_id},
        "evidence": {"status": ["#1"]},
        "status": "PENDING",
        "bond_identity_text": None,
        "isin_text": None,
        "quantity_text": None,
        "normalized_quantity": None,
        "created_at": "2026-10-26T10:00:00+00:00",
    }


def _invalid_identification_result():
    return BondMatchResult(
        status=BondMatchStatus.PRIMARY_ISIN_MATCH,
        identity_level="isin",
        matching_method="primary_isin",
        attempted_methods=("primary_isin",),
        explanation="Synthetic invalid match for rollback testing.",
        matched_reference=None,
        candidate_references=(),
        isin_status=None,
        normalized_isin="US0378331005",
        raw_issuer_text=None,
        normalized_issuer_key=None,
        source_evidence=(),
        isin_source_evidence=(),
    )


@pytest.mark.parametrize(
    ("backend", "database_url"),
    [
        pytest.param("sqlite", None, id="sqlite"),
        pytest.param("mysql", None, id="mysql", marks=pytest.mark.skipif(
            not os.getenv("TEST_MYSQL_URL"),
            reason="TEST_MYSQL_URL is not configured",
        )),
    ],
)
def test_store_fetch_idempotency_and_transactional_rollback(
    backend,
    database_url,
    tmp_path,
    monkeypatch,
):
    if backend == "sqlite":
        database_url = "sqlite:///" + (tmp_path / "storage.sqlite").as_posix()
    else:
        database_url = os.environ["TEST_MYSQL_URL"]
    monkeypatch.setattr(config, "DATABASE_URL", database_url)
    storage.init_db()

    upload_token = uuid.uuid4().hex
    message_id = f"synthetic-{upload_token}"
    message = _message(message_id)
    deal = _deal(f"context-{upload_token}", message_id)
    arguments = {
        "chat_id": f"upload-{upload_token}",
        "parsed_messages": [message],
        "validated_deals": [deal],
        "context_message_maps": {
            deal["context_id"]: {"#1": message_id},
        },
        "source_hash": upload_token,
        "defer_bond_creation": True,
    }

    first = storage.persist_upload(**arguments)
    retry = storage.persist_upload(**arguments)
    assert first["transactions_stored"] == 1
    assert first["messages_stored"] == 1
    assert retry["already_stored"] is True
    assert retry["transactions_stored"] == 0
    result = storage.fetch_database_data()
    stored = [
        transaction
        for transaction in result["transactions"]
        if transaction["source_hash"] == upload_token
    ]
    assert len(stored) == 1
    assert stored[0]["message_ids"] == [message_id]

    rollback_token = uuid.uuid4().hex
    rollback_message_id = f"rollback-{rollback_token}"
    rollback_deal = _deal(f"context-{rollback_token}", rollback_message_id)
    with pytest.raises(ValueError, match="matched result must include"):
        storage.persist_upload(
            chat_id=f"upload-{rollback_token}",
            parsed_messages=[_message(rollback_message_id)],
            validated_deals=[rollback_deal],
            context_message_maps={
                rollback_deal["context_id"]: {"#1": rollback_message_id},
            },
            source_hash=rollback_token,
            defer_bond_creation=True,
            identification_results=[_invalid_identification_result()],
        )

    after_rollback = storage.fetch_database_data()
    assert not any(
        transaction["source_hash"] == rollback_token
        for transaction in after_rollback["transactions"]
    )
    verification_engine = create_engine(database_url)
    try:
        with verification_engine.connect() as connection:
            persisted_message_count = connection.execute(
                text("SELECT COUNT(*) FROM messages WHERE message_id = :message_id"),
                {"message_id": rollback_message_id},
            ).scalar_one()
    finally:
        verification_engine.dispose()
    assert persisted_message_count == 0


def test_alembic_baseline_creates_schema_version_six(tmp_path):
    database_path = tmp_path / "mysql-baseline.sqlite"
    engine = create_engine("sqlite:///" + database_path.as_posix())
    alembic_config = Config()
    alembic_config.set_main_option(
        "script_location",
        str(Path(__file__).parents[1] / "src" / "bond_trade_extractor" / "migrations"),
    )
    try:
        with engine.connect() as connection:
            alembic_config.attributes["connection"] = connection
            command.upgrade(alembic_config, "head")
        with engine.connect() as connection:
            table_names = set(inspect(connection).get_table_names())
            version = connection.execute(
                select(schema_version_table.c.version)
            ).scalar_one()
            transaction_columns = {
                column["name"]
                for column in inspect(connection).get_columns("transactions")
            }
    finally:
        engine.dispose()

    assert {
        "messages",
        "bonds",
        "transactions",
        "transaction_messages",
        "identification_audit",
        "schema_version",
    }.issubset(table_names)
    assert version == 6
    assert not any(name.startswith("pipeline_") for name in table_names)
    assert "settlement_text" in transaction_columns
    assert "settlement_date" not in transaction_columns
