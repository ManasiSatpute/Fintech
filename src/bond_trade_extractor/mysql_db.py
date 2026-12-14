"""MySQL implementation of the application's transactional storage API."""

import hashlib
import json
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

from alembic import command
from alembic.config import Config
from sqlalchemy import (
    CheckConstraint,
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Numeric,
    String,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    func,
    inspect,
    insert,
    select,
    update,
)
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlalchemy.engine import Engine

from . import db
from .bond_matching import BondMatchResult, BondMatchStatus

SCHEMA_VERSION = 6
metadata = MetaData()
LONG_TEXT = Text().with_variant(LONGTEXT(), "mysql")

schema_version_table = Table(
    "schema_version",
    metadata,
    Column("version", Integer, primary_key=True),
    Column("applied_at", String(32), nullable=False),
)

messages_table = Table(
    "messages",
    metadata,
    Column("message_id", String(64), primary_key=True),
    Column("chat_id", String(255), nullable=False),
    Column("sender", String(255), nullable=False),
    Column("message_text", LONG_TEXT, nullable=False),
    Column("timestamp", String(32), nullable=False),
    Column("chat_key", String(255)),
    Column("chat_name", String(255)),
    Column("chat_type", String(255)),
    Column("direction", String(64)),
    Column("is_own", Integer, nullable=False),
    Column("is_media", Integer, nullable=False),
    Column("media_kind", String(64)),
    Column("replying_to_text", LONG_TEXT),
    Column("noise_label", String(255)),
    Column("sender_hash", String(64)),
    CheckConstraint("is_own IN (0, 1)", name="messages_is_own_check"),
    CheckConstraint("is_media IN (0, 1)", name="messages_is_media_check"),
)

bonds_table = Table(
    "bonds",
    metadata,
    Column("bond_id", String(64), primary_key=True),
    Column("isin", String(12), unique=True),
    Column("bond_identity", String(255), nullable=False),
    Column("identity_type", String(16), nullable=False),
    Column("issuer_name", String(255)),
    Column("credit_rating", String(255)),
    Column("maturity_date", String(32)),
    Column("coupon_rate", Float),
    Column("face_value", Float),
    Column("currency", String(3)),
    CheckConstraint(
        "identity_type IN ('ISIN', 'CUSIP', 'SERIES', 'NAME_ONLY', 'UNKNOWN')",
        name="bonds_identity_type_check",
    ),
)

transactions_table = Table(
    "transactions",
    metadata,
    Column("transaction_id", String(64), primary_key=True),
    Column("source_hash", String(64)),
    Column("bond_id", String(64), ForeignKey("bonds.bond_id")),
    Column("raw_status", String(32)),
    Column("buyer_text", LONG_TEXT),
    Column("seller_text", LONG_TEXT),
    Column("quantity_text", LONG_TEXT),
    Column("is_indicative", Integer),
    Column("ytm", LONG_TEXT),
    Column("price", Float),
    Column("status", String(16)),
    Column("identification_status", String(64)),
    Column("created_at", String(32), nullable=False),
    Column("updated_at", String(32), nullable=False),
    Column("context_id", String(64)),
    Column("deal_index", Integer),
    Column("chat_key", String(255)),
    Column("owner_side", String(16)),
    Column("amount_inr", Numeric(38, 2)),
    Column("units_assumed", Integer),
    Column("ytm_is_two_way", Integer),
    Column("settlement_text", LONG_TEXT),
    Column("maturity_text", LONG_TEXT),
    Column("maturity_ym", String(16)),
    Column("partial_isin_text", String(32)),
    Column("rfq_id", String(64)),
    Column("package_note", LONG_TEXT),
    Column("evidence_json", LONG_TEXT),
    Column("warnings_json", LONG_TEXT),
    Column("missing_fields_json", LONG_TEXT),
    Column("confidence", Float),
    Column("needs_review", Integer),
    Column("prompt_version", String(64)),
    Column("model_name", String(255)),
    UniqueConstraint(
        "source_hash",
        "context_id",
        "deal_index",
        name="uq_transactions_source_context_deal",
    ),
    CheckConstraint(
        "status IS NULL OR status IN ('PENDING', 'CONCLUDED', 'REJECTED')",
        name="transactions_status_check",
    ),
    Index("idx_transactions_bond_id", "bond_id"),
)

transaction_messages_table = Table(
    "transaction_messages",
    metadata,
    Column(
        "transaction_id",
        String(64),
        ForeignKey("transactions.transaction_id"),
        primary_key=True,
    ),
    Column(
        "message_id",
        String(64),
        ForeignKey("messages.message_id"),
        primary_key=True,
    ),
    Index("idx_transaction_messages_message_id", "message_id"),
)

identification_audit_table = Table(
    "identification_audit",
    metadata,
    Column("audit_id", String(64), primary_key=True),
    Column(
        "transaction_id",
        String(64),
        ForeignKey("transactions.transaction_id"),
        nullable=False,
    ),
    Column("identification_status", String(64)),
    Column("matching_method", String(64)),
    Column("reason", LONG_TEXT),
    Column("normalized_isin", String(12)),
    Column("raw_issuer_text", LONG_TEXT),
    Column("normalized_issuer_key", LONG_TEXT),
    Column("evidence_json", LONG_TEXT),
    Column("candidates_json", LONG_TEXT),
    Column("decision_key", String(255)),
    Column("created_at", String(32), nullable=False),
    UniqueConstraint(
        "transaction_id",
        "decision_key",
        name="uq_identification_audit_decision",
    ),
)

_engines: Dict[str, Engine] = {}


def _engine(database_url: str) -> Engine:
    engine = _engines.get(database_url)
    if engine is None:
        engine = create_engine(
            database_url,
            pool_pre_ping=True,
            isolation_level="READ COMMITTED",
        )
        _engines[database_url] = engine
    return engine


def init_db(database_url: str) -> None:
    engine = _engine(database_url)
    migration_directory = Path(__file__).parent / "migrations"
    alembic_config = Config()
    alembic_config.set_main_option(
        "script_location",
        str(migration_directory).replace("%", "%%"),
    )
    with engine.connect() as inspection_connection:
        existing_tables = set(inspect(inspection_connection).get_table_names())
        if (
            "alembic_version" not in existing_tables
            and "schema_version" in existing_tables
        ):
            required_tables = set(metadata.tables)
            missing_tables = required_tables - existing_tables
            if missing_tables:
                raise RuntimeError(
                    "The existing MySQL schema is incomplete; missing "
                    "application tables prevent safely stamping the baseline."
                )
            current_version = inspection_connection.execute(
                select(schema_version_table.c.version)
                .order_by(schema_version_table.c.version.desc())
                .limit(1)
            ).scalar_one_or_none()
            if current_version != SCHEMA_VERSION:
                raise RuntimeError(
                    "The existing MySQL schema version is not supported by "
                    "the baseline migration."
                )
    with engine.connect() as connection:
        alembic_config.attributes["connection"] = connection
        if (
            "alembic_version" not in existing_tables
            and "schema_version" in existing_tables
        ):
            command.stamp(alembic_config, "head")
        else:
            command.upgrade(alembic_config, "head")


def schema_version(database_url: str) -> Optional[int]:
    with _engine(database_url).connect() as connection:
        if not inspect(connection).has_table("schema_version"):
            return None
        return connection.execute(
            select(schema_version_table.c.version)
            .order_by(schema_version_table.c.version.desc())
            .limit(1)
        ).scalar_one_or_none()


def _serialized(value: Any) -> Optional[str]:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, default=db._json_default)


def _message_values(message: Dict[str, Any], chat_id: str) -> Dict[str, Any]:
    return {
        "message_id": message["message_id"],
        "chat_id": chat_id,
        "sender": db._sender_name_for_storage(message),
        "message_text": message["message_text"],
        "timestamp": message["timestamp"],
        "chat_key": message.get("chat_key"),
        "chat_name": message.get("chat_name"),
        "chat_type": message.get("chat_type"),
        "direction": message.get("direction"),
        "is_own": int(bool(message.get("is_own", False))),
        "is_media": int(bool(message.get("is_media", False))),
        "media_kind": message.get("media_kind"),
        "replying_to_text": message.get("replying_to"),
        "noise_label": message.get("noise_label"),
        "sender_hash": db._sender_hash(message.get("sender_number")),
    }


def _identification_status_counts(
    connection,
    transaction_ids: List[str],
) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    if not transaction_ids:
        return counts
    rows = connection.execute(
        select(
            transactions_table.c.transaction_id,
            transactions_table.c.identification_status,
        ).where(transactions_table.c.transaction_id.in_(transaction_ids))
    ).mappings()
    for row in rows:
        status = row["identification_status"]
        if status:
            counts[status] = counts.get(status, 0) + 1
    return counts


def persist_upload(
    database_url: str,
    chat_id: str,
    parsed_messages: List[Dict[str, Any]],
    validated_deals: List[Dict[str, Any]],
    context_message_maps: Optional[Dict[str, Dict[str, str]]] = None,
    prompt_version: Optional[str] = None,
    model_name: Optional[str] = None,
    source_hash: Optional[str] = None,
    update_existing: bool = False,
    defer_bond_creation: bool = False,
    identification_results: Optional[List[BondMatchResult]] = None,
) -> Dict[str, Any]:
    valid_deals = [
        deal for deal in validated_deals if not deal.get("extraction_failed")
    ]
    if identification_results is not None:
        if len(identification_results) != len(valid_deals):
            raise ValueError(
                "Identification results must match the non-failed deals."
            )
        if any(
            not isinstance(result, BondMatchResult)
            for result in identification_results
        ):
            raise TypeError("Every identification result must be a BondMatchResult.")

    init_db(database_url)
    messages_inserted = 0
    messages_already_present = 0
    bonds_stored = 0
    transactions_inserted = 0
    transactions_updated = 0
    transactions_skipped = 0
    identification_skipped = 0

    with _engine(database_url).begin() as connection:
        if source_hash is not None and not update_existing:
            transaction_ids = db._transaction_ids_for_deals(
                source_hash,
                valid_deals,
                parsed_messages,
            )
            all_transactions_exist = False
            if transaction_ids:
                existing_tx_ids = set(
                    connection.execute(
                        select(transactions_table.c.transaction_id).where(
                            transactions_table.c.transaction_id.in_(transaction_ids)
                        )
                    ).scalars()
                )
                all_transactions_exist = all(
                    tx_id in existing_tx_ids for tx_id in transaction_ids
                )
            if all_transactions_exist:
                incoming_ids = [
                    message.get("message_id")
                    for message in parsed_messages
                    if message.get("message_id")
                ]
                present_ids = set()
                if incoming_ids:
                    present_ids = set(
                        connection.execute(
                            select(messages_table.c.message_id).where(
                                messages_table.c.message_id.in_(incoming_ids)
                            )
                        ).scalars()
                    )
                return {
                    "already_stored": True,
                    "messages_inserted": 0,
                    "messages_already_present": len(present_ids),
                    "messages_skipped": len(parsed_messages) - len(present_ids),
                    "messages_stored": 0,
                    "bonds_stored": 0,
                    "transactions_inserted": 0,
                    "transactions_updated": 0,
                    "transactions_skipped": len(valid_deals),
                    "transactions_stored": 0,
                    "transaction_ids": transaction_ids,
                    "identification_by_status": _identification_status_counts(
                        connection,
                        transaction_ids,
                    ),
                    "identification_skipped": (
                        len(identification_results)
                        if identification_results is not None
                        else 0
                    ),
                }

        incoming_ids = [
            message.get("message_id")
            for message in parsed_messages
            if message.get("message_id")
        ]
        existing_message_ids = set()
        if incoming_ids:
            existing_message_ids = set(
                connection.execute(
                    select(messages_table.c.message_id).where(
                        messages_table.c.message_id.in_(incoming_ids)
                    )
                ).scalars()
            )
        messages_already_present = len(existing_message_ids)
        for message in parsed_messages:
            result = connection.execute(
                mysql_insert(messages_table)
                .prefix_with("IGNORE")
                .values(**_message_values(message, chat_id))
            )
            messages_inserted += max(result.rowcount or 0, 0)

        now_iso = datetime.now(timezone.utc).isoformat()
        context_deal_indexes: Dict[str, Any] = {}
        transaction_ids = []
        identification_write_allowed = []

        for deal in validated_deals:
            if deal.get("extraction_failed"):
                continue
            context_id = db._context_identity(deal, parsed_messages)
            deal_index = db._deal_index_for_storage(
                deal,
                context_id,
                context_deal_indexes,
            )
            transaction_id = db._deterministic_transaction_id(
                source_hash,
                context_id,
                deal_index,
            )
            transaction_ids.append(transaction_id)
            existing_transaction = connection.execute(
                select(transactions_table.c.transaction_id).where(
                    transactions_table.c.transaction_id == transaction_id
                )
            ).first()
            can_persist_identification = not existing_transaction or update_existing
            identification_write_allowed.append(can_persist_identification)
            if existing_transaction and not update_existing:
                transactions_skipped += 1
                continue

            bond_identity = (
                deal.get("bond_identity")
                or deal.get("bond_identity_text")
                or ""
            ).strip() or None
            isin = (deal.get("isin") or deal.get("isin_text") or "").strip().upper() or None
            identity_type = deal.get("identity_type") or (
                "ISIN" if isin else ("NAME_ONLY" if bond_identity else "UNKNOWN")
            )
            if identity_type not in {"ISIN", "CUSIP", "SERIES", "NAME_ONLY", "UNKNOWN"}:
                identity_type = "UNKNOWN"

            existing_bond = None
            if not defer_bond_creation and isin:
                existing_bond = connection.execute(
                    select(bonds_table.c.bond_id).where(bonds_table.c.isin == isin)
                ).scalar_one_or_none()
            if not defer_bond_creation and not existing_bond and bond_identity:
                existing_bond = connection.execute(
                    select(bonds_table.c.bond_id).where(
                        bonds_table.c.bond_identity == bond_identity
                    )
                ).scalar_one_or_none()
            if existing_bond:
                bond_id = existing_bond
            elif defer_bond_creation or not bond_identity:
                bond_id = None
            else:
                bond_id = str(uuid.uuid4())
                connection.execute(
                    insert(bonds_table).values(
                        bond_id=bond_id,
                        isin=isin,
                        bond_identity=bond_identity,
                        identity_type=identity_type,
                        issuer_name=deal.get("issuer_name") or deal.get("issuer_text"),
                        credit_rating=deal.get("credit_rating"),
                        maturity_date=deal.get("maturity_date"),
                        coupon_rate=(
                            float(deal["coupon_rate"])
                            if deal.get("coupon_rate") is not None
                            else None
                        ),
                        face_value=(
                            float(deal["face_value"])
                            if deal.get("face_value") is not None
                            else None
                        ),
                        currency=deal.get("currency") or "INR",
                    )
                )
                bonds_stored += 1

            normalized_quantity = deal.get("normalized_quantity")
            if not isinstance(normalized_quantity, dict):
                normalized_quantity = {}
            amount_inr = normalized_quantity.get("amount_inr")
            if isinstance(amount_inr, (dict, list)):
                amount_inr = json.dumps(amount_inr, ensure_ascii=False)
            ytm = deal.get("ytm")
            if isinstance(ytm, str):
                try:
                    ytm = float(ytm)
                except ValueError:
                    pass
            status = deal.get("status")
            if status not in {"PENDING", "CONCLUDED", "REJECTED"}:
                status = "PENDING"
            values = {
                "transaction_id": transaction_id,
                "source_hash": source_hash,
                "bond_id": bond_id,
                "raw_status": deal.get("raw_status") or status,
                "buyer_text": deal.get("buyer_text"),
                "seller_text": deal.get("seller_text"),
                "quantity_text": deal.get("quantity_text"),
                "is_indicative": (
                    int(bool(deal["is_indicative"]))
                    if deal.get("is_indicative") is not None
                    else None
                ),
                "ytm": ytm,
                "price": (
                    float(deal["price"])
                    if deal.get("price") is not None
                    else None
                ),
                "status": status,
                "created_at": deal.get("created_at") or now_iso,
                "updated_at": now_iso,
                "context_id": context_id,
                "deal_index": deal_index,
                "chat_key": deal.get("chat_key"),
                "owner_side": deal.get("owner_side"),
                "amount_inr": amount_inr,
                "units_assumed": (
                    int(bool(normalized_quantity["units_assumed"]))
                    if normalized_quantity.get("units_assumed") is not None
                    else None
                ),
                "ytm_is_two_way": (
                    int(bool(deal["ytm_is_two_way"]))
                    if deal.get("ytm_is_two_way") is not None
                    else None
                ),
                "settlement_text": deal.get("settlement_text"),
                "maturity_text": deal.get("maturity_text"),
                "maturity_ym": deal.get("maturity_ym"),
                "partial_isin_text": deal.get("partial_isin_text"),
                "rfq_id": deal.get("rfq_id"),
                "package_note": deal.get("package_note"),
                "evidence_json": _serialized(deal.get("evidence")),
                "warnings_json": _serialized(deal.get("warnings")),
                "missing_fields_json": _serialized(deal.get("missing_fields")),
                "confidence": deal.get("confidence"),
                "needs_review": (
                    int(bool(deal["needs_review"]))
                    if deal.get("needs_review") is not None
                    else None
                ),
                "prompt_version": deal.get("prompt_version") or prompt_version,
                "model_name": deal.get("model_name") or model_name,
            }
            if existing_transaction:
                updates = {
                    key: value
                    for key, value in values.items()
                    if key not in {
                        "transaction_id",
                        "source_hash",
                        "created_at",
                        "context_id",
                        "deal_index",
                        "needs_review",
                    }
                    and not (defer_bond_creation and key == "bond_id")
                }
                connection.execute(
                    update(transactions_table)
                    .where(transactions_table.c.transaction_id == transaction_id)
                    .values(**updates)
                )
                transactions_updated += 1
            else:
                connection.execute(insert(transactions_table).values(**values))
                transactions_inserted += 1

            message_number_map = (
                (context_message_maps or {}).get(deal.get("context_id"))
                or deal.get("message_number_map")
                or {}
            )
            evidence = deal.get("evidence")
            cited_numbers = {
                citation.strip()
                for field_lines in (evidence or {}).values()
                if isinstance(field_lines, list)
                for citation in field_lines
                if isinstance(citation, str)
            } if isinstance(evidence, dict) else set()
            linked_message_ids = {
                message_number_map[number]
                for number in cited_numbers
                if message_number_map.get(number)
            }
            if not linked_message_ids:
                linked_message_ids.update(message_number_map.values())
            if not linked_message_ids:
                linked_message_ids.update(
                    parsed_messages[index]["message_id"]
                    for index in deal.get("message_indices", [])
                    if isinstance(index, int)
                    and 0 <= index < len(parsed_messages)
                )
            for message_id in linked_message_ids:
                connection.execute(
                    mysql_insert(transaction_messages_table)
                    .prefix_with("IGNORE")
                    .values(
                        transaction_id=transaction_id,
                        message_id=message_id,
                    )
                )

        if identification_results is not None:
            for transaction_id, result, can_persist in zip(
                transaction_ids,
                identification_results,
                identification_write_allowed,
            ):
                if can_persist:
                    _persist_identification_result(connection, transaction_id, result)
                else:
                    identification_skipped += 1

        identification_by_status = (
            _identification_status_counts(connection, transaction_ids)
            if identification_results is not None
            else {}
        )

    return {
        "already_stored": False,
        "messages_inserted": messages_inserted,
        "messages_already_present": messages_already_present,
        "messages_skipped": max(
            0,
            len(parsed_messages) - messages_inserted - messages_already_present,
        ),
        "messages_stored": messages_inserted,
        "bonds_stored": bonds_stored,
        "transactions_inserted": transactions_inserted,
        "transactions_updated": transactions_updated,
        "transactions_skipped": transactions_skipped,
        "transactions_stored": transactions_inserted + transactions_updated,
        "transaction_ids": transaction_ids,
        "identification_by_status": identification_by_status,
        "identification_skipped": identification_skipped,
    }


def _persist_identification_result(
    connection,
    transaction_id: str,
    result: BondMatchResult,
) -> Dict[str, Any]:
    if not isinstance(result, BondMatchResult):
        raise TypeError("result must be a BondMatchResult.")
    authorized_statuses = {
        BondMatchStatus.PRIMARY_ISIN_MATCH,
        BondMatchStatus.SECONDARY_ISSUER_MATCH,
    }
    authorized = result.status in authorized_statuses
    reference = result.matched_reference
    if authorized and reference is None:
        raise ValueError("A uniquely matched result must include its reference record.")
    if authorized and not db._link_authorized_by_evidence(result, reference):
        raise ValueError("The unique-match status is not supported by source evidence.")

    evidence_json = json.dumps(
        db._match_evidence_payload(result),
        ensure_ascii=False,
        sort_keys=True,
        default=db._json_default,
    )
    candidates_json = json.dumps(
        [db._reference_record_payload(record) for record in result.candidate_references],
        ensure_ascii=False,
        sort_keys=True,
        default=db._json_default,
    )
    decision_payload = {
        "status": result.status.value,
        "matching_method": result.matching_method,
        "reason": result.explanation,
        "normalized_isin": result.normalized_isin,
        "raw_issuer_text": result.raw_issuer_text,
        "normalized_issuer_key": result.normalized_issuer_key,
        "evidence": json.loads(evidence_json),
        "candidates": json.loads(candidates_json),
        "matched_reference": (
            db._reference_record_payload(reference) if reference is not None else None
        ),
    }
    decision_key = hashlib.sha256(
        json.dumps(
            decision_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=db._json_default,
        ).encode("utf-8")
    ).hexdigest()

    transaction = connection.execute(
        select(
            transactions_table.c.bond_id,
            transactions_table.c.identification_status,
        ).where(transactions_table.c.transaction_id == transaction_id)
    ).mappings().first()
    if transaction is None:
        raise ValueError(f"Transaction {transaction_id!r} does not exist.")
    current_bond_id = transaction["bond_id"]
    previous_status = transaction["identification_status"]
    target_bond_id = current_bond_id
    if authorized:
        normalized_isin = reference.normalized_isin
        if not normalized_isin:
            raise ValueError("A matched reference must have a normalized ISIN.")
        target_bond_id = connection.execute(
            select(bonds_table.c.bond_id).where(bonds_table.c.isin == normalized_isin)
        ).scalar_one_or_none()
        if target_bond_id is None:
            source_values = dict(reference.source_values)
            issuer = (source_values.get("NAME_OF_ISSUER") or "").strip()
            description = (source_values.get("SECURITY_DESCRIPTION") or "").strip()
            maturity = reference.maturity_date
            rate_text = (source_values.get("INTEREST_RATE") or "").strip()
            if rate_text:
                try:
                    coupon_rate = float(rate_text.removesuffix("%").strip())
                except ValueError as error:
                    raise ValueError(
                        "The matched reference has an invalid interest rate."
                    ) from error
            else:
                coupon_rate = None
            target_bond_id = str(uuid.uuid4())
            connection.execute(
                insert(bonds_table).values(
                    bond_id=target_bond_id,
                    isin=normalized_isin,
                    bond_identity=issuer or description or normalized_isin,
                    identity_type="ISIN",
                    issuer_name=issuer or None,
                    maturity_date=(
                        maturity.isoformat() if maturity is not None else None
                    ),
                    coupon_rate=coupon_rate,
                    currency=source_values.get("CURRENCY") or None,
                )
            )
        if current_bond_id and current_bond_id != target_bond_id:
            if previous_status in {
                BondMatchStatus.PRIMARY_ISIN_MATCH.value,
                BondMatchStatus.SECONDARY_ISSUER_MATCH.value,
            }:
                raise ValueError(
                    "The transaction already has an identified bond link; "
                    "a different result requires manual review."
                )
            current_bond = connection.execute(
                select(bonds_table.c.isin, bonds_table.c.identity_type).where(
                    bonds_table.c.bond_id == current_bond_id
                )
            ).mappings().first()
            if not (
                current_bond is not None
                and current_bond["isin"] is None
                and current_bond["identity_type"] in {"UNKNOWN", "NAME_ONLY"}
            ):
                raise ValueError(
                    "The transaction already has a different bond link; "
                    "the identification result was not applied."
                )
    elif current_bond_id:
        if previous_status in {
            BondMatchStatus.PRIMARY_ISIN_MATCH.value,
            BondMatchStatus.SECONDARY_ISSUER_MATCH.value,
        }:
            raise ValueError(
                "An unresolved result cannot remove an identified bond link."
            )
        current_bond = connection.execute(
            select(bonds_table.c.isin, bonds_table.c.identity_type).where(
                bonds_table.c.bond_id == current_bond_id
            )
        ).mappings().first()
        if (
            current_bond is not None
            and current_bond["isin"] is None
            and current_bond["identity_type"] in {"UNKNOWN", "NAME_ONLY"}
        ):
            target_bond_id = None
        else:
            raise ValueError(
                "An unresolved result cannot remove the transaction's bond link."
            )

    connection.execute(
        update(transactions_table)
        .where(transactions_table.c.transaction_id == transaction_id)
        .values(
            bond_id=target_bond_id,
            identification_status=result.status.value,
        )
    )
    audit_values = {
        "audit_id": str(uuid.uuid4()),
        "transaction_id": transaction_id,
        "identification_status": result.status.value,
        "matching_method": result.matching_method,
        "reason": result.explanation,
        "normalized_isin": result.normalized_isin,
        "raw_issuer_text": result.raw_issuer_text,
        "normalized_issuer_key": result.normalized_issuer_key,
        "evidence_json": evidence_json,
        "candidates_json": candidates_json,
        "decision_key": decision_key,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    audit_result = connection.execute(
        mysql_insert(identification_audit_table)
        .prefix_with("IGNORE")
        .values(**audit_values)
    )
    return {
        "transaction_id": transaction_id,
        "identification_status": result.status.value,
        "bond_id": target_bond_id,
        "bond_linked": bool(authorized),
        "audit_inserted": bool(audit_result.rowcount),
    }


def _json_value(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    return value


def fetch_database_data(database_url: str) -> Dict[str, Any]:
    init_db(database_url)
    with _engine(database_url).connect() as connection:
        transaction_rows = connection.execute(
            select(
                transactions_table,
                bonds_table.c.bond_identity,
                bonds_table.c.isin,
                bonds_table.c.issuer_name,
                bonds_table.c.coupon_rate,
            )
            .select_from(
                transactions_table.outerjoin(
                    bonds_table,
                    transactions_table.c.bond_id == bonds_table.c.bond_id,
                )
            )
            .order_by(transactions_table.c.created_at.desc())
        ).mappings().all()
        message_links = connection.execute(
            select(
                transaction_messages_table.c.transaction_id,
                transaction_messages_table.c.message_id,
            ).order_by(
                transaction_messages_table.c.transaction_id,
                transaction_messages_table.c.message_id,
            )
        ).mappings().all()
        links_by_transaction: Dict[str, List[str]] = {}
        links_by_message: Dict[str, List[str]] = {}
        for link in message_links:
            links_by_transaction.setdefault(link["transaction_id"], []).append(
                link["message_id"]
            )
            links_by_message.setdefault(link["message_id"], []).append(
                link["transaction_id"]
            )

        transactions = []
        for row in transaction_rows:
            transaction = {
                key: _json_value(value)
                for key, value in row.items()
            }
            transaction["message_ids"] = links_by_transaction.get(
                transaction["transaction_id"],
                [],
            )
            if isinstance(transaction.get("ytm"), str):
                try:
                    transaction["ytm"] = float(transaction["ytm"])
                except ValueError:
                    pass
            transaction["settlement_display"] = (
                transaction.get("settlement_text")
                or transaction.get("settlement_date")
                or "—"
            )
            ytm = transaction.get("ytm")
            transaction["ytm_display"] = (
                f"{ytm:g}%" if isinstance(ytm, (int, float))
                else str(ytm) if ytm is not None
                else "—"
            )
            transactions.append(transaction)

        bond_rows = connection.execute(
            select(bonds_table).order_by(bonds_table.c.bond_identity.asc())
        ).mappings().all()
        total_messages = connection.execute(
            select(func.count()).select_from(messages_table)
        ).scalar_one()
        message_rows = connection.execute(
            select(messages_table)
            .order_by(messages_table.c.timestamp.asc())
            .limit(500)
        ).mappings().all()
        messages = []
        for row in message_rows:
            message = dict(row)
            message["transaction_ids"] = links_by_message.get(
                message["message_id"],
                [],
            )
            messages.append(message)

        return {
            "transactions": transactions,
            "bonds": [dict(row) for row in bond_rows],
            "messages": messages,
            "counts": {
                "transactions": len(transaction_rows),
                "bonds": len(bond_rows),
                "messages": total_messages,
            },
        }