-- SQLite to MySQL conversion for the Bond Trade Extraction application.
-- Compatible with MySQL 8.0+ and MariaDB 10.2+.
-- Run against an empty target database:
--   mysql -u <user> -p <database_name> < sqlite_to_mysql.sql

SET FOREIGN_KEY_CHECKS = 0;
SET NAMES utf8mb4;

DROP TABLE IF EXISTS identification_audit;
DROP TABLE IF EXISTS transaction_messages;
DROP TABLE IF EXISTS transactions;
DROP TABLE IF EXISTS bonds;
DROP TABLE IF EXISTS messages;
DROP TABLE IF EXISTS schema_version;

CREATE TABLE schema_version (
    version INT NOT NULL,
    applied_at VARCHAR(32) NOT NULL,
    PRIMARY KEY (version)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

INSERT INTO schema_version (version, applied_at)
VALUES (6, UTC_TIMESTAMP());

CREATE TABLE messages (
    message_id VARCHAR(64) NOT NULL,
    chat_id VARCHAR(255) NOT NULL,
    sender VARCHAR(255) NOT NULL,
    message_text LONGTEXT NOT NULL,
    timestamp VARCHAR(32) NOT NULL,
    chat_key VARCHAR(255) NULL,
    chat_name VARCHAR(255) NULL,
    chat_type VARCHAR(255) NULL,
    direction VARCHAR(64) NULL,
    is_own TINYINT NOT NULL,
    is_media TINYINT NOT NULL,
    media_kind VARCHAR(64) NULL,
    replying_to_text LONGTEXT NULL,
    noise_label VARCHAR(255) NULL,
    sender_hash VARCHAR(64) NULL,
    PRIMARY KEY (message_id),
    CONSTRAINT messages_is_own_check CHECK (is_own IN (0, 1)),
    CONSTRAINT messages_is_media_check CHECK (is_media IN (0, 1))
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE bonds (
    bond_id VARCHAR(64) NOT NULL,
    isin VARCHAR(12) NULL,
    bond_identity VARCHAR(255) NOT NULL,
    identity_type VARCHAR(16) NOT NULL,
    issuer_name VARCHAR(255) NULL,
    credit_rating VARCHAR(255) NULL,
    maturity_date VARCHAR(32) NULL,
    coupon_rate DOUBLE NULL,
    face_value DOUBLE NULL,
    currency VARCHAR(3) NULL,
    PRIMARY KEY (bond_id),
    UNIQUE KEY uq_bonds_isin (isin),
    CONSTRAINT bonds_identity_type_check CHECK (
        identity_type IN ('ISIN', 'CUSIP', 'SERIES', 'NAME_ONLY', 'UNKNOWN')
    )
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE transactions (
    transaction_id VARCHAR(64) NOT NULL,
    source_hash VARCHAR(64) NULL,
    bond_id VARCHAR(64) NULL,
    raw_status VARCHAR(32) NULL,
    buyer_text LONGTEXT NULL,
    seller_text LONGTEXT NULL,
    quantity_text LONGTEXT NULL,
    is_indicative TINYINT NULL,
    ytm LONGTEXT NULL,
    price DOUBLE NULL,
    status VARCHAR(16) NULL,
    identification_status VARCHAR(64) NULL,
    created_at VARCHAR(32) NOT NULL,
    updated_at VARCHAR(32) NOT NULL,
    context_id VARCHAR(64) NULL,
    deal_index INT NULL,
    chat_key VARCHAR(255) NULL,
    owner_side VARCHAR(16) NULL,
    amount_inr DECIMAL(38, 2) NULL,
    units_assumed TINYINT NULL,
    ytm_is_two_way TINYINT NULL,
    settlement_text LONGTEXT NULL,
    maturity_text LONGTEXT NULL,
    maturity_ym VARCHAR(16) NULL,
    partial_isin_text VARCHAR(32) NULL,
    rfq_id VARCHAR(64) NULL,
    package_note LONGTEXT NULL,
    evidence_json LONGTEXT NULL,
    warnings_json LONGTEXT NULL,
    missing_fields_json LONGTEXT NULL,
    confidence DOUBLE NULL,
    needs_review TINYINT NULL,
    prompt_version VARCHAR(64) NULL,
    model_name VARCHAR(255) NULL,
    PRIMARY KEY (transaction_id),
    UNIQUE KEY uq_transactions_source_context_deal
        (source_hash, context_id, deal_index),
    KEY idx_transactions_bond_id (bond_id),
    CONSTRAINT transactions_status_check CHECK (
        status IS NULL OR status IN ('PENDING', 'CONCLUDED', 'REJECTED')
    ),
    CONSTRAINT transactions_bond_fk FOREIGN KEY (bond_id)
        REFERENCES bonds (bond_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE transaction_messages (
    transaction_id VARCHAR(64) NOT NULL,
    message_id VARCHAR(64) NOT NULL,
    PRIMARY KEY (transaction_id, message_id),
    KEY idx_transaction_messages_message_id (message_id),
    CONSTRAINT transaction_messages_transaction_fk FOREIGN KEY (transaction_id)
        REFERENCES transactions (transaction_id),
    CONSTRAINT transaction_messages_message_fk FOREIGN KEY (message_id)
        REFERENCES messages (message_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE identification_audit (
    audit_id VARCHAR(64) NOT NULL,
    transaction_id VARCHAR(64) NOT NULL,
    identification_status VARCHAR(64) NULL,
    matching_method VARCHAR(64) NULL,
    reason LONGTEXT NULL,
    normalized_isin VARCHAR(12) NULL,
    raw_issuer_text LONGTEXT NULL,
    normalized_issuer_key LONGTEXT NULL,
    evidence_json LONGTEXT NULL,
    candidates_json LONGTEXT NULL,
    decision_key VARCHAR(255) NULL,
    created_at VARCHAR(32) NOT NULL,
    PRIMARY KEY (audit_id),
    UNIQUE KEY uq_identification_audit_decision
        (transaction_id, decision_key),
    CONSTRAINT identification_audit_transaction_fk FOREIGN KEY (transaction_id)
        REFERENCES transactions (transaction_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Normalize legacy SQLite status values if this script is combined with
-- exported data that still contains the old lifecycle names.
-- No legacy status rows exist in a newly created database.
UPDATE transactions
SET status = 'PENDING'
WHERE status IN ('INITIATED', 'NEGOTIATING', 'UNCERTAIN');

UPDATE transactions
SET status = 'REJECTED'
WHERE status IN ('CANCELLED', 'DISCARDED');

SET FOREIGN_KEY_CHECKS = 1;
