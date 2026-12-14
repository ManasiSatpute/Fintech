import csv
from datetime import date
from pathlib import Path

import pytest

from bond_trade_extractor.bond_matching import (
    BondFieldEvidence,
    BondMatchRequest,
    BondMatchStatus,
    _parse_maturity,
    match_bond,
)
from bond_trade_extractor.bond_identification import (
    identification_summary,
    identify_extracted_deal,
)
from bond_trade_extractor.bond_reference import (
    BondReferenceIndex,
    GovernmentSecuritiesReferenceIndex,
)
from bond_trade_extractor.isin_utils import extract_isin_from_message


REFERENCE_FIELDS = (
    "ISIN",
    "NAME_OF_ISSUER",
    "SECURITY_DESCRIPTION",
    "MATURITY_DATE",
    "INTEREST_RATE",
    "CURRENCY",
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026", date(2026, 1, 1)),
        ("Feb 2031", date(2031, 2, 1)),
        ("February 2031", date(2031, 2, 1)),
        ("17FEB2031", date(2031, 2, 17)),
        ("17-Feb-2031", date(2031, 2, 17)),
    ],
)
def test_partial_maturity_formats_parse(value, expected):
    assert _parse_maturity(value) == expected


def _write_reference(path: Path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(REFERENCE_FIELDS)
        writer.writerows(rows)
    return BondReferenceIndex.load(path)


def _evidence(source: str, value: str, field: str):
    start = source.index(value)
    return BondFieldEvidence(
        field_name=field,
        message_id="trade-1",
        source_message_text=source,
        start=start,
        end=start + len(value),
    )


def test_year_only_maturity_returns_all_matching_candidates(tmp_path):
    index = _write_reference(
        tmp_path / "corporate.csv",
        [
            ("US0378331005", "Issuer A", "Security A", "14-Jan-2026", "8.5", "INR"),
            ("US5949181045", "Issuer B", "Security B", "15-Feb-2026", "9.2", "INR"),
        ],
    )
    source = "Matures 2026"
    result = match_bond(
        BondMatchRequest(
            trade_message_id="trade-1",
            maturity_date="2026",
            maturity_evidence=_evidence(source, "2026", "maturity_date"),
        ),
        index,
    )

    assert result.status is BondMatchStatus.AMBIGUOUS_CANDIDATES
    assert {record.normalized_isin for record in result.candidate_references} == {
        "US0378331005",
        "US5949181045",
    }


def test_government_terms_identification_and_optional_reference_candidates(tmp_path):
    corporate_index = _write_reference(
        tmp_path / "corporate.csv",
        [
            ("US5970000001", "Unrelated issuer", "Unrelated security", "14-Jan-2030", "8.5", "INR"),
        ],
    )
    government_path = tmp_path / "government.csv"
    with government_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("isin", "coupon", "maturity_date"),
        )
        writer.writeheader()
        writer.writerows(
            (
                {"isin": "US0378331005", "coupon": "6.65", "maturity_date": "2026-01-14"},
                {"isin": "US5949181045", "coupon": "6.65%", "maturity_date": "2026-02-15"},
                {"isin": "INE002A01018", "coupon": "7.10", "maturity_date": "2027-03-16"},
            )
        )
    government_index = GovernmentSecuritiesReferenceIndex.load(government_path)

    source = "6.65 GS 2026"
    request = BondMatchRequest(
        trade_message_id="trade-1",
        maturity_date="2026",
        maturity_evidence=_evidence(source, "2026", "maturity_date"),
        coupon_rate="6.65",
        coupon_evidence=_evidence(source, "6.65", "coupon_rate"),
        instrument_type="GS",
        instrument_type_evidence=_evidence(source, "GS", "instrument_type"),
    )
    result = match_bond(request, corporate_index, government_index)

    assert result.status is BondMatchStatus.IDENTIFIED_BY_TERMS
    assert result.instrument_type == "GS"
    assert result.maturity_year == 2026
    assert result.normalized_isin is None
    assert {record.normalized_isin for record in result.candidate_references} == {
        "US0378331005",
        "US5949181045",
    }

    unique_request = BondMatchRequest(
        trade_message_id="trade-1",
        maturity_date="2027",
        maturity_evidence=_evidence("Matures 2027", "2027", "maturity_date"),
        coupon_rate="7.10",
        coupon_evidence=_evidence("Coupon 7.10", "7.10", "coupon_rate"),
        instrument_type="SDL",
        instrument_type_evidence=_evidence("SDL 7.10 2027", "SDL", "instrument_type"),
    )
    unique_result = match_bond(unique_request, corporate_index, government_index)
    assert unique_result.status is BondMatchStatus.IDENTIFIED_BY_TERMS
    assert unique_result.instrument_type == "SDL"
    assert unique_result.candidate_references[0].normalized_isin == "INE002A01018"


def test_extracted_government_identity_requires_and_uses_cited_terms(tmp_path):
    corporate_index = _write_reference(
        tmp_path / "corporate.csv",
        [
            ("US5970000001", "Unrelated issuer", "Unrelated security", "14-Jan-2030", "8.5", "INR"),
        ],
    )
    government_path = tmp_path / "government.csv"
    with government_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("isin", "coupon", "maturity_date"),
        )
        writer.writeheader()
        writer.writerow({
            "isin": "US0378331005",
            "coupon": "6.65",
            "maturity_date": "2026-01-14",
        })
    government_index = GovernmentSecuritiesReferenceIndex.load(government_path)
    message = {
        "message_id": "trade-1",
        "message_text": "6.65 GS 2026",
    }
    deal = {
        "bond_identity_text": "6.65 GS 2026",
        "evidence": {
            "bond_identity_text": ["#1"],
        },
    }

    result = identify_extracted_deal(
        deal,
        [message],
        {"#1": "trade-1"},
        corporate_index,
        government_reference_index=government_index,
    )
    summary = identification_summary(result)

    assert result.status is BondMatchStatus.IDENTIFIED_BY_TERMS
    assert summary["instrument_type"] == "GS"
    assert summary["coupon_rate"] == 6.65
    assert summary["maturity_year"] == 2026
    assert summary["candidate_isins"] == ["US0378331005"]


def test_reviewer_selected_candidate_is_a_user_edit_not_source_evidence(tmp_path):
    index = _write_reference(
        tmp_path / "corporate.csv",
        [
            ("US0378331005", "Issuer A", "Security A", "14-Jan-2026", "8.5", "INR"),
        ],
    )
    result = match_bond(
        BondMatchRequest(
            trade_message_id="trade-1",
            isin_result=extract_isin_from_message("no identifier", "trade-1"),
            reviewer_isin="US0378331005",
            reviewer_selected_isin=True,
        ),
        index,
    )

    assert result.status is BondMatchStatus.PRIMARY_ISIN_MATCH
    assert result.reviewer_selected_isin is True
    assert result.normalized_isin == "US0378331005"
