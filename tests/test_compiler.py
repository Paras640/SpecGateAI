"""Unit tests for integer-paise math, schema validation, GST schedule, and Z3 compiler."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal

import pytest
import z3
from pydantic import ValidationError

from backend.rule_compiler import (
    GstRateEntry,
    GstRateSchedule,
    RuleCompiler,
    decide_retry,
    z3_round_half_up_div,
)
from backend.rule_schema import (
    ApprovedFact,
    ComparisonOp,
    ComparisonRule,
    DirectLookupRule,
    DocumentType,
    FactUnit,
    FieldEqualsConstantRule,
    GstRateScheduleRule,
    LineItemTaxableRule,
    RetryReason,
    RuleBundle,
    SourceQuote,
    SumEqualsRule,
    SumTerm,
    SupplyType,
    TaxAmountRule,
    TaxSplitExclusivityRule,
    TaxSplitMode,
    UnverifiableRule,
    Verdict,
    VerificationRequest,
    paise_to_rupees_str,
    parse_rule_bundle_json,
    round_half_up_div,
    rupees_to_paise,
)


def _fact(name: str, value: int, quote: str, page: int = 1, unit: FactUnit = FactUnit.PAISE) -> ApprovedFact:
    return ApprovedFact(
        name=name,
        value=value,
        unit=unit,
        source=SourceQuote(page=page, line=1, text=quote, field_name=name),
    )


# ---------------------------------------------------------------------------
# Exact integer paise math & ROUND_HALF_UP
# ---------------------------------------------------------------------------


def test_rupees_to_paise_exact_and_rejects_float() -> None:
    assert rupees_to_paise("18,000.50") == 1_800_050
    assert rupees_to_paise(Decimal("123.455")) == 12_346  # ROUND_HALF_UP
    assert rupees_to_paise(Decimal("-0.005")) == -1  # away from zero
    assert rupees_to_paise(500) == 50_000
    assert paise_to_rupees_str(1_800_050) == "18000.50"
    assert paise_to_rupees_str(-5) == "-0.05"

    with pytest.raises(TypeError):
        rupees_to_paise(100.5)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("num", "den", "expected"),
    [
        (1, 2, 1),
        (3, 2, 2),
        (5, 10, 1),
        (4, 10, 0),
        (-1, 2, -1),
        (-3, 2, -2),
        (-4, 10, 0),
        (105 * 250, 10_000, 3),  # 2.625 -> 3
        (100 * 1800, 10_000, 18),
        (0, 10_000, 0),
    ],
)
def test_round_half_up_matches_z3(num: int, den: int, expected: int) -> None:
    assert round_half_up_div(num, den) == expected

    solver = z3.Solver()
    result = z3.Int("result")
    solver.add(result == z3_round_half_up_div(z3.IntVal(num), den))
    assert solver.check() == z3.sat
    assert solver.model()[result].as_long() == expected


# ---------------------------------------------------------------------------
# Strict Pydantic schema validation & smart retry
# ---------------------------------------------------------------------------


def test_parse_rule_bundle_rejects_float_and_extra_fields() -> None:
    bad_float_json = json.dumps(
        {
            "document_id": "inv-1",
            "rules": [
                {
                    "rule_id": "r1",
                    "rule_type": "field_equals_constant",
                    "description": "Float money should fail",
                    "field": "total",
                    "value": 100.5,
                }
            ],
        }
    )
    bundle, retry = parse_rule_bundle_json(bad_float_json, attempt=1, max_retries=3)
    assert bundle is None
    assert retry is not None
    assert retry.should_retry is True
    assert retry.reason == RetryReason.SCHEMA_ERROR

    extra_field_json = json.dumps(
        {
            "document_id": "inv-1",
            "unexpected": "nope",
            "rules": [
                {
                    "rule_id": "r1",
                    "rule_type": "field_equals_constant",
                    "description": "Extra field should fail",
                    "field": "total",
                    "value": 100,
                }
            ],
        }
    )
    bundle, retry = parse_rule_bundle_json(extra_field_json, attempt=3, max_retries=3)
    assert bundle is None
    assert retry is not None
    assert retry.should_retry is False  # retry cap reached
    assert retry.reason == RetryReason.SCHEMA_ERROR


def test_parse_rule_bundle_rejects_malformed_json_and_duplicate_ids() -> None:
    bundle, retry = parse_rule_bundle_json("{not json", attempt=1, max_retries=2)
    assert bundle is None
    assert retry is not None and retry.should_retry is True

    with pytest.raises(ValidationError):
        RuleBundle(
            document_id="dup",
            rules=[
                FieldEqualsConstantRule(
                    rule_id="same", description="a", field="x", value=1
                ),
                FieldEqualsConstantRule(
                    rule_id="same", description="b", field="y", value=2
                ),
            ],
        )


def test_approval_gate_blocks_unapproved_verification() -> None:
    compiler = RuleCompiler()
    bundle = RuleBundle(
        document_id="inv-gate",
        rules=[FieldEqualsConstantRule(rule_id="r1", description="check", field="total", value=100)],
    )
    result = compiler.verify(
        VerificationRequest(
            bundle=bundle,
            approved_facts=[_fact("total", 100, "Total: 1.00")],
            approved_by_user=False,
        )
    )
    assert result.verdict == Verdict.CANNOT_VERIFY
    assert "approval gate" in result.summary.lower()


# ---------------------------------------------------------------------------
# Effective-dated GST rate lookup
# ---------------------------------------------------------------------------


def test_effective_dated_gst_lookup_and_overlap_guard() -> None:
    schedule = GstRateSchedule.from_json_file()
    old_rate = schedule.lookup("8517", date(2020, 3, 31))
    new_rate = schedule.lookup("8517", date(2020, 4, 1))
    assert old_rate is not None and old_rate.rate_bps == 1200
    assert new_rate is not None and new_rate.rate_bps == 1800
    assert schedule.lookup("999999", date(2026, 12, 23)) is None

    overlapping = GstRateSchedule(
        [
            GstRateEntry(
                code="8471",
                code_type="HSN",
                description="A",
                rate_bps=1800,
                cgst_bps=900,
                sgst_bps=900,
                igst_bps=1800,
                effective_from=date(2020, 1, 1),
                effective_to=date(2025, 12, 31),
            ),
            GstRateEntry(
                code="8471",
                code_type="HSN",
                description="B",
                rate_bps=1200,
                cgst_bps=600,
                sgst_bps=600,
                igst_bps=1200,
                effective_from=date(2025, 1, 1),
                effective_to=None,
            ),
        ]
    )
    with pytest.raises(ValueError, match="Overlapping"):
        overlapping.lookup("8471", date(2025, 6, 1))


# ---------------------------------------------------------------------------
# End-to-end GST invoice verification & all 5 verdict states
# ---------------------------------------------------------------------------


def test_verified_intra_state_gst_invoice() -> None:
    compiler = RuleCompiler()
    bundle = RuleBundle(
        document_id="inv-intra-ok",
        document_type=DocumentType.GST_INVOICE,
        rules=[
            LineItemTaxableRule(
                rule_id="line_1",
                description="qty * unit_price == taxable",
                qty_field="qty",
                unit_price_field="unit_price",
                discount_field="discount",
                taxable_field="taxable",
                qty_scale=10,  # 2.5 units stored as 25
            ),
            GstRateScheduleRule(
                rule_id="gst_1",
                description="SAC 998314 intra-state 18%",
                hsn_sac="998314",
                invoice_date=date(2026, 12, 23),
                supply_type=SupplyType.INTRA_STATE,
                taxable_field="taxable",
                cgst_field="cgst",
                sgst_field="sgst",
                igst_field="igst",
            ),
            TaxSplitExclusivityRule(
                rule_id="excl_1",
                description="CGST/SGST and IGST mutually exclusive",
                cgst_field="cgst",
                sgst_field="sgst",
                igst_field="igst",
            ),
            SumEqualsRule(
                rule_id="total_1",
                description="grand_total = taxable + cgst + sgst + igst",
                target_field="grand_total",
                terms=[
                    SumTerm(field="taxable"),
                    SumTerm(field="cgst"),
                    SumTerm(field="sgst"),
                    SumTerm(field="igst"),
                ],
            ),
        ],
    )
    facts = [
        _fact("qty", 25, "Qty: 2.5", unit=FactUnit.SCALED_QTY),
        _fact("unit_price", 400_000, "Rate: ₹4,000.00"),
        _fact("discount", 100_000, "Discount: ₹1,000.00"),
        _fact("taxable", 900_000, "Taxable: ₹9,000.00"),
        _fact("cgst", 81_000, "CGST 9%: ₹810.00"),
        _fact("sgst", 81_000, "SGST 9%: ₹810.00"),
        _fact("igst", 0, "IGST: ₹0.00"),
        _fact("grand_total", 1_062_000, "Grand Total: ₹10,620.00"),
    ]
    result = compiler.verify(
        VerificationRequest(bundle=bundle, approved_facts=facts, approved_by_user=True)
    )
    assert result.verdict == Verdict.VERIFIED
    assert result.consistency_ok is True
    assert result.mismatches == []
    assert result.applied_gst_rates == {"998314": 1800}


def test_verified_inter_state_igst_invoice() -> None:
    compiler = RuleCompiler()
    bundle = RuleBundle(
        document_id="inv-inter-ok",
        rules=[
            GstRateScheduleRule(
                rule_id="gst_1",
                description="HSN 8471 inter-state 18%",
                hsn_sac="8471",
                invoice_date=date(2026, 12, 23),
                supply_type=SupplyType.INTER_STATE,
                taxable_field="taxable",
                cgst_field="cgst",
                sgst_field="sgst",
                igst_field="igst",
            ),
            SumEqualsRule(
                rule_id="total_1",
                description="grand_total = taxable + igst",
                target_field="grand_total",
                terms=[SumTerm(field="taxable"), SumTerm(field="igst")],
            ),
        ],
    )
    facts = [
        _fact("taxable", 5_000_000, "Taxable: ₹50,000.00"),
        _fact("cgst", 0, "CGST: ₹0.00"),
        _fact("sgst", 0, "SGST: ₹0.00"),
        _fact("igst", 900_000, "IGST 18%: ₹9,000.00"),
        _fact("grand_total", 5_900_000, "Total: ₹59,000.00"),
    ]
    result = compiler.verify(
        VerificationRequest(bundle=bundle, approved_facts=facts, approved_by_user=True)
    )
    assert result.verdict == Verdict.VERIFIED


def test_failed_invoice_reports_all_mismatches_and_never_retries() -> None:
    compiler = RuleCompiler()
    bundle = RuleBundle(
        document_id="inv-bad",
        rules=[
            TaxAmountRule(
                rule_id="cgst_rule",
                description="CGST must be 9%",
                taxable_field="taxable",
                tax_field="cgst",
                rate_bps=900,
            ),
            SumEqualsRule(
                rule_id="total_rule",
                description="grand_total = taxable + cgst + sgst",
                target_field="grand_total",
                terms=[
                    SumTerm(field="taxable"),
                    SumTerm(field="cgst"),
                    SumTerm(field="sgst"),
                ],
            ),
        ],
    )
    facts = [
        _fact("taxable", 1_000_000, "Taxable: ₹10,000.00"),
        _fact("cgst", 95_000, "CGST: ₹950.00"),  # Wrong! Expected ₹900.00
        _fact("sgst", 90_000, "SGST: ₹900.00"),
        _fact("grand_total", 1_200_000, "Total: ₹12,000.00"),  # Wrong! Expected ₹11,850.00
    ]
    result = compiler.verify(
        VerificationRequest(bundle=bundle, approved_facts=facts, approved_by_user=True)
    )
    assert result.verdict == Verdict.FAILED
    assert result.retry_eligible is False
    assert len(result.mismatches) == 2

    retry = decide_retry(result, attempt=1, max_retries=3)
    assert retry.should_retry is False
    assert retry.reason == RetryReason.NONE


def test_gst_split_exclusivity_failure() -> None:
    compiler = RuleCompiler()
    bundle = RuleBundle(
        document_id="inv-both-taxes",
        rules=[
            TaxSplitExclusivityRule(
                rule_id="excl_1",
                description="Cannot charge both CGST/SGST and IGST",
                cgst_field="cgst",
                sgst_field="sgst",
                igst_field="igst",
            )
        ],
    )
    facts = [
        _fact("cgst", 9_000, "CGST: ₹90.00"),
        _fact("sgst", 9_000, "SGST: ₹90.00"),
        _fact("igst", 18_000, "IGST: ₹180.00"),
    ]
    result = compiler.verify(
        VerificationRequest(bundle=bundle, approved_facts=facts, approved_by_user=True)
    )
    assert result.verdict == Verdict.FAILED
    assert result.mismatches[0].rule_id == "excl_1"


def test_inconsistent_base_rules_caught_before_facts_via_unsat_core() -> None:
    compiler = RuleCompiler()
    bundle = RuleBundle(
        document_id="inv-contradiction",
        rules=[
            TaxAmountRule(
                rule_id="tax_18pct",
                description="cgst = 9% of taxable",
                taxable_field="taxable",
                tax_field="cgst",
                rate_bps=900,
            ),
            FieldEqualsConstantRule(
                rule_id="cgst_zero",
                description="cgst must be 0",
                field="cgst",
                value=0,
            ),
            ComparisonRule(
                rule_id="positive_taxable",
                description="taxable >= 10000 paise",
                left_field="taxable",
                op=ComparisonOp.GTE,
                right_constant=10_000,
            ),
        ],
    )
    # Note: NO approved_facts supplied at all — still caught as inconsistent!
    result = compiler.verify(
        VerificationRequest(bundle=bundle, approved_facts=[], approved_by_user=True)
    )
    assert result.verdict == Verdict.INCONSISTENT_RULES
    assert result.consistency_ok is False
    core_ids = {item.rule_id for item in result.unsat_core}
    assert {"tax_18pct", "cgst_zero", "positive_taxable"} == core_ids

    retry = decide_retry(result, attempt=1, max_retries=3)
    assert retry.should_retry is False


def test_from_your_document_lookup_verdict() -> None:
    compiler = RuleCompiler()
    bundle = RuleBundle(
        document_id="rent-1",
        document_type=DocumentType.RENT_AGREEMENT,
        rules=[
            DirectLookupRule(
                rule_id="notice_period",
                description="Notice period clause",
                question="What is my notice period?",
                answer="Either party may terminate with 2 months written notice.",
                source=SourceQuote(
                    page=3,
                    line=14,
                    text="Either party may terminate this Agreement by giving 2 months written notice.",
                ),
            )
        ],
    )
    result = compiler.verify(
        VerificationRequest(bundle=bundle, approved_by_user=True)
    )
    assert result.verdict == Verdict.FROM_YOUR_DOCUMENT
    assert len(result.lookups) == 1
    assert result.lookups[0].source.page == 3


def test_cannot_verify_for_ambiguous_clause_and_missing_hsn() -> None:
    compiler = RuleCompiler()
    bundle = RuleBundle(
        document_id="rent-ambig",
        document_type=DocumentType.RENT_AGREEMENT,
        rules=[
            UnverifiableRule(
                rule_id="wear_tear",
                description="Normal wear and tear",
                reason="Subjective term 'reasonable wear and tear' cannot be reduced to logic.",
                clause_excerpt="Tenant shall maintain premises subject to reasonable wear and tear.",
            )
        ],
    )
    result = compiler.verify(VerificationRequest(bundle=bundle, approved_by_user=True))
    assert result.verdict == Verdict.CANNOT_VERIFY
    assert len(result.unverifiable_reasons) == 1

    unknown_hsn_bundle = RuleBundle(
        document_id="inv-unknown-hsn",
        rules=[
            GstRateScheduleRule(
                rule_id="gst_unknown",
                description="Unknown HSN lookup",
                hsn_sac="999999",
                invoice_date=date(2026, 12, 23),
                supply_type=SupplyType.INTRA_STATE,
                taxable_field="taxable",
                cgst_field="cgst",
                sgst_field="sgst",
                igst_field="igst",
            )
        ],
    )
    result2 = compiler.verify(
        VerificationRequest(bundle=unknown_hsn_bundle, approved_by_user=True)
    )
    assert result2.verdict == Verdict.CANNOT_VERIFY
    assert "999999" in result2.unverifiable_reasons[0]


def test_ungrounded_source_quote_triggers_bounded_retry() -> None:
    compiler = RuleCompiler()
    bundle = RuleBundle(
        document_id="inv-grounding",
        rules=[
            FieldEqualsConstantRule(
                rule_id="r1", description="check total", field="total", value=180_000
            )
        ],
    )
    result = compiler.verify(
        VerificationRequest(
            bundle=bundle,
            approved_facts=[_fact("total", 180_000, "Grand Total: ₹18,000.00")],
            source_text="Invoice #42\nGrand Total: ₹13,000.00\n",
            enforce_source_grounding=True,
            approved_by_user=True,
        )
    )
    assert result.verdict == Verdict.CANNOT_VERIFY
    assert result.retry_eligible is True
    assert result.retry_reason == RetryReason.UNGROUNDED_VALUE
    assert result.ungrounded_facts == ["total"]

    retry = decide_retry(result, attempt=1, max_retries=3)
    assert retry.should_retry is True
    assert retry.reason == RetryReason.UNGROUNDED_VALUE

    final_retry = decide_retry(result, attempt=3, max_retries=3)
    assert final_retry.should_retry is False


def test_half_of_total_split_mode_for_odd_paise() -> None:
    # taxable = 105 paise, 5% GST = 5.25 -> 5 paise total
    # half_of_total split -> CGST = 3, SGST = 2
    schedule = GstRateSchedule(
        [
            GstRateEntry(
                code="0902",
                code_type="HSN",
                description="Tea",
                rate_bps=500,
                cgst_bps=250,
                sgst_bps=250,
                igst_bps=500,
                effective_from=date(2017, 7, 1),
            )
        ]
    )
    compiler_custom = RuleCompiler(gst_schedule=schedule)
    bundle = RuleBundle(
        document_id="inv-odd-paise",
        rules=[
            GstRateScheduleRule(
                rule_id="gst_odd",
                description="Odd paise half_of_total split",
                hsn_sac="0902",
                invoice_date=date(2026, 12, 23),
                supply_type=SupplyType.INTRA_STATE,
                taxable_field="taxable",
                cgst_field="cgst",
                sgst_field="sgst",
                igst_field="igst",
                split_mode=TaxSplitMode.HALF_OF_TOTAL,
            )
        ],
    )
    result = compiler_custom.verify(
        VerificationRequest(
            bundle=bundle,
            approved_facts=[
                _fact("taxable", 105, "Taxable: ₹1.05"),
                _fact("cgst", 3, "CGST: ₹0.03"),
                _fact("sgst", 2, "SGST: ₹0.02"),
                _fact("igst", 0, "IGST: ₹0.00"),
            ],
            approved_by_user=True,
        )
    )
    assert result.verdict == Verdict.VERIFIED
