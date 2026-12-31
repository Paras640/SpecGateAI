"""Deterministic integer-paise JSON -> Z3 rule compiler.

Key guarantees:
- Zero floating-point math anywhere; currency is integer paise and rates are
  integer basis points (100 bps = 1%).
- Explicit ROUND_HALF_UP arithmetic in both Python and Z3.
- Effective-dated HSN/SAC lookup loaded from gst_rates.json.
- Consistency-first verification: runs solver.check() on base rules alone
  before asserting document facts, returning Inconsistent Rules with
  unsat_core() when base rules contradict each other.
- Smart retry policy: math/logic failures are final verdicts and never retried.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable

import z3

from backend.rule_schema import (
    ApprovedFact,
    ComparisonOp,
    ComparisonRule,
    DirectLookupRule,
    FieldEqualsConstantRule,
    GstRateScheduleRule,
    LineItemTaxableRule,
    LookupEntry,
    MismatchDetail,
    RetryDecision,
    RetryReason,
    Rule,
    RuleCheckResult,
    StrictSchema,
    SumEqualsRule,
    SupplyType,
    TaxAmountRule,
    TaxSplitExclusivityRule,
    TaxSplitMode,
    UnsatCoreDetail,
    UnverifiableRule,
    Verdict,
    VerificationRequest,
    VerificationResult,
    paise_to_rupees_str,
    round_half_up_div,
)

DEFAULT_GST_RATES_PATH = Path(__file__).with_name("gst_rates.json")
BPS_DENOMINATOR = 10_000
_WHITESPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Effective-dated GST rate schedule
# ---------------------------------------------------------------------------


class GstRateEntry(StrictSchema):
    code: str
    code_type: str
    description: str
    rate_bps: int
    cgst_bps: int
    sgst_bps: int
    igst_bps: int
    effective_from: date
    effective_to: date | None = None
    source_note: str | None = None


class GstRateSchedule:
    """Effective-dated lookup table for HSN/SAC GST rates (in basis points)."""

    def __init__(self, entries: Iterable[GstRateEntry]) -> None:
        self._by_code: dict[str, list[GstRateEntry]] = {}
        for entry in entries:
            self._by_code.setdefault(entry.code, []).append(entry)

    @classmethod
    def from_json_file(cls, path: Path | str = DEFAULT_GST_RATES_PATH) -> "GstRateSchedule":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        rates = raw.get("rates", [])
        if not isinstance(rates, list):
            raise ValueError("gst_rates.json 'rates' field must be a list")
        entries = [GstRateEntry.model_validate(item) for item in rates]
        return cls(entries)

    def lookup(self, hsn_sac: str, as_of: date) -> GstRateEntry | None:
        """Return the single rate effective on `as_of`, or None if missing."""
        candidates = self._by_code.get(hsn_sac, [])
        matches = [
            entry
            for entry in candidates
            if entry.effective_from <= as_of
            and (entry.effective_to is None or as_of <= entry.effective_to)
        ]
        if len(matches) > 1:
            raise ValueError(
                f"Overlapping effective GST rate entries for code {hsn_sac} on {as_of.isoformat()}"
            )
        return matches[0] if matches else None


# ---------------------------------------------------------------------------
# Exact integer ROUND_HALF_UP helper for Z3 (zero floats)
# ---------------------------------------------------------------------------


def z3_round_half_up_div(
    numerator: z3.ArithRef | int,
    denominator: int,
) -> z3.ArithRef:
    """Exact Z3 integer division matching Decimal ROUND_HALF_UP.

    Both branches divide a non-negative integer by a strictly positive integer,
    avoiding any ambiguity between Euclidean and truncating division.
    """
    if isinstance(denominator, bool) or not isinstance(denominator, int) or denominator <= 0:
        raise ValueError("denominator must be a strictly positive int")
    d2 = 2 * denominator
    return z3.If(
        numerator >= 0,
        (2 * numerator + denominator) / d2,
        -((2 * (-numerator) + denominator) / d2),
    )


# ---------------------------------------------------------------------------
# Grounding check (supports bounded retry on ungrounded values only)
# ---------------------------------------------------------------------------


def _normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip().casefold()


def check_source_grounding(
    approved_facts: Iterable[ApprovedFact],
    source_text: str,
) -> list[str]:
    """Return names of approved facts whose source quote is absent from text."""
    normalized_doc = _normalize_text(source_text)
    ungrounded: list[str] = []
    for fact in approved_facts:
        quote = _normalize_text(fact.source.text)
        if not quote or quote not in normalized_doc:
            ungrounded.append(fact.name)
    return ungrounded


def decide_retry(
    result: VerificationResult,
    *,
    attempt: int,
    max_retries: int = 3,
) -> RetryDecision:
    """Enforce the smart retry rule.

    - Math/logic failures (Failed) are final verdicts and NEVER retried.
    - Contradictory rules (Inconsistent Rules) are NEVER silently retried.
    - Only ungrounded-value errors flagged with retry_eligible=True may retry,
      bounded by max_retries.
    """
    if result.verdict in {
        Verdict.FAILED,
        Verdict.INCONSISTENT_RULES,
        Verdict.VERIFIED,
        Verdict.FROM_YOUR_DOCUMENT,
    }:
        return RetryDecision(
            should_retry=False,
            reason=RetryReason.NONE,
            attempt=attempt,
            max_retries=max_retries,
        )

    if result.retry_eligible and result.retry_reason == RetryReason.UNGROUNDED_VALUE:
        return RetryDecision(
            should_retry=attempt < max_retries,
            reason=RetryReason.UNGROUNDED_VALUE,
            attempt=attempt,
            max_retries=max_retries,
            error_message=(
                f"Ungrounded source quotes for facts: {', '.join(result.ungrounded_facts)}"
                if result.ungrounded_facts
                else result.summary
            ),
        )

    return RetryDecision(
        should_retry=False,
        reason=RetryReason.NONE,
        attempt=attempt,
        max_retries=max_retries,
    )


# ---------------------------------------------------------------------------
# Internal compilation artifacts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _TrackedConstraint:
    label: str
    rule_id: str
    description: str
    expr: z3.BoolRef


class _VarEnv:
    def __init__(self) -> None:
        self._vars: dict[str, z3.ArithRef] = {}

    def get(self, name: str) -> z3.ArithRef:
        var = self._vars.get(name)
        if var is None:
            var = z3.Int(name)
            self._vars[name] = var
        return var


# ---------------------------------------------------------------------------
# RuleCompiler
# ---------------------------------------------------------------------------


class RuleCompiler:
    """Compiles Pydantic-validated JSON rules into Z3 integer constraints."""

    def __init__(self, gst_schedule: GstRateSchedule | None = None) -> None:
        self.gst_schedule = (
            gst_schedule
            if gst_schedule is not None
            else GstRateSchedule.from_json_file(DEFAULT_GST_RATES_PATH)
        )

    # -- Constraint translation ---------------------------------------------

    def _compile_rule(
        self,
        rule: Rule,
        env: _VarEnv,
        resolved_rates: dict[str, GstRateEntry],
    ) -> list[_TrackedConstraint]:
        if isinstance(rule, FieldEqualsConstantRule):
            var = env.get(rule.field)
            return [
                _TrackedConstraint(
                    label=f"rule:{rule.rule_id}",
                    rule_id=rule.rule_id,
                    description=rule.description,
                    expr=(var == rule.value),
                )
            ]

        if isinstance(rule, ComparisonRule):
            left = env.get(rule.left_field)
            right = (
                env.get(rule.right_field)
                if rule.right_field is not None
                else rule.right_constant
            )
            assert right is not None
            expr = _comparison_expr(left, rule.op, right)
            return [
                _TrackedConstraint(
                    label=f"rule:{rule.rule_id}",
                    rule_id=rule.rule_id,
                    description=rule.description,
                    expr=expr,
                )
            ]

        if isinstance(rule, SumEqualsRule):
            target = env.get(rule.target_field)
            total = z3.Sum([term.sign * env.get(term.field) for term in rule.terms])
            return [
                _TrackedConstraint(
                    label=f"rule:{rule.rule_id}",
                    rule_id=rule.rule_id,
                    description=rule.description,
                    expr=(target == total),
                )
            ]

        if isinstance(rule, LineItemTaxableRule):
            qty = env.get(rule.qty_field)
            unit_price = env.get(rule.unit_price_field)
            taxable = env.get(rule.taxable_field)
            gross = z3_round_half_up_div(qty * unit_price, rule.qty_scale)
            expected = gross - env.get(rule.discount_field) if rule.discount_field else gross
            return [
                _TrackedConstraint(
                    label=f"rule:{rule.rule_id}",
                    rule_id=rule.rule_id,
                    description=rule.description,
                    expr=(taxable == expected),
                )
            ]

        if isinstance(rule, TaxAmountRule):
            taxable = env.get(rule.taxable_field)
            tax = env.get(rule.tax_field)
            expected = z3_round_half_up_div(taxable * rule.rate_bps, BPS_DENOMINATOR)
            return [
                _TrackedConstraint(
                    label=f"rule:{rule.rule_id}",
                    rule_id=rule.rule_id,
                    description=rule.description,
                    expr=(tax == expected),
                )
            ]

        if isinstance(rule, TaxSplitExclusivityRule):
            cgst = env.get(rule.cgst_field)
            sgst = env.get(rule.sgst_field)
            igst = env.get(rule.igst_field)
            non_negative = z3.And(cgst >= 0, sgst >= 0, igst >= 0)
            exclusive = z3.Or(
                z3.And(cgst == 0, sgst == 0),
                igst == 0,
            )
            return [
                _TrackedConstraint(
                    label=f"rule:{rule.rule_id}:exclusivity",
                    rule_id=rule.rule_id,
                    description=rule.description,
                    expr=z3.And(non_negative, exclusive),
                )
            ]

        if isinstance(rule, GstRateScheduleRule):
            rate = resolved_rates[rule.rule_id]
            taxable = env.get(rule.taxable_field)
            cgst = env.get(rule.cgst_field)
            sgst = env.get(rule.sgst_field)
            igst = env.get(rule.igst_field)

            constraints: list[_TrackedConstraint] = []
            if rule.supply_type == SupplyType.INTRA_STATE:
                if rule.split_mode == TaxSplitMode.PER_COMPONENT:
                    exp_cgst = z3_round_half_up_div(taxable * rate.cgst_bps, BPS_DENOMINATOR)
                    exp_sgst = z3_round_half_up_div(taxable * rate.sgst_bps, BPS_DENOMINATOR)
                else:
                    total_tax = z3_round_half_up_div(taxable * rate.rate_bps, BPS_DENOMINATOR)
                    exp_cgst = (total_tax + 1) / 2
                    exp_sgst = total_tax / 2

                constraints.extend(
                    [
                        _TrackedConstraint(
                            label=f"rule:{rule.rule_id}:cgst",
                            rule_id=rule.rule_id,
                            description=f"{rule.description} (CGST {rate.cgst_bps} bps)",
                            expr=(cgst == exp_cgst),
                        ),
                        _TrackedConstraint(
                            label=f"rule:{rule.rule_id}:sgst",
                            rule_id=rule.rule_id,
                            description=f"{rule.description} (SGST {rate.sgst_bps} bps)",
                            expr=(sgst == exp_sgst),
                        ),
                        _TrackedConstraint(
                            label=f"rule:{rule.rule_id}:igst_zero",
                            rule_id=rule.rule_id,
                            description=f"{rule.description} (IGST must be 0 for intra-state)",
                            expr=(igst == 0),
                        ),
                    ]
                )
            elif rule.supply_type == SupplyType.INTER_STATE:
                exp_igst = z3_round_half_up_div(taxable * rate.igst_bps, BPS_DENOMINATOR)
                constraints.extend(
                    [
                        _TrackedConstraint(
                            label=f"rule:{rule.rule_id}:cgst_zero",
                            rule_id=rule.rule_id,
                            description=f"{rule.description} (CGST must be 0 for inter-state)",
                            expr=(cgst == 0),
                        ),
                        _TrackedConstraint(
                            label=f"rule:{rule.rule_id}:sgst_zero",
                            rule_id=rule.rule_id,
                            description=f"{rule.description} (SGST must be 0 for inter-state)",
                            expr=(sgst == 0),
                        ),
                        _TrackedConstraint(
                            label=f"rule:{rule.rule_id}:igst",
                            rule_id=rule.rule_id,
                            description=f"{rule.description} (IGST {rate.igst_bps} bps)",
                            expr=(igst == exp_igst),
                        ),
                    ]
                )
            else:  # SupplyType.EXEMPT
                constraints.extend(
                    [
                        _TrackedConstraint(
                            label=f"rule:{rule.rule_id}:cgst_zero",
                            rule_id=rule.rule_id,
                            description=f"{rule.description} (CGST must be 0 for exempt supply)",
                            expr=(cgst == 0),
                        ),
                        _TrackedConstraint(
                            label=f"rule:{rule.rule_id}:sgst_zero",
                            rule_id=rule.rule_id,
                            description=f"{rule.description} (SGST must be 0 for exempt supply)",
                            expr=(sgst == 0),
                        ),
                        _TrackedConstraint(
                            label=f"rule:{rule.rule_id}:igst_zero",
                            rule_id=rule.rule_id,
                            description=f"{rule.description} (IGST must be 0 for exempt supply)",
                            expr=(igst == 0),
                        ),
                    ]
                )
            return constraints

        raise TypeError(f"Unsupported deterministic rule type: {type(rule).__name__}")

    # -- Concrete mismatch diagnostics -------------------------------------

    def _diagnose_rule(
        self,
        rule: Rule,
        facts: dict[str, int],
        resolved_rates: dict[str, GstRateEntry],
    ) -> list[MismatchDetail]:
        """Compute exact integer expected vs actual mismatches when facts exist."""
        mismatches: list[MismatchDetail] = []

        if isinstance(rule, FieldEqualsConstantRule):
            if rule.field in facts and facts[rule.field] != rule.value:
                actual = facts[rule.field]
                mismatches.append(
                    MismatchDetail(
                        rule_id=rule.rule_id,
                        field=rule.field,
                        expected=rule.value,
                        actual=actual,
                        diff=actual - rule.value,
                        message=(
                            f"{rule.field}: expected {rule.value}, got {actual}"
                        ),
                    )
                )

        elif isinstance(rule, ComparisonRule):
            if rule.left_field in facts:
                left = facts[rule.left_field]
                if rule.right_field is not None:
                    if rule.right_field not in facts:
                        return mismatches
                    right = facts[rule.right_field]
                    rhs_desc = f"{rule.right_field} ({right})"
                else:
                    assert rule.right_constant is not None
                    right = rule.right_constant
                    rhs_desc = str(right)

                if not _eval_comparison(left, rule.op, right):
                    mismatches.append(
                        MismatchDetail(
                            rule_id=rule.rule_id,
                            field=rule.left_field,
                            expected=right,
                            actual=left,
                            diff=left - right,
                            message=(
                                f"{rule.left_field} ({left}) failed {rule.op.value} {rhs_desc}"
                            ),
                        )
                    )

        elif isinstance(rule, SumEqualsRule):
            required = [rule.target_field, *(t.field for t in rule.terms)]
            if all(name in facts for name in required):
                expected = sum(t.sign * facts[t.field] for t in rule.terms)
                actual = facts[rule.target_field]
                if actual != expected:
                    diff = actual - expected
                    mismatches.append(
                        MismatchDetail(
                            rule_id=rule.rule_id,
                            field=rule.target_field,
                            expected=expected,
                            actual=actual,
                            diff=diff,
                            message=(
                                f"{rule.target_field}: expected ₹{paise_to_rupees_str(expected)}, "
                                f"got ₹{paise_to_rupees_str(actual)} "
                                f"(diff ₹{paise_to_rupees_str(diff)})"
                            ),
                        )
                    )

        elif isinstance(rule, LineItemTaxableRule):
            required = [rule.qty_field, rule.unit_price_field, rule.taxable_field]
            if rule.discount_field:
                required.append(rule.discount_field)
            if all(name in facts for name in required):
                gross = round_half_up_div(
                    facts[rule.qty_field] * facts[rule.unit_price_field],
                    rule.qty_scale,
                )
                discount = facts[rule.discount_field] if rule.discount_field else 0
                expected = gross - discount
                actual = facts[rule.taxable_field]
                if actual != expected:
                    diff = actual - expected
                    mismatches.append(
                        MismatchDetail(
                            rule_id=rule.rule_id,
                            field=rule.taxable_field,
                            expected=expected,
                            actual=actual,
                            diff=diff,
                            message=(
                                f"{rule.taxable_field}: expected ₹{paise_to_rupees_str(expected)}, "
                                f"got ₹{paise_to_rupees_str(actual)} "
                                f"(diff ₹{paise_to_rupees_str(diff)})"
                            ),
                        )
                    )

        elif isinstance(rule, TaxAmountRule):
            if rule.taxable_field in facts and rule.tax_field in facts:
                expected = round_half_up_div(
                    facts[rule.taxable_field] * rule.rate_bps,
                    BPS_DENOMINATOR,
                )
                actual = facts[rule.tax_field]
                if actual != expected:
                    diff = actual - expected
                    mismatches.append(
                        MismatchDetail(
                            rule_id=rule.rule_id,
                            field=rule.tax_field,
                            expected=expected,
                            actual=actual,
                            diff=diff,
                            message=(
                                f"{rule.tax_field} ({rule.rate_bps} bps): expected "
                                f"₹{paise_to_rupees_str(expected)}, got ₹{paise_to_rupees_str(actual)} "
                                f"(diff ₹{paise_to_rupees_str(diff)})"
                            ),
                        )
                    )

        elif isinstance(rule, TaxSplitExclusivityRule):
            if all(k in facts for k in (rule.cgst_field, rule.sgst_field, rule.igst_field)):
                cgst = facts[rule.cgst_field]
                sgst = facts[rule.sgst_field]
                igst = facts[rule.igst_field]
                if cgst < 0 or sgst < 0 or igst < 0:
                    mismatches.append(
                        MismatchDetail(
                            rule_id=rule.rule_id,
                            message="GST components (CGST/SGST/IGST) cannot be negative.",
                        )
                    )
                elif (cgst > 0 or sgst > 0) and igst > 0:
                    mismatches.append(
                        MismatchDetail(
                            rule_id=rule.rule_id,
                            field=rule.igst_field,
                            expected=0,
                            actual=igst,
                            diff=igst,
                            message=(
                                "Invalid GST split: both CGST/SGST and IGST are non-zero."
                            ),
                        )
                    )

        elif isinstance(rule, GstRateScheduleRule):
            rate = resolved_rates[rule.rule_id]
            required = [
                rule.taxable_field,
                rule.cgst_field,
                rule.sgst_field,
                rule.igst_field,
            ]
            if all(k in facts for k in required):
                taxable = facts[rule.taxable_field]
                cgst = facts[rule.cgst_field]
                sgst = facts[rule.sgst_field]
                igst = facts[rule.igst_field]

                if rule.supply_type == SupplyType.INTRA_STATE:
                    if rule.split_mode == TaxSplitMode.PER_COMPONENT:
                        exp_cgst = round_half_up_div(taxable * rate.cgst_bps, BPS_DENOMINATOR)
                        exp_sgst = round_half_up_div(taxable * rate.sgst_bps, BPS_DENOMINATOR)
                    else:
                        total_tax = round_half_up_div(taxable * rate.rate_bps, BPS_DENOMINATOR)
                        exp_cgst = (total_tax + 1) // 2
                        exp_sgst = total_tax // 2
                    exp_igst = 0
                elif rule.supply_type == SupplyType.INTER_STATE:
                    exp_cgst = 0
                    exp_sgst = 0
                    exp_igst = round_half_up_div(taxable * rate.igst_bps, BPS_DENOMINATOR)
                else:
                    exp_cgst = 0
                    exp_sgst = 0
                    exp_igst = 0

                for field_name, exp_val, act_val, label in (
                    (rule.cgst_field, exp_cgst, cgst, "CGST"),
                    (rule.sgst_field, exp_sgst, sgst, "SGST"),
                    (rule.igst_field, exp_igst, igst, "IGST"),
                ):
                    if act_val != exp_val:
                        diff = act_val - exp_val
                        mismatches.append(
                            MismatchDetail(
                                rule_id=rule.rule_id,
                                field=field_name,
                                expected=exp_val,
                                actual=act_val,
                                diff=diff,
                                message=(
                                    f"{label} for HSN/SAC {rule.hsn_sac} ({rate.rate_bps} bps): "
                                    f"expected ₹{paise_to_rupees_str(exp_val)}, "
                                    f"got ₹{paise_to_rupees_str(act_val)} "
                                    f"(diff ₹{paise_to_rupees_str(diff)})"
                                ),
                            )
                        )

        return mismatches

    # -- Main verification entry point -------------------------------------

    def verify(self, request: VerificationRequest) -> VerificationResult:
        bundle = request.bundle

        # 0. Human approval gate (Promise Check)
        if not request.approved_by_user:
            return VerificationResult(
                document_id=bundle.document_id,
                verdict=Verdict.CANNOT_VERIFY,
                summary="Verification blocked: user approval gate has not been confirmed.",
                consistency_ok=True,
                retry_eligible=False,
                unverifiable_reasons=["approved_by_user is False"],
            )

        # 1. Partition rules & resolve effective-dated GST rates
        deterministic_rules: list[Rule] = []
        lookups: list[LookupEntry] = []
        unverifiable_reasons: list[str] = []
        rule_results: list[RuleCheckResult] = []
        resolved_rates: dict[str, GstRateEntry] = {}
        applied_gst_rates: dict[str, int] = {}

        for rule in bundle.rules:
            if isinstance(rule, DirectLookupRule):
                lookups.append(
                    LookupEntry(
                        rule_id=rule.rule_id,
                        question=rule.question,
                        answer=rule.answer,
                        source=rule.source,
                    )
                )
                rule_results.append(
                    RuleCheckResult(
                        rule_id=rule.rule_id,
                        rule_type=rule.rule_type,
                        verdict=Verdict.FROM_YOUR_DOCUMENT,
                        message=f"Direct lookup (p.{rule.source.page}): {rule.answer}",
                    )
                )
            elif isinstance(rule, UnverifiableRule):
                unverifiable_reasons.append(f"{rule.rule_id}: {rule.reason}")
                rule_results.append(
                    RuleCheckResult(
                        rule_id=rule.rule_id,
                        rule_type=rule.rule_type,
                        verdict=Verdict.CANNOT_VERIFY,
                        message=rule.reason,
                    )
                )
            elif isinstance(rule, GstRateScheduleRule):
                try:
                    rate = self.gst_schedule.lookup(rule.hsn_sac, rule.invoice_date)
                except ValueError as exc:
                    reason = str(exc)
                    unverifiable_reasons.append(f"{rule.rule_id}: {reason}")
                    rule_results.append(
                        RuleCheckResult(
                            rule_id=rule.rule_id,
                            rule_type=rule.rule_type,
                            verdict=Verdict.CANNOT_VERIFY,
                            message=reason,
                        )
                    )
                    continue

                if rate is None:
                    reason = (
                        f"No effective GST rate found for HSN/SAC {rule.hsn_sac} "
                        f"on {rule.invoice_date.isoformat()}."
                    )
                    unverifiable_reasons.append(f"{rule.rule_id}: {reason}")
                    rule_results.append(
                        RuleCheckResult(
                            rule_id=rule.rule_id,
                            rule_type=rule.rule_type,
                            verdict=Verdict.CANNOT_VERIFY,
                            message=reason,
                        )
                    )
                else:
                    if rule.supply_type == SupplyType.EXEMPT and rate.rate_bps != 0:
                        reason = (
                            f"HSN/SAC {rule.hsn_sac} has non-zero schedule rate "
                            f"({rate.rate_bps} bps) on {rule.invoice_date.isoformat()}, "
                            "but rule marks supply as exempt."
                        )
                        unverifiable_reasons.append(f"{rule.rule_id}: {reason}")
                        rule_results.append(
                            RuleCheckResult(
                                rule_id=rule.rule_id,
                                rule_type=rule.rule_type,
                                verdict=Verdict.CANNOT_VERIFY,
                                message=reason,
                            )
                        )
                        continue
                    resolved_rates[rule.rule_id] = rate
                    applied_gst_rates[rule.hsn_sac] = rate.rate_bps
                    deterministic_rules.append(rule)
            else:
                deterministic_rules.append(rule)

        # 2. Consistency-first check on base rules alone (NO fact equalities yet)
        env = _VarEnv()
        all_constraints: list[_TrackedConstraint] = []
        track_meta: dict[str, _TrackedConstraint] = {}

        base_solver = z3.Solver()
        base_solver.set(unsat_core=True)

        for rule in deterministic_rules:
            compiled = self._compile_rule(rule, env, resolved_rates)
            all_constraints.extend(compiled)
            for tc in compiled:
                track_meta[tc.label] = tc
                base_solver.assert_and_track(tc.expr, z3.Bool(tc.label))

        if deterministic_rules and base_solver.check() == z3.unsat:
            core_details: list[UnsatCoreDetail] = []
            for sym in base_solver.unsat_core():
                label = str(sym)
                meta = track_meta.get(label)
                if meta is not None:
                    core_details.append(
                        UnsatCoreDetail(
                            rule_id=meta.rule_id,
                            constraint_label=label,
                            description=meta.description,
                        )
                    )
                else:
                    core_details.append(
                        UnsatCoreDetail(
                            rule_id=label,
                            constraint_label=label,
                            description="Conflicting constraint",
                        )
                    )
            return VerificationResult(
                document_id=bundle.document_id,
                verdict=Verdict.INCONSISTENT_RULES,
                summary=(
                    "Base rules are mutually contradictory; "
                    "verification stopped before testing document values."
                ),
                consistency_ok=False,
                retry_eligible=False,
                rule_results=rule_results,
                unsat_core=core_details,
                lookups=lookups,
                unverifiable_reasons=unverifiable_reasons,
                applied_gst_rates=applied_gst_rates,
            )

        # 3. Optional source-quote grounding check (supports bounded retry)
        if request.enforce_source_grounding and request.source_text is not None:
            ungrounded = check_source_grounding(
                request.approved_facts,
                request.source_text,
            )
            if ungrounded:
                return VerificationResult(
                    document_id=bundle.document_id,
                    verdict=Verdict.CANNOT_VERIFY,
                    summary=(
                        "Source quote grounding failed for approved facts: "
                        + ", ".join(ungrounded)
                    ),
                    consistency_ok=True,
                    retry_eligible=True,
                    retry_reason=RetryReason.UNGROUNDED_VALUE,
                    rule_results=rule_results,
                    lookups=lookups,
                    unverifiable_reasons=unverifiable_reasons,
                    ungrounded_facts=ungrounded,
                    applied_gst_rates=applied_gst_rates,
                )

        # 4. Pure lookup / unverifiable bundle (no deterministic rules to solve)
        if not deterministic_rules:
            if unverifiable_reasons:
                return VerificationResult(
                    document_id=bundle.document_id,
                    verdict=Verdict.CANNOT_VERIFY,
                    summary="No verifiable rules; unresolved or ambiguous clauses present.",
                    consistency_ok=True,
                    retry_eligible=False,
                    rule_results=rule_results,
                    lookups=lookups,
                    unverifiable_reasons=unverifiable_reasons,
                    applied_gst_rates=applied_gst_rates,
                )
            return VerificationResult(
                document_id=bundle.document_id,
                verdict=Verdict.FROM_YOUR_DOCUMENT,
                summary="Direct lookup answered from source document quotes.",
                consistency_ok=True,
                retry_eligible=False,
                rule_results=rule_results,
                lookups=lookups,
                applied_gst_rates=applied_gst_rates,
            )

        # 5. Assert approved facts and verify every deterministic rule
        facts_map = {fact.name: fact.value for fact in request.approved_facts}
        all_mismatches: list[MismatchDetail] = []

        # Per-rule Z3 + concrete diagnostic check so ALL mismatches are surfaced
        for rule in deterministic_rules:
            local_env = _VarEnv()
            local_solver = z3.Solver()
            local_solver.set(unsat_core=True)

            compiled = self._compile_rule(rule, local_env, resolved_rates)
            for tc in compiled:
                local_solver.assert_and_track(tc.expr, z3.Bool(tc.label))
            for name, val in facts_map.items():
                local_solver.assert_and_track(
                    local_env.get(name) == val,
                    z3.Bool(f"fact:{name}"),
                )

            if local_solver.check() == z3.unsat:
                mismatches = self._diagnose_rule(rule, facts_map, resolved_rates)
                if not mismatches:
                    mismatches = [
                        MismatchDetail(
                            rule_id=rule.rule_id,
                            message=f"Rule {rule.rule_id} failed against approved values: {rule.description}",
                        )
                    ]
                all_mismatches.extend(mismatches)
                rule_results.append(
                    RuleCheckResult(
                        rule_id=rule.rule_id,
                        rule_type=rule.rule_type,
                        verdict=Verdict.FAILED,
                        message="; ".join(m.message for m in mismatches),
                        mismatches=mismatches,
                    )
                )
            else:
                rule_results.append(
                    RuleCheckResult(
                        rule_id=rule.rule_id,
                        rule_type=rule.rule_type,
                        verdict=Verdict.VERIFIED,
                        message=f"Passed: {rule.description}",
                    )
                )

        # Joint solver check across ALL rules + approved facts simultaneously
        claim_solver = z3.Solver()
        claim_solver.set(unsat_core=True)
        for tc in all_constraints:
            claim_solver.assert_and_track(tc.expr, z3.Bool(tc.label))
        for name, val in facts_map.items():
            claim_solver.assert_and_track(
                env.get(name) == val,
                z3.Bool(f"fact:{name}"),
            )

        joint_status = claim_solver.check()
        if joint_status == z3.unsat and not all_mismatches:
            core_names = [str(sym) for sym in claim_solver.unsat_core()]
            all_mismatches.append(
                MismatchDetail(
                    rule_id="joint_check",
                    message=(
                        "Combined rules failed against approved values. "
                        f"Conflicting constraints: {', '.join(core_names)}"
                    ),
                )
            )

        # 6. Final verdict precedence:
        #    Inconsistent Rules (handled above) > Failed > Cannot Verify > Verified
        if all_mismatches:
            return VerificationResult(
                document_id=bundle.document_id,
                verdict=Verdict.FAILED,
                summary=(
                    f"Verification failed with {len(all_mismatches)} mismatch(es). "
                    "This is a final verdict and will not be retried."
                ),
                consistency_ok=True,
                retry_eligible=False,
                rule_results=rule_results,
                mismatches=all_mismatches,
                lookups=lookups,
                unverifiable_reasons=unverifiable_reasons,
                applied_gst_rates=applied_gst_rates,
            )

        if unverifiable_reasons:
            return VerificationResult(
                document_id=bundle.document_id,
                verdict=Verdict.CANNOT_VERIFY,
                summary=(
                    "Deterministic checks passed, but one or more clauses could not be verified."
                ),
                consistency_ok=True,
                retry_eligible=False,
                rule_results=rule_results,
                lookups=lookups,
                unverifiable_reasons=unverifiable_reasons,
                applied_gst_rates=applied_gst_rates,
            )

        if joint_status == z3.unknown:
            return VerificationResult(
                document_id=bundle.document_id,
                verdict=Verdict.CANNOT_VERIFY,
                summary="Solver returned unknown; verification could not complete deterministically.",
                consistency_ok=True,
                retry_eligible=False,
                rule_results=rule_results,
                lookups=lookups,
                unverifiable_reasons=["Z3 solver returned unknown"],
                applied_gst_rates=applied_gst_rates,
            )

        return VerificationResult(
            document_id=bundle.document_id,
            verdict=Verdict.VERIFIED,
            summary="All rules verified deterministically against user-approved inputs.",
            consistency_ok=True,
            retry_eligible=False,
            rule_results=rule_results,
            lookups=lookups,
            applied_gst_rates=applied_gst_rates,
        )


# ---------------------------------------------------------------------------
# Comparison operators
# ---------------------------------------------------------------------------


def _comparison_expr(
    left: z3.ArithRef,
    op: ComparisonOp,
    right: z3.ArithRef | int,
) -> z3.BoolRef:
    if op == ComparisonOp.EQ:
        return left == right
    if op == ComparisonOp.NE:
        return left != right
    if op == ComparisonOp.LT:
        return left < right
    if op == ComparisonOp.LTE:
        return left <= right
    if op == ComparisonOp.GT:
        return left > right
    if op == ComparisonOp.GTE:
        return left >= right
    raise ValueError(f"unsupported comparison operator: {op}")


def _eval_comparison(left: int, op: ComparisonOp, right: int) -> bool:
    if op == ComparisonOp.EQ:
        return left == right
    if op == ComparisonOp.NE:
        return left != right
    if op == ComparisonOp.LT:
        return left < right
    if op == ComparisonOp.LTE:
        return left <= right
    if op == ComparisonOp.GT:
        return left > right
    if op == ComparisonOp.GTE:
        return left >= right
    raise ValueError(f"unsupported comparison operator: {op}")
