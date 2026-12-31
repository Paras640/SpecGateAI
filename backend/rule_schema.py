"""Strict Pydantic v2 JSON rule schema for deterministic verification.

Zero floats are permitted for monetary values or tax rates:
- Currency values are integer paise (1 INR = 100 paise).
- Tax rates are integer basis points (100 bps = 1.00%, 1800 bps = 18.00%).
- Rounding follows explicit ROUND_HALF_UP arithmetic.
- No executable code is accepted or evaluated anywhere in the schema.
"""

from __future__ import annotations

import json
import re
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from enum import Enum
from typing import Annotated, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)

IDENTIFIER_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
HSN_SAC_PATTERN = re.compile(r"^\d{4,8}$")
RULE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


# ---------------------------------------------------------------------------
# Exact integer money & rounding helpers (zero floats)
# ---------------------------------------------------------------------------


def round_half_up_div(numerator: int, denominator: int) -> int:
    """Exact integer division matching Decimal ROUND_HALF_UP (away from zero)."""
    if isinstance(numerator, bool) or not isinstance(numerator, int):
        raise TypeError("numerator must be an int")
    if isinstance(denominator, bool) or not isinstance(denominator, int):
        raise TypeError("denominator must be an int")
    if denominator <= 0:
        raise ValueError("denominator must be strictly positive")

    d2 = 2 * denominator
    if numerator >= 0:
        return (2 * numerator + denominator) // d2
    return -((2 * (-numerator) + denominator) // d2)


def rupees_to_paise(amount: str | Decimal | int) -> int:
    """Convert INR rupees (str, Decimal, or int) into exact integer paise.

    Explicitly rejects floats to prevent binary floating-point rounding bugs.
    """
    if isinstance(amount, bool):
        raise TypeError("amount cannot be a bool")
    if isinstance(amount, float):
        raise TypeError("float is disallowed for money; pass str, Decimal, or int")

    if isinstance(amount, int):
        return amount * 100

    if isinstance(amount, str):
        cleaned = amount.strip().replace(",", "")
        if not cleaned:
            raise ValueError("amount string cannot be empty")
        try:
            dec = Decimal(cleaned)
        except InvalidOperation as exc:
            raise ValueError(f"invalid monetary amount: {amount!r}") from exc
    elif isinstance(amount, Decimal):
        dec = amount
    else:
        raise TypeError(f"unsupported amount type: {type(amount).__name__}")

    if not dec.is_finite():
        raise ValueError("amount must be finite")

    paise = (dec * Decimal(100)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return int(paise)


def paise_to_rupees_str(paise: int) -> str:
    """Format integer paise as an exact INR string with 2 decimal places."""
    if isinstance(paise, bool) or not isinstance(paise, int):
        raise TypeError("paise must be an int")
    sign = "-" if paise < 0 else ""
    abs_p = abs(paise)
    rupees, rem = divmod(abs_p, 100)
    return f"{sign}{rupees}.{rem:02d}"


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Verdict(str, Enum):
    """The 5 deterministic verification verdict states."""

    VERIFIED = "Verified"
    FAILED = "Failed"
    FROM_YOUR_DOCUMENT = "From your document"
    CANNOT_VERIFY = "Cannot Verify"
    INCONSISTENT_RULES = "Inconsistent Rules"


class RoundingPolicy(str, Enum):
    ROUND_HALF_UP = "ROUND_HALF_UP"


class SupplyType(str, Enum):
    INTRA_STATE = "intra_state"
    INTER_STATE = "inter_state"
    EXEMPT = "exempt"


class TaxSplitMode(str, Enum):
    PER_COMPONENT = "per_component"
    HALF_OF_TOTAL = "half_of_total"


class ComparisonOp(str, Enum):
    EQ = "eq"
    NE = "ne"
    LT = "lt"
    LTE = "lte"
    GT = "gt"
    GTE = "gte"


class DocumentType(str, Enum):
    GST_INVOICE = "gst_invoice"
    RENT_AGREEMENT = "rent_agreement"
    INSURANCE_POLICY = "insurance_policy"
    LOAN_AGREEMENT = "loan_agreement"
    GENERIC = "generic"


class FactUnit(str, Enum):
    PAISE = "paise"
    COUNT = "count"
    BPS = "bps"
    SCALED_QTY = "scaled_qty"


class RetryReason(str, Enum):
    NONE = "none"
    SCHEMA_ERROR = "schema_error"
    UNGROUNDED_VALUE = "ungrounded_value"


# ---------------------------------------------------------------------------
# Shared strict base model
# ---------------------------------------------------------------------------


class StrictSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


# ---------------------------------------------------------------------------
# Grounding & approved facts
# ---------------------------------------------------------------------------


class SourceQuote(StrictSchema):
    """Exact source reference captured for the human approval gate."""

    page: StrictInt = Field(ge=1)
    line: StrictInt | None = Field(default=None, ge=1)
    text: str = Field(min_length=1, max_length=1000)
    field_name: str | None = Field(default=None, max_length=128)


class ApprovedFact(StrictSchema):
    """Single extracted value presented to and approved by the user."""

    name: str = Field(min_length=1, max_length=64)
    value: StrictInt
    unit: FactUnit = FactUnit.PAISE
    source: SourceQuote
    display_value: str | None = Field(default=None, max_length=128)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        if not IDENTIFIER_PATTERN.match(v):
            raise ValueError(f"invalid fact identifier {v!r}; use lowercase snake_case")
        return v


# ---------------------------------------------------------------------------
# Rule definitions (strict discriminated union; zero executable code)
# ---------------------------------------------------------------------------


class _BaseRule(StrictSchema):
    rule_id: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=300)
    source: SourceQuote | None = None

    @field_validator("rule_id")
    @classmethod
    def _validate_rule_id(cls, v: str) -> str:
        if not RULE_ID_PATTERN.match(v):
            raise ValueError(f"invalid rule_id {v!r}")
        return v


class FieldEqualsConstantRule(_BaseRule):
    rule_type: Literal["field_equals_constant"] = "field_equals_constant"
    field: str
    value: StrictInt

    @field_validator("field")
    @classmethod
    def _validate_field(cls, v: str) -> str:
        if not IDENTIFIER_PATTERN.match(v):
            raise ValueError(f"invalid field identifier {v!r}")
        return v


class ComparisonRule(_BaseRule):
    rule_type: Literal["comparison"] = "comparison"
    left_field: str
    op: ComparisonOp
    right_field: str | None = None
    right_constant: StrictInt | None = None

    @field_validator("left_field", "right_field")
    @classmethod
    def _validate_fields(cls, v: str | None) -> str | None:
        if v is not None and not IDENTIFIER_PATTERN.match(v):
            raise ValueError(f"invalid field identifier {v!r}")
        return v

    @model_validator(mode="after")
    def _validate_rhs(self) -> "ComparisonRule":
        has_field = self.right_field is not None
        has_const = self.right_constant is not None
        if has_field == has_const:
            raise ValueError("provide exactly one of right_field or right_constant")
        return self


class SumTerm(StrictSchema):
    field: str
    sign: Literal[1, -1] = 1

    @field_validator("field")
    @classmethod
    def _validate_field(cls, v: str) -> str:
        if not IDENTIFIER_PATTERN.match(v):
            raise ValueError(f"invalid field identifier {v!r}")
        return v


class SumEqualsRule(_BaseRule):
    rule_type: Literal["sum_equals"] = "sum_equals"
    target_field: str
    terms: list[SumTerm] = Field(min_length=1, max_length=200)

    @field_validator("target_field")
    @classmethod
    def _validate_target(cls, v: str) -> str:
        if not IDENTIFIER_PATTERN.match(v):
            raise ValueError(f"invalid field identifier {v!r}")
        return v


class LineItemTaxableRule(_BaseRule):
    """taxable == ROUND_HALF_UP(qty * unit_price / qty_scale) - discount."""

    rule_type: Literal["line_item_taxable"] = "line_item_taxable"
    qty_field: str
    unit_price_field: str
    taxable_field: str
    discount_field: str | None = None
    qty_scale: StrictInt = Field(default=1, ge=1, le=1_000_000)
    rounding_policy: RoundingPolicy = RoundingPolicy.ROUND_HALF_UP

    @field_validator("qty_field", "unit_price_field", "taxable_field", "discount_field")
    @classmethod
    def _validate_fields(cls, v: str | None) -> str | None:
        if v is not None and not IDENTIFIER_PATTERN.match(v):
            raise ValueError(f"invalid field identifier {v!r}")
        return v


class TaxAmountRule(_BaseRule):
    """tax == ROUND_HALF_UP(taxable * rate_bps / 10000)."""

    rule_type: Literal["tax_amount"] = "tax_amount"
    taxable_field: str
    tax_field: str
    rate_bps: StrictInt = Field(ge=0, le=10000)
    rounding_policy: RoundingPolicy = RoundingPolicy.ROUND_HALF_UP

    @field_validator("taxable_field", "tax_field")
    @classmethod
    def _validate_fields(cls, v: str) -> str:
        if not IDENTIFIER_PATTERN.match(v):
            raise ValueError(f"invalid field identifier {v!r}")
        return v


class GstRateScheduleRule(_BaseRule):
    """Verifies CGST/SGST/IGST against effective-dated gst_rates.json."""

    rule_type: Literal["gst_rate_schedule"] = "gst_rate_schedule"
    hsn_sac: str
    invoice_date: date
    supply_type: SupplyType
    taxable_field: str
    cgst_field: str
    sgst_field: str
    igst_field: str
    split_mode: TaxSplitMode = TaxSplitMode.PER_COMPONENT
    rounding_policy: RoundingPolicy = RoundingPolicy.ROUND_HALF_UP

    @field_validator("hsn_sac")
    @classmethod
    def _validate_hsn_sac(cls, v: str) -> str:
        if not HSN_SAC_PATTERN.match(v):
            raise ValueError(f"invalid HSN/SAC code {v!r}; expected 4 to 8 digits")
        return v

    @field_validator("taxable_field", "cgst_field", "sgst_field", "igst_field")
    @classmethod
    def _validate_fields(cls, v: str) -> str:
        if not IDENTIFIER_PATTERN.match(v):
            raise ValueError(f"invalid field identifier {v!r}")
        return v


class TaxSplitExclusivityRule(_BaseRule):
    """Intra-state (CGST/SGST) and inter-state (IGST) cannot both be non-zero."""

    rule_type: Literal["tax_split_exclusivity"] = "tax_split_exclusivity"
    cgst_field: str
    sgst_field: str
    igst_field: str

    @field_validator("cgst_field", "sgst_field", "igst_field")
    @classmethod
    def _validate_fields(cls, v: str) -> str:
        if not IDENTIFIER_PATTERN.match(v):
            raise ValueError(f"invalid field identifier {v!r}")
        return v


class DirectLookupRule(_BaseRule):
    """Direct grounded lookup answer with exact quote and page number."""

    rule_type: Literal["direct_lookup"] = "direct_lookup"
    question: str = Field(min_length=1, max_length=500)
    answer: str = Field(min_length=1, max_length=1000)
    source: SourceQuote


class UnverifiableRule(_BaseRule):
    """Marks an ambiguous, subjective, or incomplete clause."""

    rule_type: Literal["unverifiable"] = "unverifiable"
    reason: str = Field(min_length=1, max_length=500)
    clause_excerpt: str | None = Field(default=None, max_length=1000)


Rule = Annotated[
    Union[
        FieldEqualsConstantRule,
        ComparisonRule,
        SumEqualsRule,
        LineItemTaxableRule,
        TaxAmountRule,
        GstRateScheduleRule,
        TaxSplitExclusivityRule,
        DirectLookupRule,
        UnverifiableRule,
    ],
    Field(discriminator="rule_type"),
]


class RuleBundle(StrictSchema):
    """Container of Pydantic-validated rules produced for a single document."""

    document_id: str = Field(min_length=1, max_length=128)
    document_type: DocumentType = DocumentType.GST_INVOICE
    currency: Literal["INR"] = "INR"
    rounding_policy: RoundingPolicy = RoundingPolicy.ROUND_HALF_UP
    rules: list[Rule] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _unique_rule_ids(self) -> "RuleBundle":
        seen: set[str] = set()
        dupes: list[str] = []
        for rule in self.rules:
            if rule.rule_id in seen:
                dupes.append(rule.rule_id)
            seen.add(rule.rule_id)
        if dupes:
            raise ValueError(f"duplicate rule_id values: {', '.join(dupes)}")
        return self


# ---------------------------------------------------------------------------
# Verification request / response contracts
# ---------------------------------------------------------------------------


class VerificationRequest(StrictSchema):
    """Input to the deterministic compiler after the Promise Check gate."""

    bundle: RuleBundle
    approved_facts: list[ApprovedFact] = Field(default_factory=list)
    source_text: str | None = None
    enforce_source_grounding: StrictBool = False
    approved_by_user: StrictBool = False

    @model_validator(mode="after")
    def _unique_fact_names(self) -> "VerificationRequest":
        seen: set[str] = set()
        dupes: list[str] = []
        for fact in self.approved_facts:
            if fact.name in seen:
                dupes.append(fact.name)
            seen.add(fact.name)
        if dupes:
            raise ValueError(f"duplicate approved fact names: {', '.join(dupes)}")
        return self


class MismatchDetail(StrictSchema):
    rule_id: str
    field: str | None = None
    expected: StrictInt | None = None
    actual: StrictInt | None = None
    diff: StrictInt | None = None
    message: str


class UnsatCoreDetail(StrictSchema):
    rule_id: str
    constraint_label: str
    description: str


class LookupEntry(StrictSchema):
    rule_id: str
    question: str
    answer: str
    source: SourceQuote


class RuleCheckResult(StrictSchema):
    rule_id: str
    rule_type: str
    verdict: Verdict
    message: str
    mismatches: list[MismatchDetail] = Field(default_factory=list)


class RetryDecision(StrictSchema):
    """Controls bounded retries for structural/grounding errors only."""

    should_retry: StrictBool
    reason: RetryReason = RetryReason.NONE
    attempt: StrictInt = Field(default=0, ge=0)
    max_retries: StrictInt = Field(default=3, ge=0, le=5)
    error_message: str | None = None


class VerificationResult(StrictSchema):
    document_id: str
    verdict: Verdict
    summary: str
    consistency_ok: StrictBool
    retry_eligible: StrictBool = False
    retry_reason: RetryReason = RetryReason.NONE
    rule_results: list[RuleCheckResult] = Field(default_factory=list)
    mismatches: list[MismatchDetail] = Field(default_factory=list)
    unsat_core: list[UnsatCoreDetail] = Field(default_factory=list)
    lookups: list[LookupEntry] = Field(default_factory=list)
    unverifiable_reasons: list[str] = Field(default_factory=list)
    ungrounded_facts: list[str] = Field(default_factory=list)
    applied_gst_rates: dict[str, int] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Strict JSON entry point for LLM output
# ---------------------------------------------------------------------------


def parse_rule_bundle_json(
    raw_json: str,
    *,
    attempt: int = 1,
    max_retries: int = 3,
) -> tuple[RuleBundle | None, RetryDecision | None]:
    """Parse and strictly validate LLM-emitted JSON into a RuleBundle.

    Returns (bundle, None) on success, or (None, RetryDecision) on JSON/schema
    failure so callers can apply the bounded structural retry rule.
    """
    try:
        payload = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError) as exc:
        return None, RetryDecision(
            should_retry=attempt < max_retries,
            reason=RetryReason.SCHEMA_ERROR,
            attempt=attempt,
            max_retries=max_retries,
            error_message=f"Malformed JSON: {exc}",
        )

    try:
        bundle = RuleBundle.model_validate(payload)
    except ValidationError as exc:
        return None, RetryDecision(
            should_retry=attempt < max_retries,
            reason=RetryReason.SCHEMA_ERROR,
            attempt=attempt,
            max_retries=max_retries,
            error_message=str(exc),
        )

    return bundle, None
