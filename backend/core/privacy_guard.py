"""Privacy Guard: Regex + Contextual NER PII masking, risk scoring, routing, and restoration."""

import re
from typing import Dict, List, Tuple

from config import settings
from schemas import PIIEntity, PrivacyCheckResponse

# Optional spaCy/Presidio integration when available in the host environment
try:
    import spacy  # type: ignore

    _SPACY_NLP = spacy.load("en_core_web_sm")
except Exception:
    _SPACY_NLP = None


SENSITIVE_DOMAIN_KEYWORDS = {
    "medical": ["patient", "diagnosis", "clinical", "cardiac", "prescription", "ehr", "hipaa", "symptom", "hospital", "biopsy", "medical"],
    "financial": ["salary", "payroll", "invoice", "bank", "account", "tax", "unreleased", "revenue", "merger", "claim", "mortgage", "credit"],
    "corporate_secret": ["proprietary", "confidential", "nda", "trade secret", "internal only", "strategy", "acquisition", "credential", "password"],
}

ENTITY_SEVERITY = {
    "API_KEY": 0.55,
    "SSN": 0.55,
    "CREDIT_CARD": 0.50,
    "EMAIL": 0.25,
    "PHONE": 0.22,
    "IP_ADDRESS": 0.18,
    "FINANCIAL_AMOUNT": 0.15,
    "PERSON": 0.20,
    "ORG": 0.12,
}

REGEX_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("API_KEY", re.compile(r"\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d{4}[- ]?){3}\d{4}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")),
    ("IP_ADDRESS", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("FINANCIAL_AMOUNT", re.compile(r"\$\s?\d{1,3}(?:,\d{3})*(?:\.\d{2})?(?:\s?(?:million|billion|M|B|k))?\b")),
]

# Contextual NER rules for PERSON and ORG when spaCy is unavailable
PERSON_CONTEXT_RE = re.compile(
    r"\b(?:patient|client|customer|user|doctor|dr\.?|mr\.?|ms\.?|mrs\.?|prof\.?|employee)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b"
)
ORG_SUFFIX_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9&.\-]+(?:\s+[A-Z][A-Za-z0-9&.\-]+){0,3}\s+(?:Corp|Inc|LLC|Ltd|Hospital|Clinic|Bank|Medical Center|Health|Technologies))\b"
)


def _preview_redact(value: str) -> str:
    if len(value) <= 4:
        return "***"
    return f"{value[:2]}***{value[-2:]}"


def inspect_and_mask(text: str, strict_mode: bool = False) -> Tuple[PrivacyCheckResponse, Dict[str, str]]:
    """Detect PII via regex + NER, mask spans with reversible placeholders, and compute routing."""
    raw_spans: List[Tuple[int, int, str, str, str]] = []  # start, end, type, value, detector

    for ent_type, pattern in REGEX_PATTERNS:
        for m in pattern.finditer(text):
            raw_spans.append((m.start(), m.end(), ent_type, m.group(0), "regex"))

    # Contextual / spaCy NER
    if _SPACY_NLP is not None:
        doc = _SPACY_NLP(text)
        for ent in doc.ents:
            if ent.label_ in {"PERSON", "ORG"}:
                raw_spans.append((ent.start_char, ent.end_char, ent.label_, ent.text, "ner_spacy"))
    else:
        for m in PERSON_CONTEXT_RE.finditer(text):
            raw_spans.append((m.start(1), m.end(1), "PERSON", m.group(1), "ner_contextual"))
        for m in ORG_SUFFIX_RE.finditer(text):
            raw_spans.append((m.start(1), m.end(1), "ORG", m.group(1), "ner_contextual"))

    # Deduplicate overlapping spans (prefer earlier start, then longer span)
    raw_spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    accepted_spans: List[Tuple[int, int, str, str, str]] = []
    last_end = -1
    for start, end, ent_type, val, detector in raw_spans:
        if start >= last_end:
            accepted_spans.append((start, end, ent_type, val, detector))
            last_end = end

    # Assign placeholders & build masked text
    type_counters: Dict[str, int] = {}
    placeholder_map: Dict[str, str] = {}
    entities: List[PIIEntity] = []

    masked_parts: List[str] = []
    cursor = 0
    for start, end, ent_type, val, detector in accepted_spans:
        type_counters[ent_type] = type_counters.get(ent_type, 0) + 1
        placeholder = f"<{ent_type}_{type_counters[ent_type]}>"
        placeholder_map[placeholder] = val

        masked_parts.append(text[cursor:start])
        masked_parts.append(placeholder)
        cursor = end

        entities.append(
            PIIEntity(
                entity_type=ent_type,
                original_masked_preview=_preview_redact(val),
                placeholder=placeholder,
                start=start,
                end=end,
                detector=detector,
            )
        )
    masked_parts.append(text[cursor:])
    masked_text = "".join(masked_parts)

    # Sensitive domain detection
    lower = text.lower()
    sensitive_domains: List[str] = []
    for domain, keywords in SENSITIVE_DOMAIN_KEYWORDS.items():
        if any(kw in lower for kw in keywords):
            sensitive_domains.append(domain)

    # Compute privacy risk score [0, 1]
    risk = 0.0
    for ent in entities:
        risk += ENTITY_SEVERITY.get(ent.entity_type, 0.15)
    risk += 0.22 * len(sensitive_domains)
    if strict_mode and (entities or sensitive_domains):
        risk = max(risk, 0.65)
    risk_level = round(min(1.0, risk), 3)

    if risk_level >= 0.75:
        risk_label = "critical"
    elif risk_level >= 0.45:
        risk_label = "high"
    elif risk_level >= 0.18:
        risk_label = "medium"
    else:
        risk_label = "low"

    threshold = 0.20 if strict_mode else settings.privacy_local_route_threshold
    if risk_level >= threshold:
        route_target = "local"
        routing_reason = (
            f"Privacy risk {risk_level:.2f} ({risk_label}) >= threshold {threshold:.2f}; "
            f"detected {len(entities)} PII entities and domains {sensitive_domains or ['none']}. "
            "Routed strictly to local model to prevent cloud data leakage."
        )
    else:
        route_target = "cloud"
        routing_reason = (
            f"Privacy risk {risk_level:.2f} ({risk_label}) < threshold {threshold:.2f}; "
            "safe for standard cloud or local execution after lightweight sanitization."
        )

    response = PrivacyCheckResponse(
        masked_text=masked_text,
        entities=entities,
        pii_count=len(entities),
        risk_level=risk_level,
        risk_label=risk_label,
        route_target=route_target,
        routing_reason=routing_reason,
        sensitive_domains=sensitive_domains,
    )
    return response, placeholder_map


def restore_pii(text: str, placeholder_map: Dict[str, str]) -> str:
    """Restore masked PII placeholders back into the final LLM output."""
    restored = text
    for placeholder, original in placeholder_map.items():
        restored = restored.replace(placeholder, original)
    return restored
