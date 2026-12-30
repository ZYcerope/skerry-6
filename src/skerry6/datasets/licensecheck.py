from __future__ import annotations

import re
from typing import Any

ALLOWLIST_VERSION = "1.0.0"
ALLOWED_CC_VERSIONS = ("2.0", "2.5", "3.0", "4.0")
CC_BY_PATTERN = re.compile(r"^cc[ -]?by(?:[ -]sa)? ([0-9]+\.[0-9]+)(?: [a-z]{2})?$")
PUBLIC_DOMAIN_PATTERN = re.compile(r"^(pd(?:[- ]?[a-z0-9]+)?|public domain(?: mark(?: 1\.0)?)?)$")
CC0_PATTERN = re.compile(r"^(cc0(?: 1\.0)?|cc zero|creative commons zero)$")
FORBIDDEN_NAME_PATTERN = re.compile(r"\b(by[- ]?nc|nc|by[- ]?nd|nd|noncommercial|non[- ]commercial|noderivatives?|no[- ]?derivatives?)\b")
FORBIDDEN_URL_PATTERN = re.compile(r"(by[- ]?nc|by[- ]?nd|/nc(?:/|$)|/nd(?:/|$)|noncommercial|noderiv)")


def _normalize(name: str) -> str:
    lowered = name.strip().lower().replace("_", " ")
    lowered = re.sub(r"\s+", " ", lowered)
    return lowered


def classify_license(license_short_name: str) -> tuple[str, str]:
    normalized = _normalize(license_short_name)
    if not normalized:
        return "none", "empty_license_name"
    if FORBIDDEN_NAME_PATTERN.search(normalized):
        return "forbidden", "noncommercial_or_noderivatives_license"
    if CC0_PATTERN.match(normalized):
        return "cc0", "cc0_allowlisted"
    if PUBLIC_DOMAIN_PATTERN.match(normalized) or "public domain" in normalized:
        return "public_domain", "public_domain_allowlisted"
    match = CC_BY_PATTERN.match(normalized)
    if match is not None:
        version = match.group(1)
        if version in ALLOWED_CC_VERSIONS:
            return "cc_by", f"cc_by_family_version_{version}_allowlisted"
        return "unknown", f"cc_by_version_{version}_not_allowlisted"
    return "unknown", "license_not_on_allowlist"


def license_url_compatible(license_class: str, license_url: str) -> tuple[bool, str]:
    if not license_url:
        return True, "license_url_absent"
    lowered = license_url.strip().lower()
    if FORBIDDEN_URL_PATTERN.search(lowered):
        return False, "license_url_forbidden"
    if license_class == "cc0":
        return ("creativecommons.org/publicdomain/zero" in lowered or "creativecommons.org/publicdomain" in lowered), "license_url_cc0_check"
    if license_class == "public_domain":
        return ("creativecommons.org/publicdomain" in lowered or "publicdomain" in lowered or "creativecommons.org" in lowered), "license_url_public_domain_check"
    if license_class == "cc_by":
        return ("creativecommons.org/licenses/by" in lowered), "license_url_cc_by_check"
    return False, "license_url_unknown_class"


def qualify_image_license(record: dict[str, Any], *, source: str = "wikimedia") -> dict[str, Any]:
    license_short_name = str(record.get("license_short_name") or "")
    license_url = str(record.get("license_url") or "")
    normalized = _normalize(license_short_name)
    if source == "picsum":
        qualified = "unsplash" in normalized
        return {
            "qualified": qualified,
            "reason": "picsum_unsplash_license_declared" if qualified else "picsum_license_missing",
            "normalized_license": normalized,
            "license_class": "unsplash_lorem_picsum" if qualified else "unknown",
            "allowlist_version": ALLOWLIST_VERSION,
            "source": source,
        }
    license_class, reason = classify_license(license_short_name)
    if license_class in ("forbidden", "none", "unknown"):
        return {
            "qualified": False,
            "reason": reason,
            "normalized_license": normalized,
            "license_class": license_class,
            "allowlist_version": ALLOWLIST_VERSION,
            "source": source,
        }
    url_ok, url_reason = license_url_compatible(license_class, license_url)
    return {
        "qualified": bool(url_ok),
        "reason": reason if url_ok else url_reason,
        "normalized_license": normalized,
        "license_class": license_class,
        "allowlist_version": ALLOWLIST_VERSION,
        "source": source,
    }
