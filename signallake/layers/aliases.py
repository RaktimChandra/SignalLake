"""What a source calls a field, and what this pipeline calls it.

Shared by bronze and silver, and shared on purpose. The two layers need the
same mapping for different reasons — silver to conform, bronze to screen a
suppression list — and keeping a private copy in each is how one of them
quietly stops recognising a spelling.

That is not hypothetical: with the mapping in silver alone, bronze screened
on a literal `email` column, so a feed sending `work_email` was ingested
despite a tombstone. The erasure held only because the silver rebuild
screened again. One of two defences working is not the same as the first one
being correct.

A CRM export is not a schema negotiation, so each field lists several
spellings and the first non-blank one wins. Order matters: the more specific
name comes first, because a row carrying both `work_email` and a generic
`mail` almost certainly means the former.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

Row = Mapping[str, Any]

FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "full_name": ("full_name", "name", "contact_name", "person_name"),
    "email": ("email", "work_email", "email_address", "mail"),
    "phone": ("phone", "direct_dial", "phone_number", "telephone", "mobile"),
    "company_name": ("company_name", "company", "employer", "organisation",
                     "organization", "account_name"),
    "company_domain": ("company_domain", "domain", "website", "company_website"),
    "title": ("title", "job_title", "position", "role"),
}

IDENTIFYING_FIELDS: tuple[str, ...] = ("email", "phone")
"""The fields a suppression list is checked against.

Name is deliberately not among them. Suppressing by name would catch every
namesake of an erased subject, and silently withholding unrelated people is
a worse failure than needing a second identifier to honour a request.
"""


def first_present(row: Row, names: Sequence[str]) -> str:
    for name in names:
        value = row.get(name)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def harmonise(row: Row) -> dict[str, str]:
    """Pull a source row's fields onto the names this pipeline uses."""
    return {
        field_name: first_present(row, aliases)
        for field_name, aliases in FIELD_ALIASES.items()
    }


def identifiers(row: Row) -> list[str]:
    """The values a suppression check should test, harmonised."""
    harmonised = harmonise(row)
    return [
        harmonised[name] for name in IDENTIFYING_FIELDS
        if harmonised.get(name)
    ]
