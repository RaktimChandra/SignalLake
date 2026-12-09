"""Canonical forms for the fields identity is decided on.

Every downstream stage — blocking, scoring, clustering — compares *normalised*
values. If normalisation is wrong, nothing after it can be right: a blocking
key that disagrees with itself across two spellings of the same company
silently loses the match, and no amount of clever scoring recovers a pair that
was never generated as a candidate.

Two rules hold throughout:

**Normalisation never destroys the original.** Every function returns a
canonical form; the caller keeps the raw value alongside it. A golden record
shows the business what it gave us, not what we turned it into.

**Normalisation is not validation.** `normalise_email` canonicalises whatever
it is handed. Deciding that something is not a usable email is a contract
question, answered in `contracts.py`, and keeping the two apart means a
malformed value is reported once rather than disappearing silently here.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import phonenumbers
import tldextract

# Use the bundled public-suffix snapshot rather than fetching the live list.
# A network call inside a normalisation function would make the hot path
# depend on an external service, and make tests non-deterministic.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=())

# ---------------------------------------------------------------------------
# Company names
# ---------------------------------------------------------------------------

# Legal forms carry no identifying information and differ between sources for
# the same company, so they come off before matching.
LEGAL_SUFFIXES = frozenset({
    "LTD", "LIMITED", "LTDA", "PVT", "PRIVATE", "LLP", "LLC", "LC", "PLC",
    "INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "COMPANIES",
    "GMBH", "MBH", "AG", "KG", "KGAA", "OHG", "UG",
    "BV", "NV", "CV", "VOF",
    "SA", "SAS", "SARL", "SASU", "SCA", "SNC", "EURL",
    "SPA", "SRL", "SAPA", "SS",
    "AB", "ASA", "AS", "OY", "OYJ", "APS", "KS",
    "PTE", "PTY", "BHD", "SDN",
    "AO", "OOO", "ZAO", "PAO",
    "DOO", "SRO", "ZOO", "SP", "SK",
    "KK", "YK",
    "GROUP", "HOLDING", "HOLDINGS", "INTERNATIONAL", "WORLDWIDE", "GLOBAL",
})

# Dots and apostrophes are removed by joining, not spacing: "B.V." has to
# become "BV" so the suffix list recognises it, and "Jerry's" has to become
# "JERRYS" rather than leaving a stray "S" token behind.
_JOINING_MARKS = re.compile(r"[.'‘’ʼ]+")
_PUNCTUATION = re.compile(r"[^A-Z0-9& ]+")
_WHITESPACE = re.compile(r"\s+")

# Words that carry no distinguishing information at the start of a name.
_LEADING_NOISE = frozenset({"THE"})


def strip_accents(text: str) -> str:
    """Fold accented characters to ASCII.

    Sources disagree about diacritics for the same company — one feed writes
    Nestlé, another Nestle — and a match key that preserves them splits the
    entity in two.
    """
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


@lru_cache(maxsize=100_000)
def normalise_company(raw: str | None) -> str:
    """Reduce a company name to its identifying core.

    ``Acme Corp.``, ``ACME CORPORATION LTD`` and ``The Acme Company`` all
    reduce to ``ACME``.
    """
    if not raw:
        return ""
    text = strip_accents(str(raw)).upper()
    text = _JOINING_MARKS.sub("", text)
    text = text.replace("&", " AND ")
    text = _PUNCTUATION.sub(" ", text)
    tokens = [t for t in _WHITESPACE.split(text) if t]

    while tokens and tokens[0] in _LEADING_NOISE:
        tokens.pop(0)

    # Suffixes are stripped from the end only. "Group Health" is a real
    # company whose first word happens to be a suffix word; removing it
    # wherever it appears would merge it with "Health".
    #
    # A connector is stripped alongside them, because "GmbH & Co KG" leaves
    # a dangling "AND" once the suffixes go, and a name of nothing but legal
    # forms has to reduce to empty rather than to its punctuation.
    while tokens and (tokens[-1] in LEGAL_SUFFIXES or tokens[-1] == "AND"):
        tokens.pop()
    while tokens and tokens[-1] == "AND":
        tokens.pop()

    # A name made of nothing but legal forms (" Ltd. ") normalises to empty,
    # which callers must treat as "no usable name" rather than as a match.
    return " ".join(tokens)


def company_tokens(raw: str | None) -> frozenset[str]:
    """The distinct tokens of a normalised company name.

    Order-independent, so ``Smith & Jones`` matches ``Jones and Smith``.
    """
    normalised = normalise_company(raw)
    return frozenset(normalised.split()) if normalised else frozenset()


# ---------------------------------------------------------------------------
# Person names
# ---------------------------------------------------------------------------

# Nickname -> formal name. Deliberately one-directional and small: a wrong
# entry here causes false merges, which cost far more than a missed one.
DIMINUTIVES: dict[str, str] = {
    "AL": "ALBERT", "ALEX": "ALEXANDER", "ANDY": "ANDREW", "ANNIE": "ANN",
    "BECKY": "REBECCA", "BEN": "BENJAMIN", "BETH": "ELIZABETH", "BILL": "WILLIAM",
    "BILLY": "WILLIAM", "BOB": "ROBERT", "BOBBY": "ROBERT", "CATHY": "CATHERINE",
    "CHARLIE": "CHARLES", "CHRIS": "CHRISTOPHER", "CHUCK": "CHARLES",
    "DAN": "DANIEL", "DANNY": "DANIEL", "DAVE": "DAVID", "DEB": "DEBORAH",
    "DICK": "RICHARD", "DON": "DONALD", "ED": "EDWARD", "EDDIE": "EDWARD",
    "FRANK": "FRANCIS", "FRED": "FREDERICK", "GREG": "GREGORY",
    "JACK": "JOHN", "JAKE": "JACOB", "JEN": "JENNIFER", "JENNY": "JENNIFER",
    "JERRY": "GERALD", "JIM": "JAMES", "JIMMY": "JAMES", "JOE": "JOSEPH",
    "JOEY": "JOSEPH", "JON": "JONATHAN", "KATE": "KATHERINE", "KATHY": "KATHERINE",
    "KEN": "KENNETH", "LARRY": "LAWRENCE", "LIZ": "ELIZABETH", "LIZZY": "ELIZABETH",
    "MATT": "MATTHEW", "MIKE": "MICHAEL", "NAT": "NATHANIEL", "NICK": "NICHOLAS",
    "PAT": "PATRICK", "PETE": "PETER", "PHIL": "PHILIP", "RAY": "RAYMOND",
    "RICH": "RICHARD", "RICK": "RICHARD", "RICKY": "RICHARD", "ROB": "ROBERT",
    "RON": "RONALD", "SAL": "SALVATORE", "SAM": "SAMUEL", "STEVE": "STEPHEN",
    "SUE": "SUSAN", "TED": "THEODORE", "TERRY": "TERENCE", "TIM": "TIMOTHY",
    "TOM": "THOMAS", "TOMMY": "THOMAS", "TONY": "ANTHONY", "VICKY": "VICTORIA",
    "WALT": "WALTER", "WILL": "WILLIAM",
}

# Honorifics and post-nominals carry no identity and vary by source.
_TITLES = frozenset({
    "MR", "MRS", "MS", "MISS", "DR", "PROF", "PROFESSOR", "SIR", "DAME",
    "REV", "HON", "CAPT", "MAJ", "COL", "LT", "SGT", "ENG", "ER",
})
# Credentials. These genuinely carry no identity: whether a source writes
# "PhD" says nothing about which person it is.
_POST_NOMINALS = frozenset({
    "PHD", "MD", "MBA", "CPA", "ESQ", "CFA", "PE", "RN", "DDS", "JD",
    "MSC", "BSC", "MS", "BA", "MA",
})

# Generational suffixes are NOT credentials, and treating them as such was a
# real bug: "Eli Okonkwo Sr." and "Eli Okonkwo Jr." normalised to the same
# name, so a father and son at one firm agreed on every field and merged.
# A differing generational suffix is close to conclusive evidence of two
# different people — it is the one case where two people genuinely do share
# a full name, an employer and an address.
GENERATIONAL_SUFFIXES = frozenset({
    "JR", "SR", "JNR", "SNR", "I", "II", "III", "IV", "V", "VI",
})

# Name particles belong with the family name and are written inconsistently:
# "van der Berg", "Van Der Berg", "vanderBerg".
_PARTICLES = frozenset({
    "VAN", "VON", "DER", "DEN", "DE", "DA", "DI", "DU", "DEL", "DELLA",
    "LA", "LE", "LOS", "LAS", "BIN", "IBN", "AL", "ABU", "MAC", "MC", "ST",
})


@dataclass(frozen=True)
class PersonName:
    """A parsed person name, in canonical form.

    `given` and `family` are the identity-bearing parts. `particles` is kept
    separate so that ``van der Berg`` and ``Vanderberg`` compare equal on the
    family name while the display form stays faithful to the source.
    """

    given: str = ""
    middle: tuple[str, ...] = ()
    family: str = ""
    particles: tuple[str, ...] = ()
    suffix: str = ""
    """A generational suffix — JR, SR, III. Kept because it is identity, not
       decoration: it is the one marker that separates two people who share
       a full name, an employer and a postal address."""

    @property
    def family_key(self) -> str:
        """Family name with particles folded in, for comparison."""
        return "".join(self.particles) + self.family

    @property
    def given_formal(self) -> str:
        """Given name with a known diminutive expanded."""
        return DIMINUTIVES.get(self.given, self.given)

    @property
    def given_initial(self) -> str:
        return self.given[:1]

    @property
    def is_usable(self) -> bool:
        """A name with no family part cannot carry identity on its own."""
        return bool(self.family)

    def __str__(self) -> str:
        parts = [self.given, *self.middle, *self.particles, self.family]
        return " ".join(p for p in parts if p)


def _clean_name_tokens(raw: str) -> list[str]:
    text = strip_accents(str(raw)).upper()
    text = _JOINING_MARKS.sub("", text)
    text = re.sub(r"[^A-Z ]+", " ", text)
    tokens = [t for t in _WHITESPACE.split(text) if t]
    return [t for t in tokens if t not in _TITLES and t not in _POST_NOMINALS]


def _split_suffix(
    tokens: list[str], *, keep_at_least: int = 2
) -> tuple[list[str], str]:
    """Pull a trailing generational suffix off the name tokens.

    Taken off *before* the given/family split, not after. Splitting first
    makes the suffix the last token and therefore the family name — "Eli
    Okonkwo Jr." parsed as family "JR", which is worse than dropping it.

    `keep_at_least` is how many tokens must survive, so a lone "Jr" or a
    one-token name is left intact rather than reduced to nothing. It is 2 for
    a whole name, which still needs a given and a family part, and 1 for the
    given side of a "Family, Given Jr." form, which does not.
    """
    if len(tokens) > keep_at_least and tokens[-1] in GENERATIONAL_SUFFIXES:
        return tokens[:-1], tokens[-1]
    return tokens, ""


def normalise_person(raw: str | None) -> PersonName:
    """Parse a free-text person name into canonical parts.

    Handles both orders a source may use: ``Priya Raman`` and ``Raman, Priya``.
    The comma form is unambiguous and is checked first; without it the last
    token is taken as the family name, which is right for the Western-ordered
    sources this ingests and wrong for some others — a limitation stated here
    rather than hidden, because silently mis-parsing a name is worse than
    knowing the parser's reach.
    """
    if not raw:
        return PersonName()

    text = str(raw)
    family_tokens: list[str] = []
    given_tokens: list[str] = []

    # A comma usually means "Family, Given" — but it also precedes a
    # post-nominal, as in "Robert Smith Jr., PhD". Both sides are cleaned
    # first, and the comma form is only believed when something survives on
    # the right of it. Otherwise the comma was punctuation, not word order.
    if "," in text:
        left, _, right = text.partition(",")
        left_tokens, right_tokens = _clean_name_tokens(left), _clean_name_tokens(right)
        if right_tokens:
            family_tokens, given_tokens = left_tokens, right_tokens
        else:
            text = left

    suffix = ""
    if family_tokens or given_tokens:
        given_tokens, suffix = _split_suffix(given_tokens, keep_at_least=1)
    else:
        tokens = _clean_name_tokens(text)
        tokens, suffix = _split_suffix(tokens)
        if not tokens:
            return PersonName(suffix=suffix)
        if len(tokens) == 1:
            # One token alone is a family name, not a given name: it is what
            # a source means by "Raman" with no first name on file.
            return PersonName(family=tokens[0], suffix=suffix)
        family_tokens, given_tokens = [tokens[-1]], tokens[:-1]
        # Pull trailing particles out of the given side onto the family side.
        while given_tokens and given_tokens[-1] in _PARTICLES:
            family_tokens.insert(0, given_tokens.pop())


    if not family_tokens:
        return PersonName(
            given=given_tokens[0] if given_tokens else "", suffix=suffix
        )

    particles = tuple(t for t in family_tokens[:-1] if t in _PARTICLES)
    family = family_tokens[-1]
    given = given_tokens[0] if given_tokens else ""
    middle = tuple(given_tokens[1:])

    return PersonName(given=given, middle=middle, family=family,
                      particles=particles, suffix=suffix)


# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------

# Mailboxes that belong to a function rather than a person. These must never
# be used as an identity signal: treating info@acme.com as a person is how one
# cluster ends up containing every contact at a company.
ROLE_LOCAL_PARTS = frozenset({
    "INFO", "SALES", "SUPPORT", "CONTACT", "ADMIN", "HELP", "HELLO", "ENQUIRIES",
    "INQUIRIES", "OFFICE", "MAIL", "EMAIL", "TEAM", "HR", "JOBS", "CAREERS",
    "RECRUITMENT", "MARKETING", "PRESS", "MEDIA", "LEGAL", "PRIVACY", "ABUSE",
    "POSTMASTER", "WEBMASTER", "NOREPLY", "NO-REPLY", "DONOTREPLY", "BILLING",
    "ACCOUNTS", "INVOICES", "AP", "AR", "FINANCE", "ORDERS", "SERVICE",
    "CUSTOMERSERVICE", "GENERAL", "ENQUIRY", "NEWSLETTER", "SUBSCRIBE",
})

FREE_EMAIL_DOMAINS = frozenset({
    "GMAIL.COM", "GOOGLEMAIL.COM", "YAHOO.COM", "YAHOO.CO.UK", "YAHOO.CO.IN",
    "HOTMAIL.COM", "HOTMAIL.CO.UK", "OUTLOOK.COM", "LIVE.COM", "MSN.COM",
    "AOL.COM", "ICLOUD.COM", "ME.COM", "MAC.COM", "PROTONMAIL.COM", "PROTON.ME",
    "GMX.COM", "GMX.DE", "MAIL.COM", "ZOHO.COM", "YANDEX.COM", "YANDEX.RU",
    "REDIFFMAIL.COM", "QQ.COM", "163.COM", "126.COM", "NAVER.COM", "TUTANOTA.COM",
    "FASTMAIL.COM", "HUSHMAIL.COM", "INBOX.COM", "MAILINATOR.COM",
})

# Providers that ignore dots in the local part and treat +tag as the same
# mailbox. Applying this to a provider that does NOT do it would merge two
# genuinely different people.
_DOT_INSENSITIVE = frozenset({"GMAIL.COM", "GOOGLEMAIL.COM"})
_PLUS_TAG_PROVIDERS = frozenset({
    "GMAIL.COM", "GOOGLEMAIL.COM", "OUTLOOK.COM", "HOTMAIL.COM", "LIVE.COM",
    "ICLOUD.COM", "ME.COM", "PROTONMAIL.COM", "PROTON.ME", "FASTMAIL.COM",
})


@dataclass(frozen=True)
class Email:
    """A canonicalised email address."""

    local: str = ""
    domain: str = ""

    @property
    def address(self) -> str:
        return f"{self.local}@{self.domain}" if self.local and self.domain else ""

    @property
    def is_role_account(self) -> bool:
        """True when the mailbox belongs to a function, not a person."""
        return self.local.upper() in ROLE_LOCAL_PARTS

    @property
    def is_free_provider(self) -> bool:
        """True when the domain says nothing about where the person works."""
        return self.domain.upper() in FREE_EMAIL_DOMAINS

    @property
    def carries_employer(self) -> bool:
        """True when the domain is evidence of the person's employer.

        A corporate address is one of the strongest employment signals
        available. A free-provider address is none at all, and scoring it as
        though it were is a common and expensive mistake.
        """
        return bool(self.domain) and not self.is_free_provider

    @property
    def is_personal_identity(self) -> bool:
        """True when this address can stand for one individual."""
        return bool(self.local) and bool(self.domain) and not self.is_role_account


def normalise_email(raw: str | None) -> Email:
    """Canonicalise an email address.

    Provider-specific rules are applied only to providers known to use them:
    Gmail ignores dots, most corporate mail servers do not, and folding dots
    universally would merge ``j.smith@`` and ``js.mith@`` at a company where
    those are two people.
    """
    if not raw:
        return Email()
    text = strip_accents(str(raw)).strip().strip("<>").lower()
    if text.count("@") != 1:
        return Email()

    local, _, domain = text.partition("@")
    local = local.strip()
    domain = normalise_domain(domain)
    if not local or not domain:
        return Email()

    upper_domain = domain.upper()
    if upper_domain in _PLUS_TAG_PROVIDERS:
        local = local.split("+", 1)[0]
    if upper_domain in _DOT_INSENSITIVE:
        local = local.replace(".", "")

    return Email(local=local, domain=domain) if local else Email()


# ---------------------------------------------------------------------------
# Domains and websites
# ---------------------------------------------------------------------------

def normalise_domain(raw: str | None) -> str:
    """Reduce a URL or host to its registrable domain, lowercase.

    ``https://www.mail.acme.co.uk/careers`` becomes ``acme.co.uk``. The public
    suffix list is what makes ``.co.uk`` work — naive last-two-labels logic
    turns it into ``co.uk``, which collapses every British company into one.
    """
    if not raw:
        return ""
    text = str(raw).strip().lower()
    if not text:
        return ""
    text = re.sub(r"^[a-z][a-z0-9+.-]*:", "", text)
    text = text.lstrip("/")
    text = text.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    text = text.split("@")[-1]          # tolerate a full address
    text = text.split(":", 1)[0]        # drop a port
    text = text.strip(". ")
    if not text:
        return ""

    extracted = _EXTRACT(text)
    registered = extracted.top_domain_under_public_suffix
    if registered:
        return registered.lower()
    # A host with no recognised public suffix — an intranet name, or a typo.
    # Returned as-is rather than discarded, so the contract layer can report it.
    return text if "." in text else ""


def is_free_email_domain(domain: str | None) -> bool:
    return bool(domain) and normalise_domain(domain).upper() in FREE_EMAIL_DOMAINS


# ---------------------------------------------------------------------------
# Phone
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Phone:
    """A canonicalised phone number."""

    e164: str = ""
    extension: str = ""
    country: str = ""

    @property
    def is_usable(self) -> bool:
        return bool(self.e164)

    @property
    def full(self) -> str:
        return f"{self.e164}x{self.extension}" if self.extension else self.e164


_EXTENSION = re.compile(
    r"(?:\s|^)(?:ext|extn|extension|x|#)\.?\s*(\d{1,6})\s*$", re.IGNORECASE
)


def normalise_phone(raw: str | None, default_region: str = "US") -> Phone:
    """Parse a phone number to E.164, keeping any extension separately.

    The extension is split off before parsing because ``phonenumbers`` treats
    trailing digits as part of the subscriber number, which silently produces
    a different — and invalid — E.164 for the same desk.

    `default_region` matters: ``415 555 0142`` is only a US number if you
    assume it is. The assumption is a parameter so a per-source default can be
    configured rather than guessed globally.
    """
    if not raw:
        return Phone()
    text = str(raw).strip()
    if not text:
        return Phone()

    extension = ""
    match = _EXTENSION.search(text)
    if match:
        extension = match.group(1)
        text = text[: match.start()].strip()

    try:
        parsed = phonenumbers.parse(text, default_region)
    except phonenumbers.NumberParseException:
        return Phone(extension=extension)

    if not phonenumbers.is_valid_number(parsed):
        return Phone(extension=extension)

    return Phone(
        e164=phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164),
        extension=extension,
        country=phonenumbers.region_code_for_number(parsed) or "",
    )


# ---------------------------------------------------------------------------
# Job titles
# ---------------------------------------------------------------------------

# Seniority is the part of a title that matters for matching and for
# segmentation; the rest is wording that varies freely between sources.
SENIORITY_RANKS: dict[str, int] = {
    "CHIEF": 100, "CXO": 100, "CEO": 100, "CFO": 100, "CTO": 100, "COO": 100,
    "CMO": 100, "CIO": 100, "CHRO": 100, "CRO": 100, "CSO": 100, "FOUNDER": 100,
    "PRESIDENT": 95, "PARTNER": 90, "OWNER": 90,
    "EVP": 85, "SVP": 82, "VP": 80, "VICE": 80,
    "DIRECTOR": 70, "HEAD": 68,
    "PRINCIPAL": 60, "SENIOR": 50, "SR": 50, "LEAD": 50, "STAFF": 55,
    "MANAGER": 45, "SUPERVISOR": 40,
    "ASSOCIATE": 25, "ANALYST": 25, "SPECIALIST": 25, "ENGINEER": 30,
    "JUNIOR": 15, "JR": 15, "ASSISTANT": 15, "INTERN": 5, "TRAINEE": 5,
}

_TITLE_NOISE = re.compile(r"[^A-Z0-9 ]+")


def normalise_title(raw: str | None) -> str:
    """Canonical form of a job title: upper case, punctuation flattened."""
    if not raw:
        return ""
    text = strip_accents(str(raw)).upper()
    text = text.replace("&", " AND ")
    text = _TITLE_NOISE.sub(" ", text)
    return " ".join(t for t in _WHITESPACE.split(text) if t)


# Multi-word titles whose rank is NOT the maximum of their parts. A Vice
# President is not a President; an Assistant Manager is not a Manager. These
# are matched before single tokens and consume the words they cover, so the
# component words cannot be scored again on their own.
SENIORITY_PHRASES: dict[tuple[str, ...], int] = {
    ("CHIEF", "EXECUTIVE", "OFFICER"): 100,
    ("CHIEF", "OF", "STAFF"): 70,
    ("EXECUTIVE", "VICE", "PRESIDENT"): 85,
    ("SENIOR", "VICE", "PRESIDENT"): 82,
    ("ASSISTANT", "VICE", "PRESIDENT"): 60,
    ("VICE", "PRESIDENT"): 80,
    ("MANAGING", "DIRECTOR"): 85,
    ("EXECUTIVE", "DIRECTOR"): 78,
    ("SENIOR", "DIRECTOR"): 74,
    ("ASSOCIATE", "DIRECTOR"): 60,
    ("ASSISTANT", "DIRECTOR"): 60,
    ("DEPUTY", "DIRECTOR"): 65,
    ("GENERAL", "MANAGER"): 60,
    ("SENIOR", "MANAGER"): 52,
    ("ASSISTANT", "MANAGER"): 35,
    ("DEPUTY", "MANAGER"): 38,
    ("SENIOR", "PARTNER"): 95,
    ("MANAGING", "PARTNER"): 95,
    ("CO", "FOUNDER"): 100,
}

_LONGEST_PHRASE = max(len(p) for p in SENIORITY_PHRASES)


def seniority(raw: str | None) -> int:
    """Rank a title 0-100 by its most senior recognised token or phrase.

    Phrases are matched first, longest first, and consume their words. That is
    what stops ``Vice President`` being scored as ``President``: taking a
    plain maximum over tokens promotes every VP to the C-suite, and then
    scoring says a VP and a President hold the same job.

    Among what is left, the maximum is taken rather than the first match, so
    ``Senior Director`` outranks ``Senior Engineer`` — both open with the same
    word and the signal is in the later token.
    """
    tokens = normalise_title(raw).split()
    if not tokens:
        return 0

    ranks: list[int] = []
    index = 0
    while index < len(tokens):
        matched = False
        for length in range(min(_LONGEST_PHRASE, len(tokens) - index), 1, -1):
            phrase = tuple(tokens[index: index + length])
            if phrase in SENIORITY_PHRASES:
                ranks.append(SENIORITY_PHRASES[phrase])
                index += length
                matched = True
                break
        if matched:
            continue
        token = tokens[index]
        if token in SENIORITY_RANKS:
            ranks.append(SENIORITY_RANKS[token])
        index += 1

    return max(ranks) if ranks else 0
