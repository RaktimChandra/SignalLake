# SignalLake — architecture

## What problem this is actually solving

A B2B data platform ingests company and contact records from many sources that
disagree with each other, decay continuously, and are subject to a legal right
of erasure. Moving the bytes is the easy part. The four hard parts are:

1. **Identity.** Is `Acme Corp`, `ACME Corporation Ltd` and `acme.com` one
   company or three? Is this Priya Raman the same Priya Raman who now appears
   with a different employer? Getting this wrong in either direction is
   expensive: a false merge corrupts two customers' records at once, a missed
   merge sells the same company twice.
2. **Time.** A contact's title was accurate in March and is wrong in June.
   "Who was the CFO in March" and "who did we *think* was the CFO in March"
   are different questions, and a platform that cannot separate them cannot
   answer a customer dispute or an audit.
3. **Trust.** Every field decays at a different rate. A direct dial goes stale
   far faster than a company's registered domain. Treating all fields as
   equally fresh is why B2B data has a reputation for being wrong.
4. **Erasure.** A deletion request has to propagate through every layer and
   every derived aggregate, and you have to be able to *prove* it did.

Everything below exists to answer one of those four.

## Design position

> The hard part is not the engine. It is the resolution logic, the temporal
> model, and the trust model. So those are written as pure Python with no
> engine imports at all, and the engine sits at the edges.

Three consequences, all deliberate:

- **The domain core is engine-free.** `signallake/core/` imports no DuckDB, no
  Delta, no Polars. It takes plain dataclasses and returns plain dataclasses.
  That makes the interesting logic testable in milliseconds and portable to
  whatever engine the platform runs on in three years.
- **Storage is behind a port.** `signallake/io/` is the only place that knows
  the table format exists. Swapping Delta for Iceberg is one adapter.
- **SQL is the transformation language**, not a dataframe API, because SQL is
  what the next engineer and the next engine both already speak.

## Layers

Medallion, with each layer's job stated so there is no ambiguity about what
belongs where.

### Bronze — what arrived

Append-only and immutable. Nothing is ever corrected in bronze; a correction is
a new row. Every row carries:

| Column | Why |
|---|---|
| `_batch_id` | the unit of idempotency — re-running a batch is a no-op |
| `_source_system` | which feed it came from |
| `_ingested_at` | system time of arrival |
| `_payload_hash` | content hash, for exact-duplicate suppression |
| `_raw` | the original record, verbatim |

Bronze is immutable because it is the only place you can go when a downstream
rule turns out to be wrong. A pipeline that cleans in place destroys its own
ability to be re-derived.

### Silver — what it means

Typed, validated, standardised, still one row per source record. This is where
`+1 (415) 555-0142`, `415-555-0142` and `4155550142` become one canonical form,
and where `Acme Corp.`, `ACME CORPORATION` and `Acme Corporation Ltd` get a
normalised match key without losing the original.

Silver does **not** resolve identity. Keeping standardisation and resolution in
separate layers means a resolution bug can be fixed and replayed without
re-standardising, and vice versa.

### Gold — what we believe

Resolved entities: `company`, `contact`, and the `employment` edge between
them. Bitemporal, with field-level provenance and confidence. This is what the
API serves.

## Entity resolution

Three stages, deliberately separated because they fail differently.

### 1. Blocking — candidate generation

Comparing every record to every other is O(n²): at 10 million contacts that is
50 trillion comparisons. Blocking cuts it to a tractable set by only comparing
records that share a blocking key.

Several keys are used in parallel, because any single key has a recall hole:

| Key | Catches | Misses |
|---|---|---|
| normalised email domain + surname | most corporate contacts | personal email addresses |
| sorted name tokens + company domain | name spelling variants | people who changed employer |
| metaphone(surname) + first initial | transliteration variants | married-name changes |
| exact normalised phone | shared switchboards | mobile-only contacts |

Union of the candidate sets. Recall is a property of the *union*; no single key
has to be good.

### 2. Scoring — Fellegi–Sunter

Each candidate pair is scored by summing per-feature log-likelihood ratios:

```
score = Σ  log( P(agreement | match) / P(agreement | non-match) )
```

Two properties matter and are why this beats a black-box classifier here:

- **Every score decomposes.** A merge can be explained as "surname agreed
  (+3.1), company domain agreed (+4.4), first name differed but is a known
  diminutive (+0.9), title disagreed (−1.2)". That survives an audit; a
  similarity score of 0.87 does not.
- **The weights are parameters, not training artefacts.** They can be tuned by
  a data steward against a labelled sample, and the effect of a change is
  legible before it ships.

### 3. Clustering — with a transitivity guard

Pairs become entities via connected components, with one critical restraint.

Naive transitivity chains: if A~B and B~C are both above threshold, A and C
join the same entity even when A and C are clearly *not* the same. At scale
this produces catastrophic mega-clusters — one cluster containing thousands of
unrelated people, usually joined through a shared generic email like
`info@`.

So a candidate cluster is rejected and split when the **weakest internal pair**
falls below a cohesion floor. The expensive mistake in entity resolution is the
false merge, and the guard is deliberately biased toward splitting.

### Decision bands

| Band | Score | Action |
|---|---|---|
| Auto-merge | above upper threshold | merged without review |
| Review | between thresholds | queued for a human; **not** merged |
| Reject | below lower threshold | kept separate |

The review band is not a weakness, it is the product. A platform that
auto-merges everything is a platform that will eventually merge two customers'
CEOs.

## Bitemporal model

Gold rows carry four timestamps, two independent axes:

| Axis | Columns | Question it answers |
|---|---|---|
| Valid time | `valid_from`, `valid_to` | when was this true in the world |
| System time | `recorded_from`, `recorded_to` | when did we believe it |

This is what lets the platform answer:

- *Who was CFO in March?* — filter valid time.
- *Who did we tell customers was CFO in March?* — filter system time.
- *When did we learn we were wrong?* — the gap between the two.

A late-arriving correction ("she actually left in January") updates valid time
without rewriting history: the old row is closed in system time, not deleted.
Delta's time travel covers the system-time axis at table granularity; the
explicit columns carry it at row granularity, which is what a query needs.

## Confidence and decay

Each gold field carries a confidence in `[0, 1]`, computed from four inputs:

```
confidence = source_reliability
           × corroboration_boost(independent_sources)
           × decay(age, field_half_life)
           × verification_boost(last_verified_at)
```

Field half-lives are configuration, not code, because they are a business
judgement that changes:

| Field | Half-life | Why |
|---|---|---|
| direct dial | 9 months | people change desks and roles |
| job title | 12 months | promotions and reorganisations |
| work email | 18 months | survives role change, not employer change |
| company domain | 10 years | rarely changes, and loudly when it does |
| company legal name | 8 years | changes at acquisition |

The practical output is a **refresh queue**: given a budget of N verifications,
which fields are both most decayed and most used. That turns a data-quality
score into an operational decision, which is the only reason to compute one.

## Erasure

A deletion request under GDPR Article 17 or CCPA must reach every layer,
including the immutable one. Bronze immutability and erasure are in genuine
tension, and the resolution is explicit: **erasure is the one operation
permitted to rewrite bronze**, and it is recorded.

The pipeline emits an **erasure certificate**: subject, request time, every
table touched, rows affected per table, the Delta version before and after, and
a hash chain over the sequence so the certificate cannot be quietly edited
later. A test asserts that after an erasure, no layer and no derived aggregate
contains any trace of the subject.

## Data contracts

Every layer boundary has a declared contract — schema plus semantic
expectations (nullability, domain, cardinality, referential reach). A batch
that violates its contract is **quarantined**, not dropped and not passed on.

This is the difference between a pipeline you can trust and one you cannot. The
default behaviour of most pipelines on bad input — pass it through and let the
next layer cope — is how one malformed feed silently corrupts a gold table that
forty dashboards read.

## Orchestration

The pipeline is a DAG of tasks with declared dependencies. A small, correct
local runner executes it with topological ordering, retry and idempotency.

Airflow is deliberately *not* a dependency: for a system of this size it would
be ceremony, and tying the DAG to one scheduler is exactly the coupling that
makes platform migrations expensive. Instead the DAG is a data structure, and
an Airflow DAG file is **generated** from it — so the same definition drives
the local runner, CI, and a production scheduler.

## Stack, and why

| Choice | Reason | What was rejected, and why |
|---|---|---|
| **Delta Lake** (delta-rs) | ACID, time travel and `MERGE` are load-bearing for the temporal, idempotency and erasure features — not decoration | Plain Parquet: would mean hand-rolling a transaction log, badly |
| **DuckDB** | the transformation engine; excellent SQL, embedded, no cluster to stand up for a repo a reviewer clones | Spark locally: a JVM, a cluster config and 90 seconds of startup for a dataset that fits in RAM |
| **PySpark adapter** | the same SQL runs on Spark where the data is genuinely large; the port makes this a configuration change | Spark everywhere: slow tests teach a team not to run tests |
| **Polars** | columnar in-process work where SQL is awkward | pandas: slower, and its index semantics cause more bugs than they prevent |
| **Pydantic** | contracts that are enforced at runtime, not just documented | hand-written validators: more code, less precise errors |
| **FastAPI** | the serving layer; the OpenAPI schema is generated from the same models | Flask: would need the schema maintained separately |

## Repository layout

```
signallake/
  core/        pure domain logic — no engine imports, no IO
    normalise.py     canonical forms for names, emails, phones, domains
    blocking.py      candidate key generation
    scoring.py       Fellegi-Sunter comparison and weights
    cluster.py       connected components with the cohesion guard
    survivorship.py  golden record assembly and provenance
    temporal.py      bitemporal interval algebra
    confidence.py    decay model and refresh prioritisation
    contracts.py     layer contracts and quarantine decisions
  io/          the only place that knows about storage
  layers/      bronze, silver, gold transformations
  resolve/     the resolution pipeline wiring core + io
  serve/       FastAPI application
config/        contracts, scoring weights, decay half-lives, sources
data/seed/     generated multi-source B2B dataset with planted ambiguity
dashboard/     the operator view
docs/          this document, plus generated lineage and quality reports
tests/         unit (fast, pure) and integration (over real Delta tables)
```

## What this is not

It does not scrape anything. Sources are files the operator supplies, so the
system makes no claim about where a record came from that the operator cannot
substantiate.

It does not invent contact details. Nothing is generated or guessed; every
value is traceable to a source row, and the confidence score says how much to
trust it.

It does not auto-merge in the review band. That is a product decision: at this
scale the cost of a false merge is unbounded.
