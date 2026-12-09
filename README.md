# SignalLake

Entity resolution for B2B contact data that can **account for itself**.

Every published value names the sources behind it and the policy that chose
it. Every fact carries both when it was true and when we came to believe it.
An erasure propagates through the resolution that fused the records, not
just the rows. And the accuracy claim is a measured number against a
labelled set, not an adjective.

```
Precision 1.000   Recall 1.000   F1 1.000
10 correct merges, 0 false, 0 missed — every planted case resolved as intended
```

---

## The four problems

Joining contact records is easy. These four are the reason a B2B data
platform is hard, and each one has a module.

**Identity.** Two records are the same person — or they are a father and
son at one firm, two colleagues behind one switchboard, or two strangers
who both use Gmail. Blocking proposes, Fellegi-Sunter scoring decides in
bits, and clustering has to resist transitivity pulling half the company
into one entity.

**Time.** A title was correct when it was collected. Nothing observes the
moment it stops being true. Gold rows carry four timestamps on two
independent axes, so "what did we tell you in June, and when did we find out
we were wrong" has an answer.

**Trust.** Confidence is modelled, not stored. Evidence decays on a
per-field half-life and independent sources combine by noisy-OR, so a
crawler repeating itself buys nothing while a second source lifts
confidence sharply.

**Erasure.** Resolution dissolves a row into golden values, cluster edges
and history. Deleting the row is the easy quarter of the job.

---

## See it in 30 seconds

```bash
pip install -e ".[serve,dev]"

signallake demo        # resolve the labelled dataset, then erase a record
signallake benchmark   # score the resolver; non-zero exit if it regressed
signallake snapshot    # capture a resolved run as JSON for the console
signallake serve       # the API on :8000, docs at /docs

cd frontend && npm ci && npm run dev   # the console on :5173
```

`signallake demo` resolves 36 records into 26 entities, scores itself
against ground truth, then erases a planted bridge record and shows the
entity it was holding together split apart.

---

## Measured, not asserted

"Our matching is accurate" is not a claim a data platform gets to make
without a labelled set and a number. There is a seeded dataset of 14
planted cases — each one a shape where a plausible matcher gets the wrong
answer — with ground truth declared alongside the rows.

| | plants | expected |
|---|---|---|
| A | same person, a later source reports a worse name | merge |
| B | same surname and employer, different people | keep apart |
| C | father and son, same name, same firm | keep apart |
| D | job change across employers, linked by a direct line | merge |
| E | two people behind one role mailbox | keep apart |
| F | two strangers on the same free email provider | keep apart |
| G | a Vice President and a President, same surname | keep apart |
| H | eight colleagues behind one switchboard number | keep apart |
| I | a shared desk phone pulling a colleague into another entity | partial |
| J | a record nobody has verified since 2019 | refresh queue |
| K | two equally credible sources disagreeing on a title | review queue |
| L | a bridge record holding two others together | merge, then split on erasure |
| M | a rebrand against what may be a typo | merge |
| N | rows carrying nothing to identify anyone by | quarantine |

Sixty-odd records rather than six million, because the point is judgement
rather than throughput. A million clean rows would score beautifully and
prove nothing.

**Precision and recall are reported separately and never averaged away.**
They are different business failures costing different things: a false
merge sends one person's details out under another person's name and loses
accounts; a missed merge leaves a duplicate and annoys. The floors are
asymmetric on purpose — precision 1.00, recall 0.80 — and the benchmark is
a CI gate, because a matcher quietly getting worse is the failure this
whole project is arranged to prevent.

---

## What the benchmark found

The first run scored **precision 0.533**. Five planted cases broke, and
every one was the same class of bug: features that Fellegi-Sunter assumes
are conditionally independent but which measure the same underlying fact.

| the error | why it mattered |
|---|---|
| `employer_domain` and `company_name` both counted | **+16.6 bits for agreeing on an employer** — on its own nearly the merge bar. Any two colleagues were most of the way to being declared one person before a single piece of personal evidence was weighed. Behind all five failures. |
| email similarity measured across the whole address | The domain is two thirds of the string, so it mostly measured "same company" — already counted once. |
| email's `u` estimated on the general population | The scorer only ever sees *blocked* pairs, which already agree on something. Corporate local parts are generated from names by a formula, so near-identical addresses are commonplace among colleagues rather than rare. This gave +7.45 bits to `m.lindqvist` against `i.lindqvist`. |
| `Jr`/`Sr` discarded as post-nominals alongside `PhD` | A father and son at one firm agreed on every field. A generational suffix is identity, not decoration. |
| `evidence_is_thin` counted comparable *columns* | `given_name` and `family_name` read as two corroborations, so an exact full-name match with no email, phone or shared employer auto-merged. Two people can share a full name. |

Two **vetoes** were added for the near-deterministic cases — differing
stated generational suffixes, and two fully-stated given names that differ.
Expressing near-certainty through an `m` value means picking a number like
0.0001, which is not an estimate of anything but a threshold in disguise,
chosen to make one case land the right side of a bar. A rule written as a
rule is reviewable. Both route to **review**, never rejection, because the
residual false-veto case is real: a legal name filed against a preferred one.

**One failure was the benchmark's own fault.** Case I originally labelled
"Jon Alvarez" and "Jonathan Alvarez" at one company as two people. The
matcher merged them, correctly — the label was wrong, not the resolver. The
case was rebuilt around an answer that is not arguable, and the mistake is
recorded in the module docstring rather than quietly corrected: a benchmark
whose ground truth moves whenever the system disagrees with it measures
nothing.

---

## Architecture

```
                    core/          ← no storage imports, anywhere
  normalise ─ blocking ─ scoring ─ cluster      identity
  temporal ─ survivorship ─ confidence          time and trust
  contracts ─ erasure                           gates and Article 17
                      │
       io/store.py    │  one Protocol, ~12 methods
   MemoryStore │ DeltaStore (delta-rs, no JVM)
                      │
  layers/   bronze → silver → gold        medallion
  resolve/  pipeline                      orchestration, stops where it should
  eval/     seed + benchmark              the labelled set and the score
  serve/    api + snapshot                FastAPI, and the console's data

  frontend/ the resolution console        Vite + React + TypeScript
```

**The hard part is not the engine.** It is the resolution logic, the
temporal model and the trust model — so those are pure Python with no
engine imports at all, and the engine sits at the edges behind a narrow
port. That buys three things that each cost real time when missing: the
suite runs in under four seconds, so it runs on every change; the engine is
a decision that can be revisited rather than a migration; and time travel
is depended on as a *capability* rather than as Delta's spelling of it.

Both store implementations run through one parametrised test body, which
caught four divergences that would otherwise have surfaced in production —
including pandas turning a missing string into `nan`, a float that fails
`is None` and would have flowed into a contract check unnoticed.

### Why delta-rs rather than Spark

Blocking caps every comparison set, so the candidate graph fits in memory by
design. Spark would add a cluster, a shuffle and a JVM to a workload that
needs none of them, in exchange for a transaction log delta-rs already
provides. At a scale where the shuffle earns its keep, the port is the
seam — a new class, not a rewrite.

---

## Design decisions worth defending

**Survivorship is one merit function with a per-field weight vector**, over
five signals normalised to 0–1: recency, trust, completeness, verification,
consensus. "Most recent wins" is just `Weights(recency=1)`.

It has to be per field, because recency is wrong for most of them:

- a **title** follows recency — people get promoted
- a **name** must not. `NAME` carries a recency weight of exactly zero, so a
  fresh crawl reporting "P. Raghunathan" can never overwrite "Priyanka
  Raghunathan". Otherwise the record degrades at every refresh and nobody
  notices for months
- an **email** follows verification — an address that bounced this morning
  is worth less than one that delivered last year
- a **domain** follows consensus, weighted by trust so three scrapes of one
  aggregator cannot outvote a filing

**Contested fields are flagged, not resolved.** Quietly picking one of two
credible answers ships the wrong value with the confidence of a sure one,
and nobody finds out until it is in front of a prospect. The runner-up is
the leading *disagreement*, not second place — with three sources agreeing
and one dissenting, second place is another agreeing row, and reading that
slot would hide the dissent entirely.

**Confidence combines by noisy-OR over distinct sources.**

```
confidence = 1 − Π (1 − trustᵢ · 2^(−ageᵢ / half_life))
```

Re-scraping the same source adds nothing; a second independent source lifts
confidence sharply and a fifth barely moves it. A model that refreshes a
timestamp on every sighting reads a stuck crawler as a continuously
verified fact — the easiest way for a data platform to be confidently wrong
at scale. Confidence is capped at 0.999: with enough agreeing sources the
product of doubts underflows float64 and the arithmetic reports exactly
1.000, and the subject can change job the morning after every source agreed.

**Half-lives are per field.** A work email dies the week someone leaves
(270 days); a family name does not (a century). One global freshness window
either expires names needlessly or keeps titles far too long.

**The refresh queue is predictive.** Ranking by lowest confidence first only
ever queues records that are *already* shipping wrong. `days_until` solves
for when a belief will cross the serve line, so the queue can be worked
before the damage.

**A rejected row must not reject the batch — but a rejection *rate* must.**
One malformed record killing a ten-million-row load is how pipelines come to
be run with validation switched off, which is strictly worse than no
contract at all because now nobody knows what got in. Per-row tolerance
without a batch limit is how a layer ends up half empty while every
report stays green. Quarantine keeps the original payload so recovery is
a replay, not a re-fetch — and for a source that has moved on, a re-fetch
would not return the same rows.

**Drift is asymmetric on purpose.** A new field is noted and passed, because
a new column is usually a source improving and rejecting it means never
noticing. A missing expected field is a violation. Treating both as errors
trains people to ignore the report.

---

## Erasure, properly

GDPR Article 17 is straightforward in a system that stores rows. Here
resolution has dissolved the row into four things that outlive it.

| | what is actually required |
|---|---|
| **Golden values** | their email may be the value gold serves. `affected_fields` includes fields the erased source *lost* — a losing candidate still shaped consensus and the contest margin |
| **Cluster edges** | their row may be the only link holding two others together. The cluster is re-resolved and the report names what split. An erasure that leaves the entity merged has asserted a person nobody has evidence for |
| **History** | a fused golden value cannot be partly redacted, so the entity's history is purged and rebuilt from the survivors |
| **Re-ingestion** | erase today, re-crawl Friday, and they are back. A tombstone is screened at ingest, matching on any identifying field |

Certificates are **hash-chained**: each commits to its predecessor's digest,
and `verify()` checks both the link and a recomputation. That is a pincer —
edit the contents and the digest no longer matches; recompute the digest to
cover the edit and the successor's link breaks. Certificates carry counts
and digests, never values: a log recording what it deleted would reintroduce
exactly the data the request removed.

**An honest limit, written into the module rather than left implied.** A
tombstone has to be testable against a candidate value to do its job, so it
is pseudonymisation, not anonymisation. The salt means a leaked tombstone
table cannot be enumerated offline against a dictionary of common
addresses. That is a real protection, and it is not the same as the table
holding no personal data. Calling it anonymisation is the kind of claim
that fails an audit.

---

## The API

Three endpoints are the product; the rest are ordinary reads.

| | |
|---|---|
| `GET /entities/{id}/explain` | why these records are one person, and why each value won — sources, policy, rejected alternatives. A singleton says "no merge was made" explicitly, because that and "a merge was made but cannot be explained" are opposite answers |
| `GET /entities/{id}/history?valid_at=&known_at=` | the two axes. A query about a past belief returns **nothing** rather than silently returning the present: answering a question about 2020 with today's data is worse than answering it with nothing |
| `POST /erasure` | Article 17, reporting what it changed to *other* entities |

Also `/benchmark`, which runs the labelled set live — so the accuracy claim
is checkable on the spot rather than living only in CI.

**Writes need a token; reads do not.** A missing token mints a random one
rather than disabling authentication, and `/health` says so. The failure
mode of the alternative is a demo deployed with its write endpoints open.

---

## The console

`frontend/` is a Vite + React + TypeScript application, not a generated
page. It was a generated page first, and the reason it stopped being one is
worth stating: emitting HTML from a Python `str.format()` template meant
every change to a hover state went through doubled braces, and the review
question "does this read correctly?" could not be answered without running
the generator. Data on one side, rendering on the other.

It ships an embedded snapshot and refetches from a live API when one is
configured, so **the page works with no service running**. A dashboard that
shows an error screen when the backend is asleep is a dashboard that fails
in the one meeting that matters. The status strip states which of the two
it is showing, permanently, rather than only when something is wrong.

Four pieces are interactive, each because it turns a claim into something
you can argue with:

| | |
|---|---|
| **Evidence waterfall** | one scored pair decomposed into signed bars from a centre line, with the merge and review thresholds marked. `+18.13` says nothing; `+9.27 domain, +8.26 surname, −6.64 generation` is a claim a reviewer can disagree with |
| **Cluster graph** | the records inside an entity and the edges that joined them, thickness by bit weight. A **rejected** pair is drawn dashed rather than omitted, because an absent line and a line nobody drew are different facts and the second is the one that explains a split. Laid out on a circle, not by force simulation — a force layout is non-deterministic, so two screenshots cannot be compared |
| **Bitemporal scrubber** | two draggable axes, valid time and system time, that genuinely re-filter the field table. Rows **vanish** rather than grey out: a value not yet believed is absent, not dimmed |
| **Command palette** | ⌘K, subsequence matching over entities and views |

**Every data colour was validated, not chosen.** The band ramp, the
diverging pair and all chrome text were run through a contrast and
colour-vision-deficiency checker *against these two surfaces* rather than
against white and black. That caught a real defect: the obvious first
choice — a status palette, warning against serious — measures ΔE 12.1 on
the normal-vision scale, under the floor of 15, so a full-colour reader
cannot reliably tell those two segments apart. It was replaced with a
single-hue ordinal ramp, and polarity is carried by the ordering, the
labels and the serve-line divider instead. The light theme needed its own
steps rather than an inverted copy: the reference ramp's lightest step
falls to 1.80:1 on this paper ground.

The snapshot is a contract between two languages that no compiler checks —
Python writes the JSON, hand-written TypeScript types read it — so
`tests/test_snapshot.py` pins its shape, and CI fails if the committed
snapshot has drifted from the code that produces it.

```bash
signallake snapshot                    # regenerate frontend/src/data/snapshot.json
cd frontend && npm ci && npm run dev   # :5173
npm run build                          # static site in frontend/dist
```

---

## Running it

```bash
# Local, persistent
signallake --store ./lake ingest contacts.csv --source crm
signallake --store ./lake forget someone@example.com --reference DSR-412
signallake --store ./lake tables

# Container
docker compose up --build          # :8000, lake on a volume
```

Deploy blueprints are committed: `render.yaml` for the API (on a disk, not
ephemeral storage — a restart onto an empty filesystem would lose every
tombstone and certificate) and `vercel.json` for the console, which builds
the snapshot with Python and then the static site with Vite.

---

## What is here

| | |
|---|---|
| ~9,100 lines | library code across 21 modules |
| ~7,900 lines | tests — **910 of them, 99% coverage** |
| ~3,900 lines | the console — TypeScript, CSS, no UI framework beyond React |
| 5 gates in CI | lint, types, tests with a coverage floor, the accuracy benchmark, and the console build |

The accuracy benchmark is a separate CI job on purpose: a red test says the
code broke, a red benchmark says the resolver got *worse*. Different
problems, and the second is the one that matters here. The console build is
separate for the same reason: it fails when the snapshot contract drifts,
which no amount of Python testing detects.

---

## Honest limitations

Written down because a system described only by its strengths has not been
looked at closely.

- **Single node.** Blocking makes the candidate graph fit in memory, and
  nothing here shards. The storage port is the seam where that changes.
- **Western name ordering.** The parser takes the last token as the family
  name, which is right for the sources ingested and wrong for several
  others. Stated in the module rather than hidden.
- **The `m` and `u` values are reasoned estimates, not fitted.** They are
  argued for in comments and validated against the labelled set, which is
  not the same as EM-estimating them from a large sample of known matches.
  The benchmark is what keeps them honest, and it found five that were
  wrong.
- **The labelled set is small and hand-built.** 36 records. It is dense in
  hard cases by design, which makes it a good regression gate and a poor
  estimate of production accuracy.
- **Trust weights are configuration with invented defaults.** A real
  deployment knows its own sources; these numbers are a starting point.
- **Tombstones are pseudonymised, not anonymous** — see above.
- **No incremental resolution.** Each run re-resolves the whole of silver.
  Correct, and wasteful past a certain size.
- **The console has no automated visual regression test.** Its logic is
  type-checked and its data contract is pinned, but layout is verified by
  rendering it and looking — which catches what a screenshot diff catches,
  once, by hand.

---

MIT. Built by [Raktim Chandra](https://raktimchandra.vercel.app).
