# Handwritten Gole glyph collection protocol (Q3)

> **Status: prepared protocol — collection has NOT happened yet.**
> As of writing, **0 volunteers** have taken part and **no genuine
> handwritten samples exist** for this project. This document and the
> app in `../app/` are instruments prepared in advance. Nothing in this
> repository may be described as real volunteer data until collection
> has actually been run under this protocol and the resulting counts
> recorded.

## 1. Purpose

Measure how well a recogniser trained on printed Gole glyphs transfers
to handwritten Gole glyphs, and how much genuine handwriting data
changes that. That requires handwriting from real people, split so that
no writer appears in both training and evaluation data
(writer-independent evaluation).

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

## 2. Participants

- **Target: 30 volunteers; minimum viable: 10.** Below 10 writers,
  writer-independent splits are too small to support claims — report
  results as a pilot only.
- Adults (18+) consent for themselves; minors only with parent/guardian
  agreement, per the consent form.
- Recruit for diversity of handwriting (age range, dominant hand,
  familiarity with the Gole system recorded only as an aggregate count
  if at all — never per-person demographics, to keep the dataset
  anonymous). Do not record names against writer IDs anywhere.
- Participation is voluntary and unpaid unless the coordinator states
  otherwise before consent; any incentive must be disclosed in the
  consent step and must not depend on "quality" of handwriting.

## 3. What each volunteer does

- Reads the purpose/consent screen and ticks the consent checkbox
  (text in `consent_form.md`, consent version 1.0).
- Copies **40 glyphs**, one at a time, in the drawing box (finger,
  stylus, or mouse). Each glyph is one decimal pair shown as a
  reference image (`app/reference/<pair>.png`); the app must not be
  used for collection until all 100 reference images (or an equivalent
  printed reference sheet) are in place.
- Assigned pairs are generated deterministically from the anonymous
  writer ID: each main digit 0–9 and each modifier digit 0–9 appears
  exactly 4 times across the 40, and all 40 pairs are distinct. This
  gives balanced main/modifier coverage per writer without any
  server-side assignment.
- Repetitions: within one session each pair is written once. If a
  volunteer returns for a second session, issue a **new** writer ID
  only if the sessions are to be treated as independent writers —
  otherwise reuse the same ID and accept the same 40 pairs as
  repetitions, recording session count in aggregate. Never silently
  mix the two conventions.
- Estimated time is roughly 10–15 minutes for 40 glyphs (estimate,
  to be confirmed in a pilot run; do not quote it as measured until
  then).
- At the end the volunteer downloads one JSON file
  (`gole-handwriting-<writer_id>.json`) and hands it to the
  coordinator. The app uploads nothing.

## 4. Anonymous writer IDs

- Format `W-XXXXXX` (random, generated in the browser) or a
  coordinator-issued ID matching `[A-Za-z0-9_-]{3,32}`.
- The ID is the **only** link between a person and their samples. Keep
  no list mapping IDs to names, emails, or phone numbers. If a
  coordinator-issued ID is handed out in person, do not write down who
  received which ID.
- Volunteers are told to keep their ID private; it is their withdrawal
  key.

## 5. Data collected (and not collected)

Collected per sample: decimal pair, main digit, modifier digit, PNG
image (base64), stroke coordinates. Per writer: anonymous ID, consent
timestamp, consent version, completed/planned counts.

**Never collected:** name, email, phone, signature, location, device
information, demographics. If a volunteer accidentally writes
identifying text in a drawing, delete that sample on intake and note
the deletion in aggregate counts.

## 6. Intake, storage, and quality checks

- Coordinator receives JSON files through a channel agreed before
  collection (in person / a stated upload or email route — to be
  inserted into the consent form before use).
- Store raw exports in access-controlled, encrypted storage; keep a
  read-only raw copy and work on a copy. Record intake counts (files
  received, samples per file) in aggregate.
- Validate on intake: schema version, 1–40 samples, pair/main/modifier
  consistency, PNG decodes, minimum stroke points (the app already
  rejects empty/near-empty canvases). Reject or quarantine malformed
  files; do not repair handwriting data by hand.
- Deduplicate by writer ID + pair; if the same writer submits twice,
  keep the later complete file and log the replacement in aggregate.

## 7. Splits: writer-independent

- Split **by writer, never by sample**: all samples from one writer go
  to exactly one of train / validation / test. Sample-level splitting
  would leak writer style and inflate results.
- Suggested proportions at 30 writers: 18 train / 6 validation / 6 test
  writers (720 / 240 / 240 samples at 40 each). At the 10-writer
  minimum: 6 / 2 / 2. Fix the split (seeded by writer ID hash) before
  looking at model results, and publish the split lists of writer IDs
  with the dataset.
- Report per-split writer and sample counts with any result.

## 8. Withdrawal

- Before export: closing the page withdraws; nothing exists to delete.
- After handing over the file: the volunteer contacts the coordinator
  through the channel stated in the consent form, quoting only their
  writer ID. Delete that writer's raw file and samples from the
  working dataset, and from any not-yet-released split.
- After public release: remove the writer from later dataset versions;
  copies already downloaded by third parties cannot be recalled. This
  limit is stated in the consent form before participation.

## 9. Privacy and DPDP Act alignment

This protocol follows the principles of India's Digital Personal Data
Protection (DPDP) Act, 2023:

- **Consent first**, specific to the stated purpose, recorded with a
  timestamp and consent-form version.
- **Data minimisation:** drawings and an anonymous ID only; no personal
  identifiers, so samples are not linked to an identity.
- **Purpose limitation:** handwriting-recognition research and the
  stated dataset release only; no re-identification attempts, no
  biometric identification use.
- **Withdrawal** honoured as in §8.
- **Retention:** raw exports kept only while the dataset is maintained;
  delete raw files once the released dataset is final, or state a
  retention period in the consent form before collection.
- **Security:** access-controlled encrypted storage, minimal copies.

This is a good-faith protocol, not legal advice; the coordinator should
have the final consent text and licence checked before real collection,
especially if minors, institutions, or cross-border sharing are
involved.

## 10. Dataset release and licence

- Intended licence: **Creative Commons Attribution 4.0 (CC BY 4.0)**,
  as stated to volunteers at consent time. Do not change the licence
  after collection without re-consent.
- Release includes: images/strokes, pair labels, writer IDs, split
  lists, this protocol, the consent-form version used, and aggregate
  counts (writers, samples, exclusions). No personal data is included
  because none was collected.

## 11. Coordinator checklist before first real use

- [ ] Add all 100 reference images to `app/reference/` from an
      authorised glyph source (or prepare printed reference sheets).
- [ ] Insert the withdrawal/file-handover contact channel into
      `consent_form.md` and confirm the in-app text matches.
- [ ] Confirm CC BY 4.0 (or amend consent text **before** anyone
      consents) and retention period.
- [ ] Pilot with 1–2 people; record actual completion time and any
      confusion; fix wording before wider recruitment.
- [ ] Set up encrypted, access-controlled storage for raw exports.
- [ ] Only then recruit toward 30 volunteers (minimum 10), and record
      real counts as they happen.

## Disclosure

This protocol and the collection app were prepared with AI assistance
as part of the eSetu Gole ML assessment. No collection has taken place
yet (0 volunteers).
