# The Lumascope API changelog

Every change to the API after `4.0.0` is a row here, with the plugin API level
it raised ([`plugin-api-levels.md`](plugin-api-levels.md)). Before `4.0.0`
the API is fluid by design, and nothing is recorded here. What the API is, and
what freezes, is the guide's ([`api-guide.md`](api-guide.md)).

- **Type** `additive` (a new optional argument, field or member): a minor
  version bump (4.x.0); a patch bump is fixes only.
- **Type** `behavior-change`: a minor version bump.
- **Type** `rename` / `removal`: a deprecation cycle (the old name kept with a
  `FutureWarning`, removed in the next major version), or a major version bump.

| Level | Version | Type | Member | Change |
|---|---|---|---|---|

(No entries yet: 4.0.0 has not shipped.)
