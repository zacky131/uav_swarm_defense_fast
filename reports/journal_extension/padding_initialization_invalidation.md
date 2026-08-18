# Journal protocol v1 invalidation

Status: **invalid for scientific analysis; retained for provenance**

## Cause

Mixed-population environments used a fixed 8-defender observation capacity. Before protocol v2,
reset created defender y-coordinates with `linspace(..., max_count=8)` and then activated the
first `initial_active_count` slots. Teams with 3--6 active defenders therefore occupied only the
lower portion of the defense line. The intended controlled population comparison requires the
active team itself to be evenly spaced across that line, independently of inactive padding.

## Affected artifacts

- all completed mixed-policy runs matching
  `runs/journal_extension/journal_mixed_<method>_seed<0-4>`;
- all fixed, mixed, baseline, OOD, top-k, and benchmark evaluations under
  `outputs/journal_extension`;
- `reports/journal_extension/method_freeze.json` and any statistics derived from it;
- tables and figures generated from those evaluation outputs.

This includes outputs whose checkpoint is frozen and otherwise valid: the evaluated scenario
geometry was wrong for padded teams below eight defenders.

## Corrective protocol

Protocol `journal_scalability_v2_active_count_spacing`:

1. spaces active defenders using `initial_active_count`, leaving inactive padded slots masked;
2. uses an exact 4-defender/20-attacker-capacity environment for fixed Stage 3 M2 and flat-IPPO
   checkpoints while scheduling the journal 12-attacker episode;
3. records the protocol in learning configs, run manifests, checkpoints, freeze manifests, and
   evaluation metadata;
4. rejects v1 resumes and freeze manifests;
5. writes corrected runs, outputs, and reports to `runs/journal_extension_v2`,
   `outputs/journal_extension_v2`, and `reports/journal_extension_v2`.

No v1 artifact was deleted or overwritten.
