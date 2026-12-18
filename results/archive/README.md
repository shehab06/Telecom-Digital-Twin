# Historical evidence

[Evidence archive](evidence.zip) contains the 28 original non-cache files from `outputs/phase2/testnew/41523926ca1979ae` at revision `96af216`, ten Phase 1 audit summaries and one consolidated carrier table. Its SHA-256 is `7df72a9c106eec1ed21153aa22eb1c3dc79586a5acb575356f97bdad1bef3583`.

The table preserves all 288 per-carrier records from 72 trace/split combinations, including timings and retries. Its keys are `trace`, `subset` and `earfcn`. Two pilot rows also appear in solver screening. One reference row is shared between solver and materials. Keep the separate study contexts when using the reports.

The [diagnostic preset](phase2_fit_earfcn6250_mae8_88.yaml) is retained for the legacy split comparison. The [Phase 1 parameters](validation.yaml) describe the archived audit. Neither file is a recommended default. The original provisional solver choice inside the ZIP predates review.

Run `python -m src.experiments.reports` at the repository root to regenerate the four historical report folders. It reads the archive and leaves local run reports alone. Keep this archive separate from active caches. The historical files do not contain a complete frozen inventory or ray gains.

For a byte-for-byte copy of the original 450 tracked files, use the Git history from a clone containing the old revision.

```bash
git archive --format=zip --output=outputs-original.zip 96af216 outputs/phase2
```
