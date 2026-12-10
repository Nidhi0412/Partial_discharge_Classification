# Current local Phase 1 dataset

Phase 1 was rebuilt and verified on this computer on 9 December 2026 at the user's request. The successful version is **`local_rebuild_20261209_v3/`**. Earlier attempt directories retain their failure records and are not training inputs.

- [Complete dataset preparation report](local_rebuild_20261209_v3/dataset_preparation/DATASET_PREPARATION_REPORT.md).
- [Development waveform and scalogram gallery](local_rebuild_20261209_v3/dataset_preparation/ASSET_GALLERY.html).
- [Final independent output verification](local_rebuild_20261209_v3/FINAL_VERIFICATION.json).
- [Phase 2 handoff](local_rebuild_20261209_v3/PHASE2_HANDOFF.md).

The verified dataset contains 338 eligible waveform parents and 1,690 Representation B images, with 271/1,355 development and 67/335 holdout parents/images. All 120 leakage checks passed. All generated PNG hashes and decoded-pixel hashes were rechecked. Both trainer input profiles passed validation-only checks.

The original computer's files are no longer required to use this local dataset. Its historical manifest remains unavailable for direct comparison: the split is a documented deterministic reconstruction from unchanged historical code, original seeds and exact inventory row order. Freeze the new version's manifest for all five models.

CNN training has not started. The task's explicit Phase 1 review approval gate still applies. The earlier review and Phase 2 plan are preserved; their transfer requirement is superseded by this successful local rebuild.
