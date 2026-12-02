# Blueprint Compliance Authority

`PROJECT2_DATA_JUICER_GOVERNANCE_BLUEPRINT_ZH.md` at the workspace root is the
mandatory decision and reference-implementation baseline for this project.

Decision order:

1. Preserve upstream Data-Juicer v1.6.3 and its license.
2. Follow the blueprint's L0-L4 architecture and stage boundaries.
3. Reuse upstream operators before adding project-owned operators.
4. Keep project-owned implementations under `custom_pipeline/`.
5. Treat `custom_pipeline/STAGE2.md` as a legacy L0 engine benchmark only.
6. Use `docs/experiments/stage2_tri_state/` for corrected L1 evidence and
   `docs/experiments/stage3_l2/` for Prompt-Only decontamination evidence.

No result may be described as production or broadly generalizable when it was
measured only on deterministic synthetic fixtures.
