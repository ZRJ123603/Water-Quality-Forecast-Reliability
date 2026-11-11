# Legacy compatibility and preserved provenance

The public-facing project title and documentation are journal-neutral. Existing executable and scientific identifiers are retained where changing them would alter imports, logical paths, model registries, checksums or experimental lineage.

- `src/ems_paths.py`, its imports and `_ems_*` adapter names implement actual path routing.
- `EMS_FULL_PROJECT_ROOT` is the existing opt-in environment variable for an independent full-data workspace; its key is unchanged.
- `EMS_V2`, `EMS-V2`, lower-case `ems` paths and the stage-1 audit filename are historical experiment/version identifiers used by frozen sources or registries. They are not current journal submission descriptions.
- Frozen scientific source files, configuration descriptions, archived result workbooks and source-hash expectations are unchanged. Byte-level integrity tests continue to use the original expected hashes.
- Old source paths in manifests identify provenance or required external inputs. Their presence does not mean those inputs are in the checkout. The runtime route map is authoritative for packaged equivalents; unresolved full-study inputs remain external requirements.
- `CITATION.cff` identifies this independent, journal-neutral repository. Frozen source paths and experimental identifiers retain their original provenance.
- Substring matches inside ordinary terms such as `items`, `systems` and `problems` are unrelated to the journal name.

The original `FILE_MANIFEST.csv` is a historical build record. `REPOSITORY_FILES_SHA256.csv` inventories current tracked/new documentation files and excludes its own hash and ignored run outputs. No scientific asset was renamed or deleted for cosmetic reasons. This repository starts with a new Git history. The source repository and its existing commits, annotated tags and releases are retained unchanged.

The original `paper_positioning.journal_target` in `configs/paper_protocol/02A_CROSS_ARCH_OBSERVATION_SHIFT_PROTOCOL.json` is preserved historical metadata, not the current submission target. The whole-file SHA-256 is recorded in asset provenance and is used by the historical recovery workflow when validating saved stage-2 results. Altering only that journal field would change the frozen protocol hash, so the old value is explicitly retained rather than rewriting experimental history.
