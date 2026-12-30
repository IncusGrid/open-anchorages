# Cross-Release Anchorage Patches (`patches/`)

Curated, self-retiring Open-Data GeoJSON patches carrying forward verified anchorages discovered
by earlier open-source Open Anchorages algorithm releases when rule refinements in a newer release
prune individual valid bays.

Every feature preserves its exact original open-data release provenance (`source_release`,
`patch_kind`, `id`, `provenance`, `families`, `name_source`, `license_mode`) and carries zero PII.

## Included Patches

- `v1.0.0-anchorages-odbl.geojson`: **105** anchorages discovered by the `open-anchorages/v1.0.0`
  algorithm run (`source_release: "open-anchorages/v1.0.0"`) that sit `>= 400 m` from newer release
  berths.
- `v1.1.0-anchorages-odbl.geojson`: **1,040** anchorages discovered by the `open-anchorages/v1.1.0`
  algorithm run (`source_release: "open-anchorages/v1.1.0"`) that sit `>= 400 m` from `v1.2.0`
  berths.

## Self-Retiring Usage

Any patch entry within `400 m` of an anchorage natively discovered by a newer algorithm release is
automatically skipped — zero duplicate pins across rebuilds.

```bash
python3 -m open_anchorages.merge_patches \
  --base /path/to/global-anchorages-odbl.geojson \
  --additions patches/ \
  --out /path/to/global-anchorages-merged-odbl.geojson
```
