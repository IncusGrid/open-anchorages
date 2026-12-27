#!/usr/bin/env bash
# Publish a verified Open Anchorages dataset release to GitHub Releases.
#
# Usage:
#   ./scripts/publish_release.sh <tag> <assets_dir> [options]
#
# Example:
#   ./scripts/publish_release.sh v1.0.0 ./release_v1
#   ./scripts/publish_release.sh v1.1.0 ./release_v1_1 --draft
#   ./scripts/publish_release.sh v1.0.0 ./release_v1 --dry-run
#
# Options:
#   --repo OWNER/NAME   Target GitHub repo (default: inferred from git origin)
#   --notes FILE        Markdown release notes file (default: <assets_dir>/RELEASE_NOTES_<tag>.md,
#                       or auto-generated if absent)
#   --draft             Create the GitHub Release as a draft
#   --prerelease        Mark the GitHub Release as a prerelease
#   --clobber           Overwrite assets if the release already exists
#   --allow-dirty       Allow running with uncommitted local changes
#   --dry-run           Validate assets, checksums, and notes without pushing tag or release
set -euo pipefail

usage() {
  sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-1}"
}

[[ $# -lt 2 ]] && usage 1
TAG="$1"
ASSETS_DIR="$2"
shift 2

REPO=""
NOTES_FILE=""
DRAFT=0
PRERELEASE=0
CLOBBER=0
ALLOW_DIRTY=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo)        REPO="${2:?missing value for --repo}"; shift 2 ;;
    --notes)       NOTES_FILE="${2:?missing value for --notes}"; shift 2 ;;
    --draft)       DRAFT=1; shift ;;
    --prerelease)  PRERELEASE=1; shift ;;
    --clobber)     CLOBBER=1; shift ;;
    --allow-dirty) ALLOW_DIRTY=1; shift ;;
    --dry-run)     DRY_RUN=1; shift ;;
    -h|--help)     usage 0 ;;
    *)             echo "Unknown option: $1" >&2; usage 1 ;;
  esac
done

if [[ ! "$TAG" =~ ^v[0-9]+\.[0-9]+\.[0-9]+([-.][A-Za-z0-9.]+)?$ ]]; then
  echo "ERROR: Tag '$TAG' must follow semantic versioning (e.g. v1.0.0, v1.1.0-rc.1)." >&2
  exit 1
fi

ASSETS_DIR="$(cd "$ASSETS_DIR" && pwd)"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if [[ $ALLOW_DIRTY -eq 0 && -n "$(git status --porcelain)" ]]; then
  echo "ERROR: Working tree has uncommitted changes. Commit/push first or pass --allow-dirty." >&2
  exit 1
fi

command -v gh >/dev/null 2>&1 || { echo "ERROR: GitHub CLI (gh) is required." >&2; exit 1; }
command -v sha256sum >/dev/null 2>&1 || { echo "ERROR: sha256sum is required." >&2; exit 1; }
PYTHON_BIN="${PYTHON_BIN:-python3}"
command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "ERROR: python3 is required." >&2; exit 1; }

if [[ -z "$REPO" ]]; then
  ORIGIN_URL="$(git remote get-url origin)"
  REPO="$(echo "$ORIGIN_URL" | sed -E 's#^(https://github\.com/|git@github\.com:)##; s#\.git$##')"
fi

# 1. Discover required dataset assets (auto-compressing anchorages GeoJSON if uncompressed)
ANCH_ASSET=""
for cand in \
  "$ASSETS_DIR"/global-anchorages-*-odbl.geojson.zst \
  "$ASSETS_DIR"/global-anchorages-odbl.geojson.zst; do
  if [[ -f "$cand" ]]; then
    ANCH_ASSET="$cand"
    break
  fi
done
if [[ -z "$ANCH_ASSET" ]]; then
  for cand in \
    "$ASSETS_DIR"/global-anchorages-*-odbl.geojson \
    "$ASSETS_DIR"/global-anchorages-odbl.geojson; do
    if [[ -f "$cand" ]]; then
      command -v zstd >/dev/null 2>&1 || { echo "ERROR: zstd is required to compress $cand" >&2; exit 1; }
      echo "Compressing $(basename "$cand") with zstd -19 ..."
      zstd -19 -f "$cand" -o "${cand}.zst"
      ANCH_ASSET="${cand}.zst"
      break
    fi
  done
fi

MARINA_ASSET="$ASSETS_DIR/global-marinas-odbl.geojson"
YARD_ASSET="$ASSETS_DIR/global-boatyards-odbl.geojson"
MOOR_ASSET="$ASSETS_DIR/global-moorings-odbl.geojson"

DATASET_ASSETS=()
for f in "$ANCH_ASSET" "$MARINA_ASSET" "$YARD_ASSET" "$MOOR_ASSET"; do
  if [[ -z "$f" || ! -f "$f" ]]; then
    echo "ERROR: Missing required dataset asset: ${f:-global-anchorages-*.geojson.zst} in $ASSETS_DIR" >&2
    exit 1
  fi
  DATASET_ASSETS+=("$f")
done

# 2. Validate JSON FeatureCollections, feature counts, and zero PII/vessel identifiers
echo "Validating dataset assets in $ASSETS_DIR ..."
COUNTS_TSV="$("$PYTHON_BIN" - "${DATASET_ASSETS[@]}" <<'PY'
import json, subprocess, sys
from pathlib import Path

PII_KEYS = {"mmsi", "imo", "callsign", "ship_name", "vessel_name", "user_id", "email"}

for raw_path in sys.argv[1:]:
    p = Path(raw_path)
    if p.suffix == ".zst":
        data = subprocess.check_output(["zstd", "-dc", str(p)])
        doc = json.loads(data)
    else:
        doc = json.loads(p.read_bytes())
    if doc.get("type") != "FeatureCollection" or not isinstance(doc.get("features"), list):
        raise SystemExit(f"ERROR: {p.name} is not a valid GeoJSON FeatureCollection")
    feats = doc["features"]
    if len(feats) == 0:
        raise SystemExit(f"ERROR: {p.name} has 0 features")
    for feat in feats:
        props = feat.get("properties") or {}
        bad = PII_KEYS.intersection(k.lower() for k in props.keys())
        if bad:
            raise SystemExit(f"ERROR: {p.name} contains forbidden PII/vessel keys: {sorted(bad)}")
    sz = p.stat().st_size
    if sz >= 1024 * 1024:
        hsize = f"{sz / (1024 * 1024):.1f} MB"
    else:
        hsize = f"{sz / 1024:.0f} KB"
    print(f"{p.name}\t{len(feats)}\t{hsize}")
PY
)"
echo "$COUNTS_TSV" | awk -F'\t' '{printf "  OK  %-42s %9s features (%s)\n", $1, $2, $3}'

# 3. Regenerate & verify SHA256SUMS.txt
SUMS_FILE="$ASSETS_DIR/SHA256SUMS.txt"
(
  cd "$ASSETS_DIR"
  BASENAMES=()
  for f in "${DATASET_ASSETS[@]}"; do
    BASENAMES+=("$(basename "$f")")
  done
  sha256sum "${BASENAMES[@]}" > "$SUMS_FILE"
  sha256sum -c "$SUMS_FILE"
)

# 4. Resolve or auto-generate release notes
TMP_NOTES=""
cleanup() { if [[ -n "$TMP_NOTES" ]]; then rm -f "$TMP_NOTES"; fi; }
trap cleanup EXIT

if [[ -z "$NOTES_FILE" && -f "$ASSETS_DIR/RELEASE_NOTES_${TAG}.md" ]]; then
  NOTES_FILE="$ASSETS_DIR/RELEASE_NOTES_${TAG}.md"
fi

if [[ -z "$NOTES_FILE" ]]; then
  TMP_NOTES="$(mktemp)"
  NOTES_FILE="$TMP_NOTES"
  TOTAL_PLACES="$(echo "$COUNTS_TSV" | awk -F'\t' '{s+=$2} END{print s}')"
  {
    echo "# Open Anchorages ${TAG}"
    echo ""
    echo "Global open-data release covering **${TOTAL_PLACES} coastal maritime places**, built exclusively from openly licensed hydrographic, earth-observation, vessel-density, place, and coastal-geometry datasets."
    echo ""
    echo "> **Important Notice:** All outputs are informational and research datasets only. **DO NOT USE FOR NAVIGATION.** Always consult official up-to-date nautical charts, Notices to Mariners, and local piloting conditions."
    echo ""
    echo "## Release Assets"
    echo ""
    echo "| Asset | Places | Size | License |"
    echo "|---|---:|---:|---|"
    echo "$COUNTS_TSV" | while IFS=$'\t' read -r name count size; do
      lic="ODbL 1.0"
      if [[ "$name" == *boatyards* || "$name" == *moorings* ]]; then
        lic="ODbL 1.0 + CDLA-Permissive-2.0"
      fi
      echo "| \`${name}\` | **${count}** | ${size} | ${lic} |"
    done
    echo "| \`SHA256SUMS.txt\` | — | — | SHA-256 checksums |"
    echo ""
    echo "## Verify Downloads"
    echo ""
    echo '```bash'
    echo "sha256sum -c SHA256SUMS.txt"
    echo '```'
  } > "$NOTES_FILE"
fi

ALL_UPLOAD_ASSETS=("${DATASET_ASSETS[@]}" "$SUMS_FILE")
echo "Target repo:  $REPO"
echo "Release tag:  $TAG (commit $(git rev-parse --short HEAD))"
echo "Notes file:   $NOTES_FILE"
echo "Assets (${#ALL_UPLOAD_ASSETS[@]}):   ${ALL_UPLOAD_ASSETS[*]##*/}"

if [[ $DRY_RUN -eq 1 ]]; then
  echo "DRY RUN complete — no tag or GitHub Release was created."
  exit 0
fi

gh auth status >/dev/null

if gh release view "$TAG" --repo "$REPO" >/dev/null 2>&1; then
  if [[ $CLOBBER -eq 1 ]]; then
    echo "Release $TAG already exists on $REPO; updating notes and clobbering assets..."
    gh release edit "$TAG" --repo "$REPO" --title "Open Anchorages $TAG" --notes-file "$NOTES_FILE"
    gh release upload "$TAG" "${ALL_UPLOAD_ASSETS[@]}" --repo "$REPO" --clobber
  else
    echo "ERROR: Release $TAG already exists on $REPO. Pass --clobber to replace its assets." >&2
    exit 1
  fi
else
  EXTRA_FLAGS=()
  [[ $DRAFT -eq 1 ]] && EXTRA_FLAGS+=(--draft)
  [[ $PRERELEASE -eq 1 ]] && EXTRA_FLAGS+=(--prerelease)
  gh release create "$TAG" "${ALL_UPLOAD_ASSETS[@]}" \
    --repo "$REPO" \
    --target "$(git rev-parse HEAD)" \
    --title "Open Anchorages $TAG" \
    --notes-file "$NOTES_FILE" \
    "${EXTRA_FLAGS[@]}"
fi

echo "Published release $TAG on https://github.com/$REPO/releases/tag/$TAG"
