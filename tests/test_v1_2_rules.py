"""Standalone clean-room unit tests for Open Anchorages v1.2.0 discovery, Stage-2 verification, and patches."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from open_anchorages import (
    coast,
    discover_marinas,
    fetch_boatyard_registries,
    fetch_highres_bathy,
    fetch_mooring_registries,
    global_runner,
    inputs,
    merge_patches,
    pipeline,
    plausibility_filter,
    regional_ais,
    tiler,
)


class V12OpenAnchoragesTests(unittest.TestCase):
    def test_noaa_fringe_tile_dense_mask(self):
        xy_us = np.array([[0.0, 0.0], [1000.0, 500.0], [-1500.0, 800.0]])
        xy_fringe = np.array([[90000.0, 0.0], [92000.0, 1000.0]])
        xy_all = np.vstack([xy_us, xy_fringe])

        # Sparse stray tracks -> all False
        stray_stops = [(0.0, 0.0, f"v{i}", {}) for i in range(6)]
        stray_xy = np.array([[i * 100.0, 0.0] for i in range(6)])
        self.assertFalse(bool(pipeline.compute_noaa_dense_mask(xy_all, stray_stops, cKDTree(stray_xy)).any()))

        # One stationary boat with 100 stops -> still False
        dock_stops = [(0.0, 0.0, "same_vessel", {}) for _ in range(100)]
        self.assertFalse(bool(pipeline.compute_noaa_dense_mask(xy_all, dock_stops, cKDTree(np.zeros((100, 2)))).any()))

        # Split border tile: dense US side True, distant non-US coast False
        split_stops = [(0.0, 0.0, f"us_{i}", {}) for i in range(20)] + [(0.0, 0.0, f"fr_{i}", {}) for i in range(3)]
        split_xy = np.vstack([
            np.column_stack([np.linspace(-2000, 2000, 20), np.zeros(20)]),
            np.array([[90000.0, 0.0], [90500.0, 0.0], [91000.0, 0.0]]),
        ])
        m = pipeline.compute_noaa_dense_mask(xy_all, split_stops, cKDTree(split_xy))
        self.assertTrue(bool(m[:3].all()))
        self.assertFalse(bool(m[3:].any()))

    def test_stage2_plausibility_blacklist_and_carryover(self):
        doc = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "id": "anc-e-only",
                    "geometry": {"type": "Point", "coordinates": [3.0, 39.5]},
                    "properties": {
                        "id": "anc-e-only",
                        "name": "Remote E",
                        "provenance": [{"source": "geometry", "families": ["E"], "signals": ["geomorph_pocket_peak"]}],
                    },
                },
                {
                    "type": "Feature",
                    "id": "anc-carry-keep",
                    "geometry": {"type": "Point", "coordinates": [-59.077, -51.568]},
                    "properties": {
                        "id": "anc-carry-keep",
                        "name": "Ajax Bay",
                        "source_release": "open-anchorages/v1.1.0",
                        "patch_kind": "cross_release_carryover",
                        "provenance": [{"source": "geometry", "families": ["E"], "signals": ["geomorph_pocket_peak"]}],
                    },
                },
                {
                    "type": "Feature",
                    "id": "anc-carry-excl",
                    "geometry": {"type": "Point", "coordinates": [-60.0, -51.0]},
                    "properties": {
                        "id": "anc-carry-excl",
                        "name": "Excluded Cove",
                        "source_release": "open-anchorages/v1.1.0",
                        "patch_kind": "cross_release_carryover",
                        "provenance": [{"source": "geometry", "families": ["E"], "signals": ["geomorph_pocket_peak"]}],
                    },
                },
            ],
        }
        excl = {
            "exclusions": [
                {"id": "excl-1", "kind": "anchorage", "lat": -51.0, "lon": -60.0, "radius_m": 200, "allow_if_corroborated": False}
            ]
        }
        cleaned, report, _ = plausibility_filter.filter_geojson_stage2(doc, "anchorage", exclusions_doc=excl)
        self.assertEqual([f["id"] for f in cleaned["features"]], ["anc-carry-keep"])
        self.assertEqual(report["rejected_count"], 2)

    def test_merge_patches_self_retires_and_preserves_release(self):
        base = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "id": "anc-base",
                    "geometry": {"type": "Point", "coordinates": [3.0, 39.5]},
                    "properties": {"id": "anc-base", "lon": 3.0, "lat": 39.5, "name": "Base"},
                }
            ],
        }
        adds = [
            {
                "type": "Feature",
                "id": "anc-dup",
                "geometry": {"type": "Point", "coordinates": [3.0004, 39.5004]},
                "properties": {"id": "anc-dup", "lon": 3.0004, "lat": 39.5004, "source_release": "open-anchorages/v1.0.0", "patch_kind": "cross_release_carryover"},
            },
            {
                "type": "Feature",
                "id": "anc-keep",
                "geometry": {"type": "Point", "coordinates": [3.15, 39.65]},
                "properties": {"id": "anc-keep", "lon": 3.15, "lat": 39.65, "source_release": "open-anchorages/v1.1.0", "patch_kind": "cross_release_carryover"},
            },
        ]
        merged, stats = merge_patches.merge_patches(base, adds, min_dist_m=400.0)
        self.assertEqual(stats["added"], 1)
        self.assertEqual(stats["retired_already_discovered"], 1)
        self.assertEqual(stats["by_release"], {"open-anchorages/v1.1.0": 1})
        self.assertEqual(len(merged["features"]), 2)

    def test_coral_reef_partial_wave_attenuation(self):
        land = np.full((1, 36), 41, dtype=np.int16)
        reef = np.full((1, 36), 41, dtype=np.int16)
        reef[0, :18] = 6
        eff = coast.apply_reef_wave_attenuation(land, reef, attenuation=0.70)
        self.assertEqual(int(eff[0, 0]), 16)
        self.assertEqual(int(eff[0, 18]), 41)

    def test_inputs_tags_populates_kind(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "osm_t1.json"
            p.write_text(json.dumps({
                "elements": [
                    {"type": "node", "id": 1, "lat": 39.5, "lon": 3.0, "tags": {"natural": "bay", "name": "Cala Test"}},
                    {"type": "node", "id": 2, "lat": 39.6, "lon": 3.1, "tags": {"natural": "beach", "name": "Playa Test"}},
                ]
            }))
            rows = list(inputs.tags({"osm_t1.json": (p, {"source": "OpenStreetMap"})}, "t1"))
            self.assertEqual([r[3]["kind"] for r in rows], ["bay", "beach"])

    def test_regional_ais_hashing_emits_zero_raw_mmsi(self):
        h1 = regional_ais._hash_mmsi("219000123")
        self.assertIsInstance(h1, bytes)
        self.assertNotIn(b"219000123", h1)
        self.assertEqual(len(h1), 16)

    def test_highres_bathy_cudem_and_emodnet_helpers(self):
        bbox = fetch_highres_bathy.parse_cudem_tile_bounds("ncei19_n18x50_w064x75_2022v1.tif")
        self.assertIsNotNone(bbox)
        self.assertAlmostEqual(bbox[0], -64.75)
        self.assertAlmostEqual(bbox[3], 18.50)

    def test_tiler_seam_reconciliation_meta(self):
        f = {
            "properties": {
                "shelter_score": 0.7,
                "provenance": [{"source": "geometry", "priority": 8.5, "merge_m": 800, "families": ["A", "B"]}],
            }
        }
        prio, mm, fams = tiler._feature_rank_and_merge(f)
        self.assertEqual(prio, 8.5)
        self.assertEqual(mm, 800.0)
        self.assertEqual(fams, ("A", "B"))


if __name__ == "__main__":
    unittest.main()
