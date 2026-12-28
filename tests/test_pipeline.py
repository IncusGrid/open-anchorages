#!/usr/bin/env python3
"""Unit tests for the standalone Open Anchorages global pipeline."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio
import shapely
from rasterio.transform import from_origin

from open_anchorages import (
    bathymetry,
    coast,
    emodnet_activity,
    geomorph,
    geo_utils,
    glo30,
    inputs,
    osm_pbf_extract,
    pilots,
    pipeline,
    s2_multiband,
    s2_stream_worker,
    tiler,
    verify,
)


def _make_feat(fid, lon, lat, prio=5.0, merge_m=950.0, shelter=0.7):
    return {
        "type": "Feature",
        "id": fid,
        "geometry": {"type": "Point", "coordinates": [lon, lat]},
        "properties": {
            "id": fid,
            "lat": lat,
            "lon": lon,
            "name": "Test Cove",
            "name_source": "OpenStreetMap",
            "shelter_score": shelter,
            "sheltered_sectors": [0, 10, 20, 30],
            "provenance": [{"source": "geometry", "priority": prio, "merge_m": merge_m}],
        },
    }


class GeometryAndGeomorphTests(unittest.TestCase):
    def test_geohash_deterministic_and_unique(self):
        a = geo_utils.geohash(20.72415, 37.81243)
        b = geo_utils.geohash(20.72415, 37.81243)
        c = geo_utils.geohash(20.73415, 37.81243)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertTrue(a.startswith("anc-gh-"))
        self.assertEqual(len(a), 17)

    def test_longest_blocked_arc_wraparound(self):
        b = np.zeros((1, 36), dtype=bool)
        b[0, 33:36] = True
        b[0, 0:4] = True
        self.assertAlmostEqual(float(geomorph.longest_blocked_arc(b)[0]), 70.0)

    def test_ocean_connectivity_rejects_inland_pond(self):
        mask = np.zeros((60, 60), dtype=np.uint8)
        mask[:, 30:] = 1
        mask[28:32, 42:46] = 0  # isolated inland pond
        cells = np.array([[10, 10], [30, 44]])
        fake = SimpleNamespace(mask=mask, nav_mask=mask, cells=cells)
        conn, _, _ = geomorph.ocean_access_fields(fake)
        self.assertEqual(conn.tolist(), [True, False])

    def test_water_geodesic_suppress_preserves_opposite_sides_of_peninsula(self):
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[5:35, 20] = 1  # vertical peninsula wall
        cells = np.array([[20, 18], [20, 22], [18, 18]])
        fake = SimpleNamespace(mask=mask, cells=cells)
        props = {
            0: (9.0, [], {"merge_m": 600}),
            1: (8.0, [], {"merge_m": 600}),  # opposite side of peninsula (~300 m Euclidean, >2 km water)
            2: (7.0, [], {"merge_m": 600}),  # same side (~150 m water) -> suppressed
        }
        score = np.array([0.8, 0.8, 0.7])
        kept = pipeline.water_geodesic_suppress(fake, props, score)
        self.assertEqual([k[0] for k in kept], [0, 1])

    def test_bathy_valid_mask_handles_coarse_land_averaging(self):
        xy = np.array([[0.0, 0.0], [100.0, 0.0], [400.0, 0.0], [2000.0, 0.0]])
        depth = np.array([8.0, -2.0, -1.0, -1.0])
        fake = SimpleNamespace(
            xy_m=xy,
            depth=depth,
            chart_land=np.zeros(4, dtype=bool),
            bathy={"source": "GEBCO"},
        )
        val, res = bathymetry.bathy_valid_mask(fake, allow_unresolved=True)
        self.assertEqual(res.tolist(), [True, False, False, False])
        self.assertEqual(val.tolist(), [True, True, True, False])


class SatelliteAndAisTests(unittest.TestCase):
    def test_s2_multiband_boat_vs_kelp_vs_reef_vs_cloud(self):
        h, w = 64, 64
        b08 = np.full((h, w), 120, dtype=np.uint16)
        b04 = np.full((h, w), 130, dtype=np.uint16)
        scl = np.full((h, w), 6, dtype=np.uint8)
        # Neutral-white boat at (20, 20) -> detected
        b08[20, 20], b04[20, 20] = 950, 920
        # Kelp at (20, 40): high NIR, dark Red -> rejected
        b08[20, 40], b04[20, 40] = 1100, 200
        # Shallow sand shoal at (40, 20): bright Red, dark NIR -> rejected
        b08[40, 20], b04[40, 20] = 200, 1100
        # Cloud pixel at (40, 40): SCL=9 -> rejected
        b08[40, 40], b04[40, 40], scl[40, 40] = 2500, 2500, 9

        r, c, _ = s2_multiband.detect_multiband(b08, b04, scl)
        self.assertEqual(list(zip(r.tolist(), c.tolist())), [(20, 20)])

    def test_streaming_optland_v5_detects_islet_and_intertidal_flat(self):
        h, w = 100, 100
        ddeg = 0.0001
        src_tf = from_origin(20.0, 38.0, ddeg, ddeg)
        box = [20.0, 38.0 - h * ddeg, 20.0 + w * ddeg, 38.0]

        def mk_scene(date_idx):
            b08 = np.full((h, w), 120, dtype=np.uint16)
            b04 = np.full((h, w), 130, dtype=np.uint16)
            scl = np.full((h, w), 6, dtype=np.uint8)
            b08[28:33, 28:33], b04[28:33, 28:33], scl[28:33, 28:33] = 1800, 1600, 5
            if date_idx >= 1:
                b08[48:53, 48:53], b04[48:53, 48:53] = 900, 700
            b08[68:73, 28:33], b04[68:73, 28:33], scl[68:73, 28:33] = 3500, 3500, 11
            if date_idx == 0:
                b08[69:72, 69:72], b04[69:72, 69:72] = 1100, 1100
            return b08, b04, scl

        dst_tf, dst_shape = s2_stream_worker.make_optland_grid(box, res_m=15.0)
        acc = s2_stream_worker.new_optland_accumulator(dst_shape)
        for d in range(3):
            b08, b04, scl = mk_scene(d)
            s2_stream_worker.accumulate_optland_scene(b08, b04, scl, src_tf, "EPSG:4326", dst_tf, acc)
        mask_u8 = s2_stream_worker.finalize_optland_mask(acc)

        def rc_to_ll(r, c):
            return 20.0 + (c + 0.5) * ddeg, 38.0 - (r + 0.5) * ddeg

        pts = [rc_to_ll(20, 70), rc_to_ll(30, 30), rc_to_ll(50, 50), rc_to_ll(70, 30), rc_to_ll(70, 70)]
        lons, lats = [p[0] for p in pts], [p[1] for p in pts]
        with tempfile.TemporaryDirectory() as tmp:
            tif = Path(tmp) / "t_optland.tif"
            s2_stream_worker.write_optland_tif(tif, mask_u8, dst_tf)
            fl = s2_multiband.sample_optland_raster(tif, lons, lats, bit=0)
            self.assertEqual(fl.tolist(), [False, True, True, False, False])

    def test_glo30_dir_samples_local_tile(self):
        with tempfile.TemporaryDirectory() as tmp:
            tif = Path(tmp) / f"{glo30._tile_name(37, 20)}.tif"
            arr = np.zeros((10, 10), dtype=np.float32)
            arr[2, 5] = 42.0
            with rasterio.open(
                tif, "w", driver="GTiff", height=10, width=10, count=1, dtype="float32", crs="EPSG:4326", transform=from_origin(20.0, 38.0, 0.1, 0.1)
            ) as dst:
                dst.write(arr, 1)
            ll = np.array([[20.15, 37.15], [20.55, 37.75]], dtype=np.float64)
            mask, ev = glo30.land_mask({}, ll, glo30_dir=tmp, auto_fetch=False)
            self.assertEqual(mask.tolist(), [False, True])
            self.assertEqual(len(ev), 1)


class GlobalTilingAndVerifierTests(unittest.TestCase):
    def test_global_grid_exact_coverage(self):
        tiles = tiler.generate_global_tile_grid(-60.0, 80.0, 2.0)
        by_row = {}
        for t in tiles:
            by_row.setdefault(t["row"], []).append(t)
        self.assertEqual(len(by_row), 70)
        for rtiles in by_row.values():
            rtiles.sort(key=lambda x: x["core"][0])
            self.assertAlmostEqual(rtiles[0]["core"][0], -180.0, places=6)
            self.assertAlmostEqual(rtiles[-1]["core"][2], 180.0, places=6)

    def test_filter_coastal_tiles_rejects_split_solid_inland(self):
        land_squares = [shapely.box(x, y, x + 1.0, y + 1.0) for x in range(10, 14) for y in range(10, 14)]
        tiles = [
            {"id": "inland", "core": [11.0, 11.0, 13.0, 13.0]},
            {"id": "coastal", "core": [13.0, 11.0, 15.0, 13.0]},
            {"id": "ocean", "core": [20.0, 11.0, 22.0, 13.0]},
        ]
        kept = tiler.filter_coastal_tiles_from_geoms(tiles, land_squares, halo_km=5.0)
        self.assertEqual([t["id"] for t in kept], ["coastal"])

    def test_reconcile_merges_water_seam_and_antimeridian_not_peninsula(self):
        t_l = {"id": "L", "core": [20.0, 37.0, 21.0, 38.0], "is_east_edge": False, "is_north_edge": True}
        t_r = {"id": "R", "core": [21.0, 37.0, 22.0, 38.0], "is_east_edge": True, "is_north_edge": True}
        f_hi = _make_feat("pub_hi", 20.9980, 37.5000, prio=8.2, merge_m=950.0)
        f_lo = _make_feat("pub_lo", 21.0020, 37.5000, prio=6.1, merge_m=950.0)
        self.assertEqual(
            [f["id"] for f in tiler.reconcile_tiled_features([{"tile": t_l, "features": [f_hi]}, {"tile": t_r, "features": [f_lo]}], [])],
            ["pub_hi"],
        )
        peninsula = shapely.box(20.9990, 37.4800, 21.0010, 37.5200)
        self.assertEqual(
            sorted(f["id"] for f in tiler.reconcile_tiled_features([{"tile": t_l, "features": [f_hi]}, {"tile": t_r, "features": [f_lo]}], [peninsula])),
            ["pub_hi", "pub_lo"],
        )
        t_e = {"id": "E", "core": [178.0, -18.0, 180.0, -16.0], "is_east_edge": False, "is_north_edge": True}
        t_w = {"id": "W", "core": [-180.0, -18.0, -178.0, -16.0], "is_east_edge": False, "is_north_edge": True}
        am1 = _make_feat("am_hi", 179.9980, -17.0, prio=9.0, merge_m=950.0)
        am2 = _make_feat("am_lo", -179.9980, -17.0, prio=5.0, merge_m=950.0)
        self.assertEqual(
            [f["id"] for f in tiler.reconcile_tiled_features([{"tile": t_e, "features": [am1]}, {"tile": t_w, "features": [am2]}], [])],
            ["am_hi"],
        )

    def test_osm_pbf_streaming_slice_roundtrip(self):
        tiles = [{"id": "t_test", "core": [20.5, 37.5, 21.0, 38.0], "padded": [20.4, 37.4, 21.1, 38.1]}]
        features = [
            {"type": "Feature", "properties": {"@id": 101, "natural": "bay", "name": "Blue Bay"}, "geometry": {"type": "Point", "coordinates": [20.625, 37.859]}},
            {"type": "Feature", "properties": {"@id": 202, "route": "ferry"}, "geometry": {"type": "LineString", "coordinates": [[20.7, 37.7], [20.8, 37.75]]}},
            {"type": "Feature", "properties": {"@id": 303, "leisure": "marina"}, "geometry": {"type": "Point", "coordinates": [20.90, 37.78]}},
            {"type": "Feature", "properties": {"@id": 404, "tourism": "resort"}, "geometry": {"type": "Point", "coordinates": [20.85, 37.80]}},
            {"type": "Feature", "properties": {"@id": 505, "natural": "reef"}, "geometry": {"type": "Polygon", "coordinates": [[[20.65, 37.75], [20.66, 37.75], [20.66, 37.76], [20.65, 37.75]]]}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            gseq = Path(tmp) / "sample.geojsonseq"
            gseq.write_text("".join("\x1e" + json.dumps(f) + "\n" for f in features))
            out_dir = Path(tmp) / "tiles_osm"
            n_feat, n_files = osm_pbf_extract.slice_geojsonseq_to_tiles(gseq, tiles, out_dir, flush_every=2)
            self.assertEqual((n_feat, n_files), (5, 5))
            ev = {"source": "OpenStreetMap", "version": "2026-01-01", "sha256": "0" * 64}
            files = {f"{l}_t_test.json": (out_dir / "t_test" / f"{l}_t_test.json", ev) for l in ("osm", "hazards", "access", "recreation", "reefs")}
            self.assertEqual(len(list(inputs.tags(files, "t_test"))), 1)
            self.assertEqual(len(list(inputs.access(files, "t_test"))), 1)
            self.assertEqual(len(list(inputs.recreation(files, "t_test"))), 1)

    def test_verify_rejects_pii_and_validates_clean_geojson(self):
        with self.assertRaises(ValueError):
            verify.check_no_pii({"features": [{"properties": {"mmsi": 123456789}}]})
        lon, lat = 20.72415, 37.81243
        uid = geo_utils.geohash(lon, lat)
        fc = {"type": "FeatureCollection", "features": [_make_feat(uid, lon, lat)]}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "out.geojson"
            p.write_text(geo_utils.encode(fc))
            stats = verify.verify_geojson(p)
            self.assertEqual(stats["features"], 1)
            self.assertEqual(stats["direct_named"], 1)

    def test_pilots_handles_empty(self):
        self.assertEqual(pilots.load_for_tiles({}, [{"id": "t1", "padded": [0, 0, 1, 1]}]), {"t1": []})

    def test_disambiguate_local_names_adds_compass_suffixes_locally_only(self):
        feats = [
            _make_feat("anc-1", 23.068, 39.164),
            _make_feat("anc-2", 23.064, 39.152),
            _make_feat("anc-3", 23.081, 39.153),
            _make_feat("anc-far", 15.000, 44.000),
        ]
        for f in feats:
            f["properties"]["name"] = "Palaió Tríkeri"
        tiler.disambiguate_local_names(feats)
        local_names = [f["properties"]["name"] for f in feats[:3]]
        self.assertEqual(len(set(local_names)), 3)
        for nm in local_names:
            self.assertRegex(nm, r"^Palaió Tríkeri \([NESW]{1,3}\)$")
        self.assertEqual(feats[3]["properties"]["name"], "Palaió Tríkeri")

    def test_bay_key_filters_beaches_and_folds_names(self):
        self.assertEqual(
            pipeline.bay_key("osm_named_bay", (0, 0, "Cala Mitjana", {"id": "node/1", "bay": True})),
            "cala mitjana",
        )
        self.assertIsNone(
            pipeline.bay_key("osm_named_bay", (0, 0, "Playa Larga", {"id": "node/2", "bay": False}))
        )
        self.assertIsNone(
            pipeline.bay_key("gn_bay_cove", (0, 0, "Carot Bay Beach", {"id": "gn/2", "feature_code": "BCH"}))
        )

    def test_water_geodesic_suppress_narrow_bay_merge_requires_ais_or_chart(self):
        class _OpenWaterCoast:
            def __init__(self):
                self.mask = np.zeros((5, 20), dtype=np.uint8)
                self.nav_mask = self.mask
                self.cells = np.array([[2, 1], [2, 10]], dtype=np.int32)
            def visible(self, i, j): return True
            def visible_nav(self, i, j): return True

        coast = _OpenWaterCoast()
        score = np.array([0.8, 0.75], dtype=np.float32)
        bays_diff = {0: ({"bay a"}, {"bay a"}), 1: ({"bay b"}, {"bay b"})}
        bays_same = {0: ({"bay a"}, {"bay a"}), 1: ({"bay a"}, {"bay a"})}
        props_ais = {
            0: (10.0, [], {"merge_m": 1000, "families": ["B", "D"]}),
            1: (8.0, [], {"merge_m": 1000, "families": ["B", "D"]}),
        }
        props_cd = {
            0: (10.0, [], {"merge_m": 1000, "families": ["B", "D"]}),
            1: (8.0, [], {"merge_m": 1000, "families": ["C", "D"]}),
        }
        self.assertEqual([p[0] for p in pipeline.water_geodesic_suppress(coast, props_ais, score, bays_diff)], [0, 1])
        self.assertEqual([p[0] for p in pipeline.water_geodesic_suppress(coast, props_cd, score, bays_diff)], [0])
        self.assertEqual([p[0] for p in pipeline.water_geodesic_suppress(coast, props_ais, score, bays_same)], [0])


if __name__ == "__main__":
    unittest.main()
