#!/usr/bin/env python3
"""Unit tests for independent Marinas and Dry Docks (Boatyards) open-data discovery methodologies."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from open_anchorages import discover_boatyards as by
from open_anchorages import discover_marinas as mar
from open_anchorages import facility_common as fc


def _coast_line(lat, lon):
    return {
        "lines": [
            {
                "kind": "coastline",
                "pts": [[lat - 0.01, lon - 0.01], [lat, lon], [lat + 0.01, lon + 0.01]],
            }
        ]
    }


class FacilityCommonTests(unittest.TestCase):
    def test_pick_best_name_prefers_english_and_transliterates_greek(self):
        self.assertEqual(fc.pick_best_name({"name": "Μαρίνα Ζέας", "name:en": "Zea Marina"}), "Zea Marina")
        self.assertEqual(fc.pick_best_name({"name": "Μαρίνα Ζέας"}), "Marina Zeas")
        self.assertEqual(fc.pick_best_name({"name": "Port de Sóller"}), "Port de Sóller")

    def test_element_pos_reads_bounds_and_computes_diagonal(self):
        el = {
            "type": "way",
            "id": 1,
            "bounds": {"minlat": 39.0, "minlon": 3.0, "maxlat": 39.001, "maxlon": 3.001},
            "tags": {"leisure": "marina"},
        }
        lat, lon, diag, bounds = fc.element_pos(el)
        self.assertAlmostEqual(lat, 39.0005, places=5)
        self.assertAlmostEqual(lon, 3.0005, places=5)
        self.assertGreater(diag, 100.0)
        self.assertEqual(bounds, (3.0, 39.0, 3.001, 39.001))

    def test_spatial_namer_and_name_hygiene(self):
        self.assertEqual(fc.clean_facility_name("Overmeer, jachthaven"), "Jachthaven Overmeer")
        self.assertEqual(fc.clean_facility_name("№ 6 Dry Dock"), "No. 6 Dry Dock")
        self.assertFalse(fc.is_usable_facility_name("(boat lift)"))
        self.assertFalse(fc.is_usable_facility_name("D"))
        places = {
            "elements": [
                {"type": "node", "id": 1, "lat": 39.348, "lon": 22.937, "tags": {"place": "village", "name": "Pefkakia"}},
                {"type": "node", "id": 2, "lat": 39.347, "lon": 22.938, "tags": {"natural": "beach", "name": "Pefkakia Beach"}},
                {"type": "node", "id": 3, "lat": 52.886, "lon": 5.356, "tags": {"harbour": "yes", "name": "Stavoren Binnenhaven"}},
            ]
        }
        fac = {
            "elements": [
                {"type": "node", "id": 4, "lat": 43.943, "lon": 15.444, "tags": {"leisure": "marina", "name": "Marina Kornati"}},
            ]
        }
        namer = fc.SpatialNamer(fac, places)
        nm_yard, src_y = namer.resolve(39.3475, 22.9375, "boatyard")
        self.assertEqual(nm_yard, "Pefkakia Boatyard")
        self.assertEqual(src_y, "nearby_place")
        nm_mar, _ = namer.resolve(52.8861, 5.3561, "marina")
        self.assertEqual(nm_mar, "Stavoren Binnenhaven")  # no awkward "Binnenhaven Marina"
        nm_ky, _ = namer.resolve(43.9431, 15.4441, "boatyard")
        self.assertEqual(nm_ky, "Kornati Boatyard")  # strips leading "Marina"


class DiscoverMarinasTests(unittest.TestCase):
    def test_clusters_overlapping_marina_signals_into_single_waterside_pin(self):
        fac = {
            "elements": [
                {
                    "type": "way",
                    "id": 10,
                    "bounds": {"minlat": 39.0, "minlon": 3.0, "maxlat": 39.0012, "maxlon": 3.0012},
                    "tags": {"leisure": "marina", "name": "Port Soller Marina"},
                },
                {
                    "type": "node",
                    "id": 11,
                    "lat": 39.0004,
                    "lon": 3.0004,
                    "tags": {"seamark:type": "harbour", "seamark:harbour:category": "marina"},
                },
                {
                    "type": "node",
                    "id": 12,
                    "lat": 39.0010,
                    "lon": 3.0009,
                    "tags": {"amenity": "harbourmaster", "name": "Harbourmaster"},
                },
            ]
        }
        res = mar.discover_marinas_region(fac, _coast_line(39.0, 3.0), region="test")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["name"], "Port Soller Marina")
        self.assertAlmostEqual(res[0]["lat"], 39.0004, places=4)

    def test_rejects_streets_kayak_clubs_and_cargo_terminals(self):
        fac = {
            "elements": [
                {"type": "way", "id": 1, "bounds": {"minlat": 39.0, "minlon": 3.0, "maxlat": 39.001, "maxlon": 3.001},
                 "tags": {"highway": "residential", "name": "Carrer de Marina"}},
                {"type": "node", "id": 2, "lat": 39.0001, "lon": 3.0001,
                 "tags": {"club": "sailing", "sport": "kayak", "name": "City Kayak Club"}},
                {"type": "node", "id": 3, "lat": 39.0002, "lon": 3.0002,
                 "tags": {"harbour": "commercial", "seamark:type": "harbour", "seamark:harbour:category": "cargo", "name": "Container Terminal"}},
            ]
        }
        res = mar.discover_marinas_region(fac, _coast_line(39.0, 3.0), region="test")
        self.assertEqual(res, [])

    def test_enc_smcfac_and_pontons_recover_unmapped_marina(self):
        enc = {
            "features": [
                {"cell": "US5FL", "layer": "SMCFAC", "lat": 26.451, "lon": -82.031, "props": {"CATSCF": "['1']", "OBJNAM": "Sanibel Marina"}},
            ]
        }
        res = mar.discover_marinas_region({"elements": []}, _coast_line(26.451, -82.031), region="fl", enc_doc=enc)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["name"], "Sanibel Marina")

    def test_breakwater_plus_entrance_light_and_piers_detects_town_harbour(self):
        fac = {
            "elements": [
                {
                    "type": "way",
                    "id": 501,
                    "bounds": {"minlat": 38.9482, "minlon": 23.0850, "maxlat": 38.9492, "maxlon": 23.0862},
                    "tags": {"man_made": "breakwater", "area": "yes"},
                },
                {
                    "type": "way",
                    "id": 502,
                    "bounds": {"minlat": 38.9485, "minlon": 23.0860, "maxlat": 38.9490, "maxlon": 23.0868},
                    "tags": {"man_made": "pier", "area": "yes"},
                },
                {
                    "type": "node",
                    "id": 503,
                    "lat": 38.9482,
                    "lon": 23.0853,
                    "tags": {
                        "seamark:type": "light_minor",
                        "seamark:light:colour": "red",
                        "seamark:name": "Skala Oreon",
                    },
                },
            ]
        }
        res = mar.discover_marinas_region(fac, _coast_line(38.9487, 23.0860), region="gr")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["name"], "Skala Oreon")
        self.assertIn("breakwater_harbour_basin", res[0]["signals"])
        self.assertIn("harbour_entrance_light", res[0]["signals"])

    def test_breakwater_concrete_basin_uses_harbour_suffix_fallback(self):
        fac = {
            "elements": [
                {
                    "type": "way",
                    "id": 601,
                    "bounds": {"minlat": 38.9388, "minlon": 23.0672, "maxlat": 38.9395, "maxlon": 23.0680},
                    "tags": {"man_made": "breakwater", "area": "yes"},
                },
                {
                    "type": "way",
                    "id": 602,
                    "bounds": {"minlat": 38.9389, "minlon": 23.0678, "maxlat": 38.9396, "maxlon": 23.0686},
                    "tags": {"man_made": "pier", "area": "yes"},
                },
                {
                    "type": "way",
                    "id": 603,
                    "bounds": {"minlat": 38.9387, "minlon": 23.0675, "maxlat": 38.9390, "maxlon": 23.0679},
                    "tags": {"man_made": "pier", "area": "yes"},
                },
            ]
        }
        places = {
            "elements": [
                {"type": "node", "id": 604, "lat": 38.9380, "lon": 23.0680, "tags": {"place": "village", "name": "Neos Pyrgos"}},
            ]
        }
        res = mar.discover_marinas_region(fac, _coast_line(38.9390, 23.0678), region="gr", places_doc=places)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["name"], "Neos Pyrgos Harbour")

    def test_rejects_beach_groynes_rock_riprap_and_naval_dolphin_breakwaters(self):
        fac = {
            "elements": [
                # Lone beach-erosion breakwater (no piers, no entrance light)
                {
                    "type": "way",
                    "id": 701,
                    "bounds": {"minlat": 39.000, "minlon": 3.000, "maxlat": 39.001, "maxlon": 3.001},
                    "tags": {"man_made": "breakwater"},
                },
                # Rock riprap breakwater with two wooden residential piers
                {
                    "type": "way",
                    "id": 702,
                    "bounds": {"minlat": 39.020, "minlon": 3.020, "maxlat": 39.021, "maxlon": 3.021},
                    "tags": {"man_made": "breakwater", "material": "rock"},
                },
                {
                    "type": "way",
                    "id": 703,
                    "bounds": {"minlat": 39.0202, "minlon": 3.0202, "maxlat": 39.0206, "maxlon": 3.0206},
                    "tags": {"man_made": "pier", "area": "yes"},
                },
                {
                    "type": "way",
                    "id": 704,
                    "bounds": {"minlat": 39.0203, "minlon": 3.0203, "maxlat": 39.0207, "maxlon": 3.0207},
                    "tags": {"man_made": "pier", "area": "yes"},
                },
                # Naval base breakwater + light + piers (must be rejected by naval operator)
                {
                    "type": "way",
                    "id": 705,
                    "bounds": {"minlat": 39.040, "minlon": 3.040, "maxlat": 39.041, "maxlon": 3.041},
                    "tags": {"man_made": "breakwater", "area": "yes"},
                },
                {
                    "type": "way",
                    "id": 706,
                    "bounds": {"minlat": 39.0402, "minlon": 3.0402, "maxlat": 39.0407, "maxlon": 3.0407},
                    "tags": {"man_made": "pier", "area": "yes"},
                },
                {
                    "type": "node",
                    "id": 707,
                    "lat": 39.0403,
                    "lon": 3.0403,
                    "tags": {"seamark:type": "light_minor", "seamark:light:colour": "green", "seamark:name": "Naval Pier"},
                },
                {
                    "type": "node",
                    "id": 708,
                    "lat": 39.0405,
                    "lon": 3.0405,
                    "tags": {"seamark:type": "berth", "operator": "Royal Navy"},
                },
            ]
        }
        coast = {
            "lines": [
                {"kind": "coastline", "pts": [[38.99, 2.99], [39.00, 3.00], [39.02, 3.02], [39.04, 3.04], [39.05, 3.05]]}
            ]
        }
        res = mar.discover_marinas_region(fac, coast, region="test")
        self.assertEqual(res, [])

    def test_marina_entrance_light_info_detects_methana_style_harbour(self):
        fac = {
            "elements": [
                {
                    "type": "node",
                    "id": 801,
                    "lat": 37.575,
                    "lon": 23.392,
                    "tags": {
                        "seamark:type": "light_minor",
                        "seamark:light:colour": "green",
                        "seamark:name": "Methana",
                        "seamark:information": "Q.G. 7m 3M and Q.R. 7m 3M mark marina entrance.",
                    },
                }
            ]
        }
        res = mar.discover_marinas_region(fac, _coast_line(37.575, 23.392), region="gr")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["name"], "Methana")


class DiscoverBoatyardsTests(unittest.TestCase):
    def test_detects_boatyard_with_travel_lift_and_hardstand(self):
        fac = {
            "elements": [
                {
                    "type": "way",
                    "id": 100,
                    "bounds": {"minlat": 44.044, "minlon": 15.203, "maxlat": 44.045, "maxlon": 15.204},
                    "tags": {"waterway": "boatyard", "name": "Nauta Lamjana Yard"},
                },
                {
                    "type": "node",
                    "id": 101,
                    "lat": 44.0443,
                    "lon": 15.2032,
                    "tags": {"man_made": "crane", "crane:type": "travel_lift", "name": "crane"},
                },
            ]
        }
        res = by.discover_boatyards_region(fac, _coast_line(44.044, 15.203), region="hr")
        self.assertEqual(len(res), 1)
        # Must prefer the actual yard name over generic "crane"
        self.assertEqual(res[0]["name"], "Nauta Lamjana Yard")
        self.assertIn("crane_travel_lift", res[0]["signals"])

    def test_rejects_public_trailer_ramp_and_inland_boat_factory(self):
        fac = {
            "elements": [
                {"type": "node", "id": 1, "lat": 39.0001, "lon": 3.0001, "tags": {"leisure": "slipway", "name": "Public Boat Ramp"}},
                {"type": "node", "id": 2, "lat": 39.08, "lon": 3.08, "tags": {"waterway": "boatyard", "name": "Inland Factory Yard"}},
                {"type": "node", "id": 3, "lat": 39.0002, "lon": 3.0002, "tags": {"leisure": "marina", "name": "Ordinary Yacht Marina"}},
                {"type": "way", "id": 4, "bounds": {"minlat": 39.0, "minlon": 3.0, "maxlat": 39.001, "maxlon": 3.001},
                 "tags": {"waterway": "stream", "name": "Shipyard Creek"}},
                {"type": "node", "id": 5, "lat": 39.0003, "lon": 3.0003,
                 "tags": {"man_made": "crane", "historic": "industrial", "name": "Stadskraan"}},
            ]
        }
        res = by.discover_boatyards_region(fac, _coast_line(39.0, 3.0), region="test")
        self.assertEqual(res, [])


class GlobalFacilitiesTests(unittest.TestCase):
    def test_disambiguate_names_is_local_only(self):
        recs = [
            {"lat": 41.49, "lon": -71.31, "name": "Newport Marina", "name_source": "nearby_place"},
            {"lat": -33.65, "lon": 151.31, "name": "Newport Marina", "name_source": "nearby_place"},
            {"lat": 39.000, "lon": 3.000, "name": "Cala Marina", "name_source": "nearby_place"},
            {"lat": 39.010, "lon": 3.000, "name": "Cala Marina", "name_source": "nearby_place"},
        ]
        fc.disambiguate_names(recs)
        # Opposite sides of globe must NOT get (North)/(South)
        self.assertEqual(recs[0]["name"], "Newport Marina")
        self.assertEqual(recs[1]["name"], "Newport Marina")
        # Nearby pair within 5 km MUST be disambiguated
        self.assertIn("(South)", recs[2]["name"])
        self.assertIn("(North)", recs[3]["name"])

    def test_pbf_facility_element_preserves_bounds_and_area_flag(self):
        import shapely
        from open_anchorages import global_facilities as gf
        poly = shapely.box(23.085, 38.948, 23.086, 38.949)
        el = gf._to_facility_element(548331175, "way", {"man_made": "breakwater"}, poly)
        self.assertEqual(el["type"], "way")
        self.assertEqual(el["tags"]["area"], "yes")
        lat, lon, diag, _ = fc.element_pos(el)
        self.assertAlmostEqual(lat, 38.9485, places=4)
        self.assertGreater(diag, 120.0)

    def test_global_cross_tile_deduplication(self):
        from open_anchorages import global_facilities as gf
        recs = [
            {"lat": 38.9485, "lon": 23.0865, "name": "Skala Oreon", "name_source": "direct", "score": 4.4, "signals": ["a"]},
            {"lat": 38.9486, "lon": 23.0866, "name": "Orei Harbour", "name_source": "nearby_place", "score": 3.8, "signals": ["b"]},
            {"lat": 37.5782, "lon": 23.3889, "name": "Methana", "name_source": "direct", "score": 4.4, "signals": ["a"]},
        ]
        out = gf.deduplicate_global_records(recs)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["name"], "Skala Oreon")
        self.assertEqual(out[0]["signals"], ["a", "b"])


class BoatyardOvertureFusionTests(unittest.TestCase):
    def test_recovers_koupetori_overture_shipyard_and_rejects_false_lexical_matches(self):
        coast = _coast_line(37.9616, 23.4763)
        fac = {
            "elements": [
                # False lexical substring matches must be rejected
                {
                    "type": "way",
                    "id": 901,
                    "bounds": {"minlat": 37.9615, "minlon": 23.4762, "maxlat": 37.9618, "maxlon": 23.4765},
                    "tags": {"landuse": "industrial", "name": "Charlotte County Public Schools Murdock Transportation Facility"},
                },
                # Generic unnamed naval drydock without corroboration must be rejected
                {
                    "type": "way",
                    "id": 902,
                    "bounds": {"minlat": 37.9615, "minlon": 23.4820, "maxlat": 37.9618, "maxlon": 23.4824},
                    "tags": {"dock": "drydock"},
                },
            ]
        }
        overture = {
            "features": [
                # Real unmapped coastal yard on Salamina
                {
                    "id": "ov-koupetori",
                    "name": "Koupetoris Shipyard",
                    "name_en": "",
                    "basic_category": "",
                    "category": "",
                    "confidence": 0.746,
                    "lat": 37.96165,
                    "lon": 23.47629,
                },
                # Theater & gym with Dutch "werf" / "scheepswerf" must be rejected
                {
                    "id": "ov-theater",
                    "name": "Het Werftheater",
                    "basic_category": "arts_and_entertainment",
                    "category": "theater",
                    "confidence": 0.92,
                    "lat": 37.9616,
                    "lon": 23.4790,
                },
                {
                    "id": "ov-gym",
                    "name": "Health Centre Scheepswerf",
                    "basic_category": "sport_or_fitness_facility",
                    "category": "gym",
                    "confidence": 0.90,
                    "lat": 37.9616,
                    "lon": 23.4800,
                },
            ]
        }
        res = by.discover_boatyards_region(fac, coast, region="gr", overture_doc=overture)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["name"], "Koupetoris Shipyard")
        self.assertIn("overture_boatyard", res[0]["signals"])

    def test_poros_marine_waterfront_industrial_workshop_corroborated_by_pier(self):
        coast = _coast_line(37.4883, 23.4685)
        fac = {
            "elements": [
                {"type": "way", "id": 910, "bounds": {"minlat": 37.4881, "minlon": 23.4683, "maxlat": 37.4885, "maxlon": 23.4687},
                 "tags": {"building": "industrial", "shop": "boat", "name": "Poros Marine"}},
                {"type": "node", "id": 911, "lat": 37.4883, "lon": 23.4685, "tags": {"man_made": "pier"}},
            ]
        }
        res = by.discover_boatyards_region(fac, coast, region="gr")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["name"], "Poros Marine")
        self.assertIn("workshop_pier_corrob", res[0]["signals"])

    def test_large_waterfront_boatyard_polygon_uses_edge_coast_distance(self):
        # Mimics Aktio Marina (656 m) & Ionion Marina (744 m): waterfront edge touches coast at lon=20.7640,
        # while the polygon centroid sits ~200 m inland at lon=20.7665.
        coast = {"lines": [{"kind": "coastline", "pts": [[38.944, 20.7638], [38.954, 20.7638]]}]}
        fac = {
            "elements": [
                {
                    "type": "way",
                    "id": 1279732514,
                    "bounds": {"minlat": 38.9460, "minlon": 20.7639, "maxlat": 38.9505, "maxlon": 20.7689},
                    "tags": {"waterway": "boatyard", "name": "Ionion Marina", "capacity": "700"},
                },
                # Small inland shed (25 m) 220 m from coast must still be rejected!
                {
                    "type": "way",
                    "id": 999999,
                    "bounds": {"minlat": 38.9480, "minlon": 20.7664, "maxlat": 38.9482, "maxlon": 20.7666},
                    "tags": {"waterway": "boatyard"},
                },
            ]
        }
        res = by.discover_boatyards_region(fac, coast, region="gr")
        self.assertEqual([r["name"] for r in res], ["Ionion Marina"])
        self.assertLess(res[0]["coast_dist_m"], 50.0)

    def test_harbour_basin_water_enables_dredged_basin_boatyard(self):
        from open_anchorages import global_facilities as gf
        # Outer ocean coast 550 m away + dredged harbour basin right next to Sopromar travel-lift yard
        base_coast = {"bbox": [-8.70, 37.09, -8.65, 37.12], "lines": [{"kind": "coastline", "pts": [[37.101, -8.675], [37.101, -8.665]]}]}
        fac = {
            "elements": [
                {
                    "type": "way",
                    "id": 1,
                    "bounds": {"minlat": 37.1050, "minlon": -8.6740, "maxlat": 37.1075, "maxlon": -8.6700},
                    "tags": {"natural": "water", "water": "harbour", "harbour": "yes"},
                },
                {
                    "type": "way",
                    "id": 2,
                    "bounds": {"minlat": 37.1060, "minlon": -8.6725, "maxlat": 37.1080, "maxlon": -8.6705},
                    "tags": {"industrial": "shipyard", "name": "Sopromar - Centro Náutico de Lagos"},
                },
                {
                    "type": "node",
                    "id": 3,
                    "lat": 37.1068,
                    "lon": -8.6718,
                    "tags": {"man_made": "crane", "crane:type": "travel_lift"},
                },
            ]
        }
        basins = gf._extract_harbour_basin_lines(fac, base_coast)
        self.assertEqual(len(basins), 1)
        coast_aug = {"bbox": base_coast["bbox"], "lines": base_coast["lines"] + basins}
        res = by.discover_boatyards_region(fac, coast_aug, region="pt")
        self.assertEqual(len(res), 1)
        self.assertIn("Sopromar", res[0]["name"])


class DiscoverMooringsTests(unittest.TestCase):
    def test_clusters_buoys_and_rejects_private_commercial_naval_canal_and_marina(self):
        from open_anchorages import discover_moorings as dm

        coast = _coast_line(43.6350, 15.6870)
        places = {
            "elements": [
                {"type": "node", "id": 1, "lat": 43.6355, "lon": 15.6875, "tags": {"natural": "bay", "name": "Stupica Vela"}},
            ]
        }
        fac = {
            "elements": [
                # Real marina with piers (buoys inside must be suppressed)
                {"type": "way", "id": 10, "bounds": {"minlat": 43.6345, "minlon": 15.6950, "maxlat": 43.6355, "maxlon": 15.6965},
                 "tags": {"leisure": "marina", "name": "D-Marin"}},
                {"type": "node", "id": 11, "lat": 43.6350, "lon": 15.6955, "tags": {"man_made": "pier"}},
            ]
        }
        moor_osm = {
            "elements": [
                # 3 legitimate bay mooring buoys -> must cluster into ONE pin
                {"type": "node", "id": 101, "lat": 43.6350, "lon": 15.6870, "tags": {"seamark:type": "mooring", "seamark:mooring:category": "buoy"}},
                {"type": "node", "id": 102, "lat": 43.6352, "lon": 15.6873, "tags": {"seamark:type": "mooring", "seamark:mooring:category": "buoy"}},
                {"type": "node", "id": 103, "lat": 43.6354, "lon": 15.6871, "tags": {"seamark:type": "mooring", "seamark:mooring:category": "buoy"}},
                # Must be rejected: dolphin, post, private, lighted, naval barrel, inside marina
                {"type": "node", "id": 104, "lat": 43.6350, "lon": 15.6900, "tags": {"seamark:type": "mooring", "seamark:mooring:category": "dolphin"}},
                {"type": "node", "id": 105, "lat": 43.6350, "lon": 15.6910, "tags": {"seamark:type": "mooring", "seamark:mooring:category": "buoy", "access": "private"}},
                {"type": "node", "id": 106, "lat": 43.6350, "lon": 15.6920, "tags": {"seamark:type": "mooring", "seamark:mooring:category": "buoy", "seamark:light:character": "Fl"}},
                {"type": "node", "id": 107, "lat": 43.6350, "lon": 15.6930, "tags": {"seamark:type": "mooring", "seamark:mooring:category": "buoy", "seamark:mooring:shape": "barrel"}},
                {"type": "node", "id": 108, "lat": 43.6350, "lon": 15.6956, "tags": {"seamark:type": "mooring", "seamark:mooring:category": "buoy"}},
            ]
        }
        enc_moor = {
            "features": [
                # ENC STATUS=8 (Private) & scientific monitor must be rejected
                {"cell": "US5", "layer": "MORFAC", "lat": 43.6351, "lon": 15.6990, "props": {"CATMOR": "7", "STATUS": "['8']", "OBJNAM": "Private Contractor Buoy"}},
                {"cell": "US5", "layer": "MORFAC", "lat": 43.6351, "lon": 15.7010, "props": {"CATMOR": "7", "INFORM": "water quality monitor sensor"}},
            ]
        }
        res = dm.discover_moorings_region(moor_osm, coast, fac_doc=fac, places_doc=places, enc_moor_doc=enc_moor, region="hr")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["name"], "Stupica Vela Moorings")
        self.assertEqual(res[0]["buoy_count"], 3)

    def test_splits_over_chained_buoy_corridor_into_separate_fields(self):
        from open_anchorages import discover_moorings as dm
        # 12 buoys spaced 100 m apart along a 1.1 km creek (must split, not chain into 1 giant pin!)
        coast = {"lines": [{"kind": "coastline", "pts": [[38.970, -76.505], [38.970, -76.475]]}]}
        moor_osm = {
            "elements": [
                {
                    "type": "node",
                    "id": 200 + i,
                    "lat": 38.9702,
                    "lon": -76.500 + i * 0.0011,
                    "tags": {"seamark:type": "mooring", "seamark:mooring:category": "buoy", "name": "Annapolis Moorings"},
                }
                for i in range(12)
            ]
        }
        res = dm.discover_moorings_region(moor_osm, coast, region="us")
        self.assertGreaterEqual(len(res), 2)


class GlobalFacilityRegressionTests(unittest.TestCase):
    def test_split_land_polygons_internal_seam_is_dissolved_by_unary_union(self):
        import tempfile
        import numpy as np
        import pyogrio
        import shapely
        from open_anchorages import global_facilities as gf

        # Mimic OSM land-polygons-split-4326: two adjacent 1°x1° land tiles meeting at lon=10.0.
        # An inland point at (40.5, 10.0) sits right on the split seam and must NOT get coast_dist=0!
        with tempfile.TemporaryDirectory() as td:
            shp_path = Path(td) / "land_polygons.shp"
            p1 = shapely.Polygon([(9.0, 40.0), (10.0, 40.0), (10.0, 41.0), (9.0, 41.0), (9.0, 40.0)])
            p2 = shapely.Polygon([(10.0, 40.0), (11.0, 40.0), (11.0, 41.0), (10.0, 41.0), (10.0, 40.0)])
            geoms = shapely.to_wkb(np.array([p1, p2], dtype=object))
            pyogrio.raw.write(
                shp_path,
                geoms,
                field_data=[np.array([1, 2], dtype=np.int32)],
                fields=["FID"],
                geometry_type="Polygon",
                crs="EPSG:4326",
            )

            coast = gf._coast_from_land_shp(shp_path, [9.2, 40.2, 10.8, 40.8], [])
            # All outer polygon edges are outside [9.2..10.8, 40.2..40.8] +/- 0.05;
            # the internal seam at lon=10.0 must be dissolved away completely.
            self.assertEqual(coast["lines"], [])

    def test_generic_repair_yes_non_maritime_shop_rejected_while_boat_repair_accepted(self):
        coast = _coast_line(37.9600, 23.4800)
        fac = {
            "elements": [
                {"type": "node", "id": 1, "lat": 37.9590, "lon": 23.4790,
                 "tags": {"shop": "bicycle", "repair": "yes", "name": "City Bike Repair"}},
                {"type": "node", "id": 2, "lat": 37.9600, "lon": 23.4800,
                 "tags": {"shop": "tyres", "repair": "yes", "name": "Gomería Don Pillo"}},
                {"type": "node", "id": 3, "lat": 37.9615, "lon": 23.4815,
                 "tags": {"repair": "yes", "name": "Tech Repair"}},
                {"type": "node", "id": 4, "lat": 37.9635, "lon": 23.4835,
                 "tags": {"boat:repair": "yes", "name": "Aegean Hull Repair"}},
            ]
        }
        res = by.discover_boatyards_region(fac, coast, region="gr")
        self.assertEqual([r["name"] for r in res], ["Aegean Hull Repair"])

    def test_pier_with_highway_footway_preserved_by_pbf_classifier(self):
        from open_anchorages import global_facilities as gf

        self.assertIn("fac", gf._classify_feature({"man_made": "pier", "highway": "footway"}, "LineString"))
        self.assertEqual(gf._classify_feature({"highway": "footway", "name": "Coastal Path"}, "LineString"), [])
        self.assertEqual(gf._classify_feature({"repair": "yes", "shop": "car_repair"}, "Point"), [])
        self.assertIn("fac", gf._classify_feature({"repair": "boat"}, "Point"))
        self.assertIn("fac", gf._classify_feature({"dock": "wet_dock", "name": "Arbroath Marina"}, "Polygon"))
        self.assertIn("water", gf._classify_feature({"natural": "water", "water": "river"}, "Polygon"))

    def test_uk_island_ferry_coastguard_wet_dock_and_overture_marinas_recovered(self):
        # 1. Coastguard + island ferry + breakwater + 2 floating pontoons (Ballycastle / Rathlin pattern)
        coast = _coast_line(55.2065, -6.2392)
        fac = {
            "elements": [
                {"type": "way", "id": 1, "bounds": {"minlat": 55.2060, "minlon": -6.2400, "maxlat": 55.2070, "maxlon": -6.2388},
                 "tags": {"man_made": "breakwater"}},
                {"type": "way", "id": 2, "bounds": {"minlat": 55.2063, "minlon": -6.2395, "maxlat": 55.2066, "maxlon": -6.2391},
                 "tags": {"man_made": "pier", "floating": "yes"}},
                {"type": "way", "id": 3, "bounds": {"minlat": 55.2064, "minlon": -6.2394, "maxlat": 55.2067, "maxlon": -6.2390},
                 "tags": {"man_made": "pier", "floating": "yes"}},
                {"type": "node", "id": 4, "lat": 55.2066, "lon": -6.2392,
                 "tags": {"seamark:type": "rescue_station", "name": "HM Coastguard Search and Rescue"}},
                {"type": "node", "id": 5, "lat": 55.2065, "lon": -6.2391,
                 "tags": {"amenity": "ferry_terminal", "name": "Rathlin Island Ferry"}},
                {"type": "node", "id": 6, "lat": 55.2065, "lon": -6.2390,
                 "tags": {"amenity": "ferry_terminal", "name": "Rathlin Island Ferry Booking Office"}},
            ]
        }
        res = mar.discover_marinas_region(fac, coast, region="uk")
        self.assertEqual(len(res), 1)

        # 2. Wet dock + Overture corroboration (rejects RNLI lifeboat station, accepts real marina)
        coast2 = _coast_line(56.5560, -2.5838)
        fac2 = {
            "elements": [
                {"type": "way", "id": 10, "bounds": {"minlat": 56.5556, "minlon": -2.5844, "maxlat": 56.5564, "maxlon": -2.5832},
                 "tags": {"dock": "wet_dock", "name": "Arbroath Marina", "natural": "water"}},
                {"type": "way", "id": 11, "bounds": {"minlat": 56.5558, "minlon": -2.5840, "maxlat": 56.5560, "maxlon": -2.5836},
                 "tags": {"man_made": "pier", "floating": "yes"}},
                {"type": "way", "id": 12, "bounds": {"minlat": 56.5559, "minlon": -2.5841, "maxlat": 56.5561, "maxlon": -2.5837},
                 "tags": {"landuse": "industrial", "name": "Mackay Boat Builders"}},
            ]
        }
        ov2 = {
            "features": [
                {"id": "rnli", "name": "RNLI Arbroath Lifeboat Station", "basic_category": "marina", "category": "marina",
                 "confidence": 0.98, "lat": 56.5560, "lon": -2.5838},
            ]
        }
        res2 = mar.discover_marinas_region(fac2, coast2, region="uk", overture_doc=ov2)
        self.assertEqual([r["name"] for r in res2], ["Arbroath Marina"])

    def test_french_mouillage_routed_to_moorings_not_marinas(self):
        from open_anchorages import discover_moorings as dm

        coast = _coast_line(48.2931, -4.4574)
        fac = {
            "elements": [
                {"type": "way", "id": 50, "bounds": {"minlat": 48.2928, "minlon": -4.4578, "maxlat": 48.2935, "maxlon": -4.4570},
                 "tags": {"leisure": "marina", "name": "Mouillage de Lanvéoc"}},
            ]
        }
        self.assertEqual(mar.discover_marinas_region(fac, coast, region="fr"), [])
        mres = dm.discover_moorings_region(fac, coast, fac_doc=fac, region="fr")
        self.assertEqual([r["name"] for r in mres], ["Mouillage de Lanvéoc"])

    def test_s57_enc_codes_mill_creek_boatyard_and_empty_coast_distance(self):
        # 1. Official IHO S-57 codes: CATHAF=9 shipyard (NOT 11 bulk), CATSCF=3/5 (NOT 31 picnic / 33 guard);
        #    for marinas CATSCF=1/2 (NOT 26 sewage pump-out).
        coast = _coast_line(38.970, -76.480)
        enc = {
            "features": [
                {"layer": "HRBFAC", "lat": 38.970, "lon": -76.480, "props": {"CATHAF": "['11']", "OBJNAM": "Coal Bulk Terminal"}},
                {"layer": "HRBFAC", "lat": 38.971, "lon": -76.479, "props": {"CATHAF": "['9']", "OBJNAM": "Severn Shipyard"}},
                {"layer": "SMCFAC", "lat": 38.972, "lon": -76.478, "props": {"CATSCF": "['31']", "OBJNAM": "Shore Picnic Area"}},
                {"layer": "SMCFAC", "lat": 38.973, "lon": -76.477, "props": {"CATSCF": "['26']", "OBJNAM": "Pump-out Station"}},
            ]
        }
        by_res = by.discover_boatyards_region({"elements": []}, coast, region="us", enc_doc=enc)
        self.assertEqual([r["name"] for r in by_res], ["Severn Shipyard"])
        mar_res = mar.discover_marinas_region({"elements": []}, coast, region="us", enc_doc=enc)
        self.assertEqual(mar_res, [])

        # 2. Explicit boatyard with "Creek" in name ("Mill Creek Boatyard") is preserved!
        fac = {
            "elements": [
                {"type": "way", "id": 88, "bounds": {"minlat": 38.9698, "minlon": -76.4802, "maxlat": 38.9702, "maxlon": -76.4798},
                 "tags": {"waterway": "boatyard", "name": "Mill Creek Boatyard"}},
            ]
        }
        by_mc = by.discover_boatyards_region(fac, coast, region="us")
        self.assertEqual([r["name"] for r in by_mc], ["Mill Creek Boatyard"])

        # 3. Empty coast_doc {"lines": []} must report far from coast (1e9), not 0.0 m;
        #    and empty record name gets name_source="fallback" in to_feature_collection.
        cp_empty = fc.CoastProximity({"bbox": [0, 0, 1, 1], "lines": []})
        self.assertGreater(cp_empty.dist_m(0.5, 0.5), 1e6)
        self.assertGreater(cp_empty.bbox_dist_m((0.4, 0.4, 0.6, 0.6)), 1e6)
        fcol = fc.to_feature_collection([{"lat": 0.5, "lon": 0.5, "name": "", "score": 4.0, "signals": ["a"]}], "marina")
        self.assertEqual(fcol["features"][0]["properties"]["name_source"], "fallback")

    def test_marina_chaining_split_compact_pier_basin_and_edge_coast_distance(self):
        # 1. Single-linkage chaining between two distinct named marinas 240 m apart bridged by a pier cluster
        #    must preserve BOTH distinct marinas instead of collapsing them into one pin!
        coast = {
            "lines": [{"kind": "coastline", "pts": [[50.858, -1.312], [50.865, -1.312]]}]
        }
        fac = {
            "elements": [
                {"type": "way", "id": 1, "bounds": {"minlat": 50.8600, "minlon": -1.3125, "maxlat": 50.8608, "maxlon": -1.3118},
                 "tags": {"leisure": "marina", "name": "Port Hamble Marina"}},
                # Bridge pier cluster sitting halfway between the two marinas (~120 m from each)
                {"type": "way", "id": 2, "bounds": {"minlat": 50.8614, "minlon": -1.3124, "maxlat": 50.8618, "maxlon": -1.3120},
                 "tags": {"man_made": "pier", "floating": "yes"}},
                {"type": "way", "id": 3, "bounds": {"minlat": 50.8615, "minlon": -1.3124, "maxlat": 50.8619, "maxlon": -1.3120},
                 "tags": {"man_made": "pier", "floating": "yes"}},
                {"type": "way", "id": 4, "bounds": {"minlat": 50.8623, "minlon": -1.3125, "maxlat": 50.8631, "maxlon": -1.3118},
                 "tags": {"leisure": "marina", "name": "Mercury Yacht Harbour"}},
            ]
        }
        res = mar.discover_marinas_region(fac, coast, region="uk")
        self.assertEqual(sorted(r["name"] for r in res), ["Mercury Yacht Harbour", "Port Hamble Marina"])

        # 2. Compact 14-pier marina basin without floating=yes tags (e.g. Scrub Island / Leverick Bay)
        #    must fire as pier_basin_dense!
        coast_bvi = _coast_line(18.4665, -64.5241)
        pier_els = [
            {
                "type": "way",
                "id": 100 + k,
                "bounds": {
                    "minlat": 18.4660 + k * 0.00010,
                    "minlon": -64.5245,
                    "maxlat": 18.46605 + k * 0.00010,
                    "maxlon": -64.5241,
                },
                "tags": {"man_made": "pier"},
            }
            for k in range(14)
        ]
        res_bvi = mar.discover_marinas_region({"elements": pier_els}, coast_bvi, region="bvi")
        self.assertEqual(len(res_bvi), 1)
        self.assertIn("pier_basin_dense", res_bvi[0]["signals"])

    def test_boatyard_commercial_landuse_and_plural_marine_services_overture(self):
        coast = _coast_line(26.8882, -82.0538)
        fac = {
            "elements": [
                {"type": "way", "id": 201, "bounds": {"minlat": 26.8880, "minlon": -82.0540, "maxlat": 26.8885, "maxlon": -82.0535},
                 "tags": {"landuse": "commercial", "name": "Riviera Boatyard"}},
                {"type": "way", "id": 202, "bounds": {"minlat": 26.8881, "minlon": -82.0539, "maxlat": 26.8883, "maxlon": -82.0537},
                 "tags": {"man_made": "pier"}},
            ]
        }
        res = by.discover_boatyards_region(fac, coast, region="fl")
        self.assertEqual([r["name"] for r in res], ["Riviera Boatyard"])

        # Plural "Marine Services" on Overture storage_facility corroborated near coast
        coast2 = _coast_line(26.8894, -82.2438)
        ov = {
            "features": [
                {"id": "jr1", "name": "J&R Marine Services", "basic_category": "storage_facility",
                 "category": "self_storage_facility", "confidence": 0.99, "lat": 26.8894, "lon": -82.2438},
            ]
        }
        res2 = by.discover_boatyards_region({"elements": []}, coast2, region="fl", overture_doc=ov)
        self.assertEqual([r["name"] for r in res2], ["J&R Marine Services"])


if __name__ == "__main__":
    unittest.main()
