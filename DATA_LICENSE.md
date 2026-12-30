# Data License & Attribution

- **Source code** in this repository is licensed under the **MIT License** ([LICENSE](LICENSE)).
- **Generated global maritime datasets** incorporating OpenStreetMap data are published under the **Open Database License (ODbL 1.0)** (`https://opendatacommons.org/licenses/odbl/1-0/`). Where Overture Maps Foundation Places are fused (boatyards and mooring buoy fields), those place attributes are licensed under **CDLA-Permissive-2.0**.
- **Non-navigational notice:** All outputs are informational and research datasets only. **DO NOT USE FOR NAVIGATION.**

## Open Data Sources & Licenses

Every anchorage feature embeds exact source identifiers, version tags, and SHA-256 input digests in its `provenance` array.

| Source | Role | License / Terms | Attribution |
|---|---|---|---|
| **OpenStreetMap** (`planet-latest.osm.pbf`, `land-polygons-split-4326.zip`) | Coastline polygons, bays, beaches, reefs, seamarks, hazards, marine access | ODbL 1.0 | © OpenStreetMap contributors |
| **Copernicus Sentinel-2 L2A** (via Earth Search STAC) | Multi-season 10 m B08/B04/SCL boat detection, flotilla geometry, and permanent/intertidal optical land masking | Copernicus Sentinel Data Legal Notice (open & free) | Contains modified Copernicus Sentinel data (2024–2025) |
| **Copernicus DEM GLO-30** | 30 m global surface elevation land guard | Copernicus DEM License (open & free) | Produced using Copernicus WorldDEM-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the EU and ESA |
| **GEBCO 2024 Grid** | Global 15-arcsecond bathymetry | Public Domain | GEBCO Compilation Group (2024), doi:10.5285/1c44ce99-0a0d-5f4f-e063-7086abc0ea0f |
| **NOAA CUDEM (1/9 & 1/3-arcsec Topobathy)** | High-resolution (`~37 m`) US coastal nearshore bathymetry | Public Domain | NOAA National Centers for Environmental Information (NCEI) |
| **EMODnet Bathymetry DTM 2024** (`115 m` European seas) | High-resolution European coastal depth resolution | CC BY 4.0 | EMODnet Bathymetry Consortium (European Commission) |
| **NOAA MarineCadastre AIS** | Recreational anchored vessel presence (vessel identifiers hashed in memory; zero MMSI/IMO published) | Public Domain | NOAA Office for Coastal Management / BOEM |
| **Official Open Mooring & Boatyard Registries** | QLD QPWS, NSW Maritime, Balearics Posidonia & PortsIB Zona Varada, NL Friesland Marrekrite | CC BY 4.0 / Open Government | Respective public agencies (per-feature `source_url` & `license` recorded) |
| **EMODnet Human Activities** | Multi-year 1 km European sailing/pleasure vessel dwell and route density | CC BY 4.0 | EMODnet Human Activities Portal (European Commission) |
| **Overture Maps Foundation Places** (`2026-12-16.0`) | Waterfront-corroborated boatyard, shipyard, and mooring field discovery | CDLA-Permissive-2.0 | © Overture Maps Foundation (`https://overturemaps.org`) |
| **World Bank / IMF Global Shipping Traffic Density (`0037580`)** | Global `0.005°` satellite AIS leisure vessel density (`ShipDensity_Leisure.zip`, Jan 2015–Feb 2021) | CC BY 4.0 | World Bank / IMF (`https://datacatalog.worldbank.org/search/dataset/0037580/Global-Shipping-Traffic-Density`) |
| **GeoNames** (`allCountries.zip`) | Coastal hydrographic & settlement gazetteer naming | CC BY 4.0 | GeoNames (`https://www.geonames.org`) |
| **NOAA PSL NCEP Reanalysis** (`1991-2020` monthly 10 m wind) | Global prevailing directional wind climatology | Public Domain | NOAA Physical Sciences Laboratory |
| **NOAA S-57 ENCs & Coast Pilot** | Official US charted anchorages, hazard corridors & pilot references | Public Domain | NOAA Office of Coast Survey |
| **NGA World Port Index (Pub 150)** | Global port & anchorage suitability metadata | Public Domain | National Geospatial-Intelligence Agency |
| **Kartverket Ankerplasser** | Official Norwegian public anchorage registry | NLOD 2.0 (CC BY compatible) | © Kartverket (`geonorge.no`) |

No proprietary cruising databases, closed nautical charts, personal data, or vessel identifiers (MMSI/IMO/callsigns) are used or emitted.
