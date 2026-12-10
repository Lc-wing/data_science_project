"""Non-leaky FAA UAS Sightings parser, LAANC airport linker & 240-row stratified gold benchmark."""

from __future__ import annotations

import math
import re
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from airspace_grid.config import FAA_SPLIT_QUARTERS, RANDOM_SEED
from airspace_grid.ingest.faa_sightings import quarter_sort_key

_SPACE_COMMA_DIGITS_RE = re.compile(r"(\d),\s*(\d{3})\b")
_APOSTROPHE_FT_RE = re.compile(r"\b(\d{2,5})'\s*(?:FEET|FT)?\b", re.IGNORECASE)
_COMPACT_FT_RE = re.compile(r"\b(\d{2,5})(FEET|FT)\b", re.IGNORECASE)
_BOILERPLATE_400_RE = re.compile(
    r"\bADVISE\s+OPERATIONS\s+BELOW\s+400\s*(?:FEET|FT)(?:\s+AGL)?\b",
    re.IGNORECASE,
)
_DIMENSION_FT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:-\s*)?(?:FEET|FOOT|FT)\s+(?:IN\s+)?(?:DIAMETER|WIDE|LONG|ACROSS|WINGSPAN)\b",
    re.IGNORECASE,
)

_HEADER_CITY_STATE_RE = re.compile(
    r"FAA\s+OPS:\s*([A-Z .'-]+?),\s*([A-Z .]+?)\s*/\s*UAS\b",
    re.IGNORECASE,
)

# Direct 3-char FAA ID or 4-char US ICAO code before facility type
_CODE_FACILITY_RE = re.compile(
    r"\b([A-Z0-9]{3,4})\s+(?:ATCT(?:-TRACON|/TRACON)?|TRACON|ARTCC|CERAP|APD|FCT|ATC|TOWER)\b"
)
_MOR_ALERT_RE = re.compile(r"\bMOR\s+ALERT\s+FOR\s+([A-Z0-9]{3,4})\b", re.IGNORECASE)
_BEARING_CODE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:NM\s+|MILE[S]?\s+)?"
    r"(?:N|S|E|W|NE|NW|SE|SW|NNE|NNW|SSE|SSW|ENE|ESE|WNW|WSW|NORTH|SOUTH|EAST|WEST)"
    r"\s+(?:OF\s+)?([A-Z][A-Z0-9]{2})\b"
)
_PAREN_CODE_RE = re.compile(r"\(([A-Z][A-Z0-9]{2})\)")
_APCH_TO_CODE_RE = re.compile(
    r"\b(?:APPROACH\s+TO|FINAL\s+(?:FOR\s+|RWY\s*\S+\s+)?|LANDED\s+|DEPART(?:ING|ED|URE\s+OFF\s+OF)\s+)"
    r"([A-Z][A-Z0-9]{2})\b"
)

_STOPWORD_CODES: frozenset[str] = frozenset(
    {
        "THE",
        "AND",
        "FOR",
        "FAA",
        "OPS",
        "UAS",
        "ACFT",
        "VFR",
        "IFR",
        "ILS",
        "VOR",
        "LOC",
        "RNAV",
        "RWY",
        "EST",
        "CST",
        "MST",
        "PST",
        "EDT",
        "CDT",
        "MDT",
        "PDT",
        "UTC",
        "UNKN",
        "NEW",
        "LOS",
        "LAS",
        "KEY",
        "RED",
        "OLD",
        "BIG",
        "AIR",
        "SEA",  # allowed via named/bearing if Seattle, careful before generic ATC
        "YORK",
        "CITY",
        "WEST",
        "EAST",
        "PALM",
        "SALT",
        "FORT",
        "PORT",
        "LONG",
        "CAPE",
        "LAKE",
        "BEND",
        "ROCK",
        "PARK",
        "HILL",
        "MESA",
        "RENO",
        "WACO",
        "ERIE",
        "HILO",
        "NAPA",
    }
)

# Canonical named ATC facilities in FAA UAS Sightings reports
_NAMED_FACILITY_MAP: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), code)
    for pat, code in (
        (r"\bJOHN\s+F\.?\s+KENNEDY\s+(?:INTL\s+)?(?:ATCT|TOWER|ARPT)", "JFK"),
        (r"\bKENNEDY\s+ATCT\b", "JFK"),
        (r"\bLAGUARDIA\s+ATCT\b", "LGA"),
        (r"\bNEWARK\s+ATCT\b", "EWR"),
        (r"\bTETERBORO\s+ATCT\b", "TEB"),
        (r"\bPITTSBURGH\s+(?:ATCT|TRACON)\b", "PIT"),
        (r"\bALLEGHENY\s+(?:COUNTY\s+)?ATCT\b", "AGC"),
        (r"\bO'?HARE\s+ATCT\b", "ORD"),
        (r"\bCHICAGO\s+MIDWAY\s+ATCT\b", "MDW"),
        (r"\bMIDWAY\s+ATCT\b", "MDW"),
        (r"\bCHICAGO\s+(?:ATCT|TRACON)\b", "ORD"),
        (r"\bMIAMI\s+(?:ATCT|TRACON)\b", "MIA"),
        (r"\bFORT\s+LAUDERDALE\s+(?:EXEC\w*\s+)?ATCT\b", "FLL"),
        (r"\bPALM\s+BEACH\s+(?:ATCT|TRACON)\b", "PBI"),
        (r"\bORLANDO\s+ATCT\b", "MCO"),
        (r"\bCENTRAL\s+FLORIDA\s+TRACON\b", "MCO"),
        (r"\bTAMPA\s+(?:ATCT|TRACON)\b", "TPA"),
        (r"\bATLANTA\s+(?:ATCT|TRACON)\b", "ATL"),
        (r"\bCHARLOTTE\s+(?:ATCT|TRACON)\b", "CLT"),
        (r"\bBOSTON\s+(?:ATCT|TRACON)\b", "BOS"),
        (r"\bLOGAN\s+ATCT\b", "BOS"),
        (r"\bPHILADELPHIA\s+(?:ATCT|TRACON)\b", "PHL"),
        (r"\bBALTIMORE\s+ATCT\b", "BWI"),
        (r"\bREAGAN\s+(?:NATIONAL\s+)?ATCT\b", "DCA"),
        (r"\bWASHINGTON\s+NATIONAL\s+ATCT\b", "DCA"),
        (r"\bDULLES\s+ATCT\b", "IAD"),
        (r"\bDALLAS[-/\s]+FORT\s+WORTH\s+(?:ATCT|TRACON)\b", "DFW"),
        (r"\bDALLAS\s+LOVE\s+(?:FIELD\s+)?ATCT\b", "DAL"),
        (r"\bHOUSTON\s+HOBBY\s+ATCT\b", "HOU"),
        (r"\bHOUSTON\s+(?:ATCT|TRACON)\b", "IAH"),
        (r"\bSAN\s+ANTONIO\s+(?:ATCT|TRACON)\b", "SAT"),
        (r"\bAUSTIN\s+(?:ATCT|TRACON)\b", "AUS"),
        (r"\bDENVER\s+(?:ATCT|TRACON)\b", "DEN"),
        (r"\bPHOENIX\s+(?:ATCT|TRACON)\b", "PHX"),
        (r"\bLAS\s+VEGAS\s+(?:ATCT|TRACON)\b", "LAS"),
        (r"\bLOS\s+ANGELES\s+ATCT\b", "LAX"),
        (r"\bVAN\s+NUYS\s+ATCT\b", "VNY"),
        (r"\bSANTA\s+ANA\s+ATCT\b", "SNA"),
        (r"\bJOHN\s+WAYNE\s+ATCT\b", "SNA"),
        (r"\bBURBANK\s+ATCT\b", "BUR"),
        (r"\bLONG\s+BEACH\s+ATCT\b", "LGB"),
        (r"\bTORRANCE\s+ATCT\b", "TOA"),
        (r"\bSAN\s+DIEGO\s+ATCT\b", "SAN"),
        (r"\bSAN\s+FRANCISCO\s+ATCT\b", "SFO"),
        (r"\bOAKLAND\s+ATCT\b", "OAK"),
        (r"\bSAN\s+JOSE\s+ATCT\b", "SJC"),
        (r"\bSEATTLE\s+(?:ATCT|TRACON)\b", "SEA"),
        (r"\bPORTLAND\s+(?:ATCT|TRACON)\b", "PDX"),
        (r"\bSALT\s+LAKE\s+CITY\s+ATCT\b", "SLC"),
        (r"\bMINNEAPOLIS\s+(?:ATCT|TRACON)\b", "MSP"),
        (r"\bDETROIT\s+(?:ATCT|TRACON)\b", "DTW"),
        (r"\bCLEVELAND\s+(?:ATCT|TRACON)\b", "CLE"),
        (r"\bNASHVILLE\s+(?:ATCT|TRACON)\b", "BNA"),
        (r"\bMEMPHIS\s+(?:ATCT|TRACON)\b", "MEM"),
        (r"\bHONOLULU\s+(?:ATCT|CERAP)\b", "HNL"),
    )
)

# Coordinates (lat, lon) for major airports that lack standalone APT1_FAAID in UASFM
# (e.g. KJFK Class B cells are governed under APT1_FAAID='LGA' 17.1 km away; KDAL under 'DFW')
_KNOWN_AIRPORT_COORDS: dict[str, tuple[float, float]] = {
    "JFK": (40.6413, -73.7781),
    "LGA": (40.7769, -73.8740),
    "EWR": (40.6895, -74.1745),
    "TEB": (40.8501, -74.0608),
    "HPN": (41.0670, -73.7076),
    "FRG": (40.7288, -73.4134),
    "PIT": (40.4915, -80.2329),
    "AGC": (40.3544, -79.9302),
    "BTP": (40.7766, -79.9508),
    "DAL": (32.8471, -96.8518),
    "DFW": (32.8998, -97.0403),
    "ADS": (32.9686, -96.8364),
    "DCA": (38.8512, -77.0402),
    "IAD": (38.9531, -77.4565),
    "BWI": (39.1754, -76.6684),
    "ORD": (41.9742, -87.9073),
    "MDW": (41.7868, -87.7522),
    "PWK": (42.1142, -87.9015),
    "LAX": (33.9416, -118.4085),
    "VNY": (34.2098, -118.4899),
    "BUR": (34.2007, -118.3587),
    "SMO": (34.0158, -118.4513),
    "HHR": (33.9228, -118.3352),
    "TOA": (33.8034, -118.3396),
    "LGB": (33.8177, -118.1516),
    "SNA": (33.6757, -117.8682),
    "SAN": (32.7338, -117.1933),
    "MYF": (32.8157, -117.1396),
    "SFO": (37.6213, -122.3790),
    "OAK": (37.7213, -122.2208),
    "SJC": (37.3626, -121.9290),
    "MIA": (25.7959, -80.2870),
    "FLL": (26.0726, -80.1527),
    "FXE": (26.1973, -80.1707),
    "OPF": (25.9070, -80.2784),
    "PBI": (26.6832, -80.0956),
    "MCO": (28.4312, -81.3081),
    "ORL": (28.5455, -81.3329),
    "TPA": (27.9755, -82.5332),
    "PIE": (27.9102, -82.6874),
    "ATL": (33.6407, -84.4277),
    "PDK": (33.8756, -84.3020),
    "BOS": (42.3656, -71.0096),
    "BED": (42.4700, -71.2890),
    "IAH": (29.9902, -95.3368),
    "HOU": (29.6454, -95.2789),
    "SEA": (47.4502, -122.3088),
    "BFI": (47.5300, -122.3019),
    "PHX": (33.4342, -112.0116),
    "DVT": (33.6883, -112.0826),
    "SDL": (33.6229, -111.9105),
    "LAS": (36.0840, -115.1537),
    "VGT": (36.2107, -115.1944),
    "HND": (35.9728, -115.1344),
    "DEN": (39.8561, -104.6737),
    "APA": (39.5701, -104.8493),
    "BJC": (39.9088, -105.1172),
    "CLT": (35.2140, -80.9431),
    "PHL": (39.8744, -75.2424),
    "DTW": (42.2162, -83.3554),
    "MSP": (44.8848, -93.2223),
    "SLC": (40.7899, -111.9791),
    "BNA": (36.1263, -86.6774),
    "PDX": (45.5898, -122.5951),
    "SAT": (29.5337, -98.4698),
    "AUS": (30.1975, -97.6664),
    "CLE": (41.4117, -81.8498),
    "MKE": (42.9472, -87.8966),
    "HNL": (21.3187, -157.9224),
    "SJU": (18.4394, -66.0018),
    # TRACON / ARTCC regional center anchors within 35 km of primary hub
    "N90": (40.7769, -73.8740),
    "C90": (41.9742, -87.9073),
    "A80": (33.6407, -84.4277),
    "F11": (28.4312, -81.3081),
    "I90": (29.9902, -95.3368),
    "D10": (32.8998, -97.0403),
    "D01": (39.8561, -104.6737),
    "P50": (33.4342, -112.0116),
    "S46": (47.4502, -122.3088),
    "SCT": (33.9416, -118.4085),
    "NCT": (37.6213, -122.3790),
    "PCT": (38.9531, -77.4565),
}

# Static US metro & suburb (CITY, STATE_FULL) -> (lat, lon) coords for <= 35 km fallback
_CITY_STATE_COORDS: dict[tuple[str, str], tuple[float, float]] = {
    ("PITTSBURGH", "PENNSYLVANIA"): (40.4406, -79.9959),
    ("CORAOPOLIS", "PENNSYLVANIA"): (40.5184, -80.1667),
    ("MOON TOWNSHIP", "PENNSYLVANIA"): (40.5092, -80.2056),
    ("WEST MIFFLIN", "PENNSYLVANIA"): (40.3578, -79.9039),
    ("BUTLER", "PENNSYLVANIA"): (40.8612, -79.8953),
    ("PHILADELPHIA", "PENNSYLVANIA"): (39.9526, -75.1652),
    ("NEW YORK", "NEW YORK"): (40.7128, -74.0060),
    ("QUEENS", "NEW YORK"): (40.7282, -73.7949),
    ("BROOKLYN", "NEW YORK"): (40.6782, -73.9442),
    ("BRONX", "NEW YORK"): (40.8448, -73.8648),
    ("MANHATTAN", "NEW YORK"): (40.7831, -73.9712),
    ("STATEN ISLAND", "NEW YORK"): (40.5795, -74.1502),
    ("FLUSHING", "NEW YORK"): (40.7675, -73.8331),
    ("JAMAICA", "NEW YORK"): (40.7027, -73.7890),
    ("WHITE PLAINS", "NEW YORK"): (41.0340, -73.7629),
    ("FARMINGDALE", "NEW YORK"): (40.7326, -73.4454),
    ("BUFFALO", "NEW YORK"): (42.8864, -78.8784),
    ("ROCHESTER", "NEW YORK"): (43.1566, -77.6088),
    ("SYRACUSE", "NEW YORK"): (43.0481, -76.1474),
    ("ALBANY", "NEW YORK"): (42.6526, -73.7562),
    ("NEWARK", "NEW JERSEY"): (40.7357, -74.1724),
    ("TETERBORO", "NEW JERSEY"): (40.8595, -74.0593),
    ("JERSEY CITY", "NEW JERSEY"): (40.7178, -74.0431),
    ("ELIZABETH", "NEW JERSEY"): (40.6640, -74.2107),
    ("CHICAGO", "ILLINOIS"): (41.8781, -87.6298),
    ("ROSEMONT", "ILLINOIS"): (41.9867, -87.8722),
    ("DES PLAINES", "ILLINOIS"): (42.0334, -87.8834),
    ("SCHAUMBURG", "ILLINOIS"): (42.0334, -88.0834),
    ("WHEELING", "ILLINOIS"): (42.1392, -87.9290),
    ("ATLANTA", "GEORGIA"): (33.7490, -84.3880),
    ("COLLEGE PARK", "GEORGIA"): (33.6534, -84.4494),
    ("MARIETTA", "GEORGIA"): (33.9526, -84.5499),
    ("SAVANNAH", "GEORGIA"): (32.0809, -81.0912),
    ("LOS ANGELES", "CALIFORNIA"): (34.0522, -118.2437),
    ("VAN NUYS", "CALIFORNIA"): (34.1899, -118.4514),
    ("BURBANK", "CALIFORNIA"): (34.1808, -118.3090),
    ("SANTA MONICA", "CALIFORNIA"): (34.0195, -118.4912),
    ("HAWTHORNE", "CALIFORNIA"): (33.9164, -118.3526),
    ("INGLEWOOD", "CALIFORNIA"): (33.9617, -118.3531),
    ("TORRANCE", "CALIFORNIA"): (33.8358, -118.3406),
    ("LONG BEACH", "CALIFORNIA"): (33.7701, -118.1937),
    ("SANTA ANA", "CALIFORNIA"): (33.7455, -117.8677),
    ("IRVINE", "CALIFORNIA"): (33.6846, -117.8265),
    ("ANAHEIM", "CALIFORNIA"): (33.8366, -117.9143),
    ("ONTARIO", "CALIFORNIA"): (34.0633, -117.6509),
    ("SAN DIEGO", "CALIFORNIA"): (32.7157, -117.1611),
    ("CORONADO", "CALIFORNIA"): (32.6859, -117.1831),
    ("LA JOLLA", "CALIFORNIA"): (32.8328, -117.2713),
    ("SAN FRANCISCO", "CALIFORNIA"): (37.7749, -122.4194),
    ("SOUTH SAN FRANCISCO", "CALIFORNIA"): (37.6547, -122.4077),
    ("SAN MATEO", "CALIFORNIA"): (37.5630, -122.3255),
    ("OAKLAND", "CALIFORNIA"): (37.8044, -122.2712),
    ("SAN JOSE", "CALIFORNIA"): (37.3382, -121.8863),
    ("SACRAMENTO", "CALIFORNIA"): (38.5816, -121.4944),
    ("FRESNO", "CALIFORNIA"): (36.7378, -119.7871),
    ("PALM SPRINGS", "CALIFORNIA"): (33.8303, -116.5453),
    ("MIAMI", "FLORIDA"): (25.7617, -80.1918),
    ("MIAMI BEACH", "FLORIDA"): (25.7907, -80.1300),
    ("HIALEAH", "FLORIDA"): (25.8576, -80.2781),
    ("DORAL", "FLORIDA"): (25.8195, -80.3553),
    ("OPA-LOCKA", "FLORIDA"): (25.9023, -80.2503),
    ("HOLLYWOOD", "FLORIDA"): (26.0112, -80.1495),
    ("FORT LAUDERDALE", "FLORIDA"): (26.1224, -80.1373),
    ("POMPANO BEACH", "FLORIDA"): (26.2379, -80.1248),
    ("BOCA RATON", "FLORIDA"): (26.3683, -80.1289),
    ("WEST PALM BEACH", "FLORIDA"): (26.7153, -80.0534),
    ("ORLANDO", "FLORIDA"): (28.5383, -81.3792),
    ("KISSIMMEE", "FLORIDA"): (28.2920, -81.4076),
    ("SANFORD", "FLORIDA"): (28.8029, -81.2695),
    ("TAMPA", "FLORIDA"): (27.9506, -82.4572),
    ("ST. PETERSBURG", "FLORIDA"): (27.7676, -82.6403),
    ("SAINT PETERSBURG", "FLORIDA"): (27.7676, -82.6403),
    ("CLEARWATER", "FLORIDA"): (27.9659, -82.8001),
    ("SARASOTA", "FLORIDA"): (27.3364, -82.5307),
    ("FORT MYERS", "FLORIDA"): (26.6406, -81.8723),
    ("NAPLES", "FLORIDA"): (26.1420, -81.7948),
    ("JACKSONVILLE", "FLORIDA"): (30.3322, -81.6557),
    ("DAYTONA BEACH", "FLORIDA"): (29.2108, -81.0228),
    ("KEY WEST", "FLORIDA"): (24.5551, -81.7800),
    ("PENSACOLA", "FLORIDA"): (30.4213, -87.2169),
    ("HOUSTON", "TEXAS"): (29.7604, -95.3698),
    ("SUGAR LAND", "TEXAS"): (29.6197, -95.6349),
    ("DALLAS", "TEXAS"): (32.7767, -96.7970),
    ("DALLAS-FORT WORTH", "TEXAS"): (32.8998, -97.0403),
    ("FORT WORTH", "TEXAS"): (32.7555, -97.3308),
    ("IRVING", "TEXAS"): (32.8140, -96.9489),
    ("GRAPEVINE", "TEXAS"): (32.9343, -97.0781),
    ("ADDISON", "TEXAS"): (32.9618, -96.8292),
    ("ARLINGTON", "TEXAS"): (32.7357, -97.1081),
    ("AUSTIN", "TEXAS"): (30.2672, -97.7431),
    ("SAN ANTONIO", "TEXAS"): (29.4241, -98.4936),
    ("EL PASO", "TEXAS"): (31.7619, -106.4850),
    ("DENVER", "COLORADO"): (39.7392, -104.9903),
    ("AURORA", "COLORADO"): (39.7294, -104.8319),
    ("ENGLEWOOD", "COLORADO"): (39.6478, -104.9878),
    ("BROOMFIELD", "COLORADO"): (39.9205, -105.0867),
    ("COLORADO SPRINGS", "COLORADO"): (38.8339, -104.8214),
    ("PHOENIX", "ARIZONA"): (33.4484, -112.0740),
    ("SCOTTSDALE", "ARIZONA"): (33.4942, -111.9261),
    ("TEMPE", "ARIZONA"): (33.4255, -111.9400),
    ("MESA", "ARIZONA"): (33.4152, -111.8315),
    ("CHANDLER", "ARIZONA"): (33.3062, -111.8413),
    ("GLENDALE", "ARIZONA"): (33.5387, -112.1860),
    ("TUCSON", "ARIZONA"): (32.2226, -110.9747),
    ("LAS VEGAS", "NEVADA"): (36.1699, -115.1398),
    ("NORTH LAS VEGAS", "NEVADA"): (36.1989, -115.1175),
    ("HENDERSON", "NEVADA"): (36.0395, -114.9817),
    ("RENO", "NEVADA"): (39.5296, -119.8138),
    ("BOSTON", "MASSACHUSETTS"): (42.3601, -71.0589),
    ("CAMBRIDGE", "MASSACHUSETTS"): (42.3736, -71.1097),
    ("WINTHROP", "MASSACHUSETTS"): (42.3751, -70.9828),
    ("QUINCY", "MASSACHUSETTS"): (42.2529, -71.0023),
    ("BEDFORD", "MASSACHUSETTS"): (42.4906, -71.2760),
    ("WASHINGTON", "DISTRICT OF COLUMBIA"): (38.9072, -77.0369),
    ("ARLINGTON", "VIRGINIA"): (38.8799, -77.1068),
    ("ALEXANDRIA", "VIRGINIA"): (38.8048, -77.0469),
    ("CHANTILLY", "VIRGINIA"): (38.8943, -77.4311),
    ("NORFOLK", "VIRGINIA"): (36.8508, -76.2859),
    ("RICHMOND", "VIRGINIA"): (37.5407, -77.4360),
    ("BALTIMORE", "MARYLAND"): (39.2904, -76.6122),
    ("CHARLOTTE", "NORTH CAROLINA"): (35.2271, -80.8431),
    ("RALEIGH", "NORTH CAROLINA"): (35.7796, -78.6382),
    ("SEATTLE", "WASHINGTON"): (47.6062, -122.3321),
    ("SEATAC", "WASHINGTON"): (47.4435, -122.2961),
    ("BELLEVUE", "WASHINGTON"): (47.6101, -122.2015),
    ("RENTON", "WASHINGTON"): (47.4829, -122.2171),
    ("SPOKANE", "WASHINGTON"): (47.6588, -117.4260),
    ("PORTLAND", "OREGON"): (45.5152, -122.6784),
    ("DETROIT", "MICHIGAN"): (42.3314, -83.0458),
    ("ROMULUS", "MICHIGAN"): (42.2223, -83.3966),
    ("GRAND RAPIDS", "MICHIGAN"): (42.9634, -85.6681),
    ("MINNEAPOLIS", "MINNESOTA"): (44.9778, -93.2650),
    ("ST. PAUL", "MINNESOTA"): (44.9537, -93.0900),
    ("SAINT PAUL", "MINNESOTA"): (44.9537, -93.0900),
    ("BLOOMINGTON", "MINNESOTA"): (44.8408, -93.2983),
    ("SALT LAKE CITY", "UTAH"): (40.7608, -111.8910),
    ("NASHVILLE", "TENNESSEE"): (36.1627, -86.7816),
    ("MEMPHIS", "TENNESSEE"): (35.1495, -90.0490),
    ("CLEVELAND", "OHIO"): (41.4993, -81.6944),
    ("COLUMBUS", "OHIO"): (39.9612, -82.9988),
    ("CINCINNATI", "OHIO"): (39.1031, -84.5120),
    ("MILWAUKEE", "WISCONSIN"): (43.0389, -87.9065),
    ("ST. LOUIS", "MISSOURI"): (38.6270, -90.1994),
    ("SAINT LOUIS", "MISSOURI"): (38.6270, -90.1994),
    ("KANSAS CITY", "MISSOURI"): (39.0997, -94.5786),
    ("INDIANAPOLIS", "INDIANA"): (39.7684, -86.1581),
    ("NEW ORLEANS", "LOUISIANA"): (29.9511, -90.0715),
    ("ALBUQUERQUE", "NEW MEXICO"): (35.0844, -106.6504),
    ("OKLAHOMA CITY", "OKLAHOMA"): (35.4676, -97.5164),
    ("TULSA", "OKLAHOMA"): (36.1540, -95.9928),
    ("OMAHA", "NEBRASKA"): (41.2565, -95.9345),
    ("ANCHORAGE", "ALASKA"): (61.2181, -149.9003),
    ("HONOLULU", "HAWAII"): (21.3069, -157.8583),
    ("SAN JUAN", "PUERTO RICO"): (18.4655, -66.1057),
    ("LOUISVILLE", "KENTUCKY"): (38.2527, -85.7585),
    ("HARTFORD", "CONNECTICUT"): (41.7658, -72.6734),
    ("PROVIDENCE", "RHODE ISLAND"): (41.8240, -71.4128),
    ("CHARLESTON", "SOUTH CAROLINA"): (32.7765, -79.9311),
    ("BIRMINGHAM", "ALABAMA"): (33.5186, -86.8104),
    ("BOISE", "IDAHO"): (43.6150, -116.2023),
    ("WICHITA", "KANSAS"): (37.6872, -97.3301),
    ("DES MOINES", "IOWA"): (41.5868, -93.6250),
    ("LITTLE ROCK", "ARKANSAS"): (34.7465, -92.2896),
    ("RICHMOND", "CALIFORNIA"): (37.9358, -122.3477),
}

_STATE_ABBREV_TO_FULL: dict[str, str] = {
    "AL": "ALABAMA",
    "AK": "ALASKA",
    "AZ": "ARIZONA",
    "AR": "ARKANSAS",
    "CA": "CALIFORNIA",
    "CO": "COLORADO",
    "CT": "CONNECTICUT",
    "DE": "DELAWARE",
    "DC": "DISTRICT OF COLUMBIA",
    "FL": "FLORIDA",
    "GA": "GEORGIA",
    "HI": "HAWAII",
    "ID": "IDAHO",
    "IL": "ILLINOIS",
    "IN": "INDIANA",
    "IA": "IOWA",
    "KS": "KANSAS",
    "KY": "KENTUCKY",
    "LA": "LOUISIANA",
    "ME": "MAINE",
    "MD": "MARYLAND",
    "MA": "MASSACHUSETTS",
    "MI": "MICHIGAN",
    "MN": "MINNESOTA",
    "MS": "MISSISSIPPI",
    "MO": "MISSOURI",
    "MT": "MONTANA",
    "NE": "NEBRASKA",
    "NV": "NEVADA",
    "NH": "NEW HAMPSHIRE",
    "NJ": "NEW JERSEY",
    "NM": "NEW MEXICO",
    "NY": "NEW YORK",
    "NC": "NORTH CAROLINA",
    "ND": "NORTH DAKOTA",
    "OH": "OHIO",
    "OK": "OKLAHOMA",
    "OR": "OREGON",
    "PA": "PENNSYLVANIA",
    "PR": "PUERTO RICO",
    "RI": "RHODE ISLAND",
    "SC": "SOUTH CAROLINA",
    "SD": "SOUTH DAKOTA",
    "TN": "TENNESSEE",
    "TX": "TEXAS",
    "UT": "UTAH",
    "VT": "VERMONT",
    "VA": "VIRGINIA",
    "WA": "WASHINGTON",
    "WV": "WEST VIRGINIA",
    "WI": "WISCONSIN",
    "WY": "WYOMING",
}

# Approximate state geographic bounding boxes (lat_min, lat_max, lon_min, lon_max) to disambiguate
# duplicate city names across US states (e.g. Springfield IL vs MO; Portland OR vs ME)
_STATE_BBOX: dict[str, tuple[float, float, float, float]] = {
    "ALABAMA": (30.1, 35.1, -88.6, -84.8),
    "ALASKA": (51.0, 71.6, -179.9, -129.9),
    "ARIZONA": (31.2, 37.1, -114.9, -108.9),
    "ARKANSAS": (32.9, 36.6, -94.7, -89.6),
    "CALIFORNIA": (32.4, 42.1, -124.5, -114.0),
    "COLORADO": (36.9, 41.1, -109.2, -102.0),
    "CONNECTICUT": (40.9, 42.1, -73.8, -71.7),
    "DELAWARE": (38.4, 39.9, -75.8, -75.0),
    "DISTRICT OF COLUMBIA": (38.7, 39.1, -77.3, -76.8),
    "FLORIDA": (24.3, 31.1, -87.7, -79.9),
    "GEORGIA": (30.3, 35.1, -85.7, -80.7),
    "HAWAII": (18.8, 22.3, -160.3, -154.7),
    "IDAHO": (41.9, 49.1, -117.3, -111.0),
    "ILLINOIS": (36.9, 42.6, -91.6, -87.4),
    "INDIANA": (37.7, 41.8, -88.2, -84.7),
    "IOWA": (40.3, 43.6, -96.7, -90.1),
    "KANSAS": (36.9, 40.1, -102.1, -94.5),
    "KENTUCKY": (36.4, 39.2, -89.6, -81.9),
    "LOUISIANA": (28.8, 33.1, -94.1, -88.8),
    "MAINE": (43.0, 47.5, -71.1, -66.8),
    "MARYLAND": (37.8, 39.8, -79.6, -75.0),
    "MASSACHUSETTS": (41.2, 42.9, -73.6, -69.9),
    "MICHIGAN": (41.6, 48.3, -90.5, -82.3),
    "MINNESOTA": (43.4, 49.4, -97.3, -89.4),
    "MISSISSIPPI": (30.1, 35.1, -91.7, -88.0),
    "MISSOURI": (35.9, 40.7, -95.8, -89.0),
    "MONTANA": (44.3, 49.1, -116.1, -104.0),
    "NEBRASKA": (39.9, 43.1, -104.1, -95.2),
    "NEVADA": (34.9, 42.1, -120.1, -114.0),
    "NEW HAMPSHIRE": (42.6, 45.4, -72.6, -70.6),
    "NEW JERSEY": (38.8, 41.4, -75.6, -73.8),
    "NEW MEXICO": (31.3, 37.1, -109.1, -102.9),
    "NEW YORK": (40.4, 45.1, -79.8, -71.8),
    "NORTH CAROLINA": (33.8, 36.6, -84.4, -75.4),
    "NORTH DAKOTA": (45.9, 49.1, -104.1, -96.5),
    "OHIO": (38.3, 42.0, -84.9, -80.5),
    "OKLAHOMA": (33.6, 37.1, -103.1, -94.4),
    "OREGON": (41.9, 46.3, -124.6, -116.4),
    "PENNSYLVANIA": (39.7, 42.3, -80.6, -74.6),
    "PUERTO RICO": (17.8, 18.6, -67.3, -65.2),
    "RHODE ISLAND": (41.1, 42.1, -71.9, -71.1),
    "SOUTH CAROLINA": (32.0, 35.3, -83.4, -78.5),
    "SOUTH DAKOTA": (42.4, 46.0, -104.1, -96.4),
    "TENNESSEE": (34.9, 36.7, -90.4, -81.6),
    "TEXAS": (25.8, 36.6, -106.7, -93.4),
    "UTAH": (36.9, 42.1, -114.1, -109.0),
    "VERMONT": (42.7, 45.1, -73.5, -71.4),
    "VIRGINIA": (36.5, 39.5, -83.7, -75.2),
    "WASHINGTON": (45.5, 49.1, -124.8, -116.9),
    "WEST VIRGINIA": (37.1, 40.7, -82.7, -77.7),
    "WISCONSIN": (42.4, 47.1, -92.9, -86.7),
    "WYOMING": (40.9, 45.1, -111.1, -104.0),
}

_APPROACH_DEPARTURE_RE = re.compile(
    r"\b(?:FINAL|SHORT\s+FINAL|MILE\s+FINAL|APPROACH|APCH|ILS|RNAV|LOCALIZER|GLIDESLOPE|"
    r"BASE\s+LEG|LEFT\s+BASE|RIGHT\s+BASE|DOWNWIND|CROSSWIND\s+LEG|"
    r"DEPART(?:ING|URE|ED)|CLIMB\s*OUT|INITIAL\s+CLIMB|TAKE\s*-?\s*OFF|TAKING\s+OFF|"
    r"RUNWAY|RWY\s*\d{1,2}[LRC]?|LANDING|LANDED|TOUCHDOWN)\b",
    re.IGNORECASE,
)

_NEGATED_EVASIVE_RE = re.compile(
    r"\b(?:NO|WITHOUT|NONE|NEGATIVE)\s+EVASIVE(?:\s+[A-Z]+)?\b|"
    r"\bNOT\b[^.\n]{0,25}?\bEVASIVE(?:\s+[A-Z]+)?\b|"
    r"\bEVASIVE(?:\s+[A-Z]+)?[^.\n]{0,45}?"
    r"\b(?:NOT\s+REPORTED|NONE|NEGATIVE|NOT\s+TAKEN|NOT\s+REQUIRED|NOT\s+NEEDED|UNKN|UNKNOWN)\b",
    re.IGNORECASE,
)

_POSITIVE_EVASIVE_RE = re.compile(
    r"\bEVASIVE\b|"
    r"\b(?:DEVIAT(?:E|ED|ING)|MANEUVER(?:ED|ING)?|TURN(?:ED)?|CLIMB(?:ED)?|DESCEND(?:ED)?|"
    r"BANK(?:ED)?|SWERV(?:ED)?|PULL(?:ED)?\s+UP|DIV(?:E|ED))\b[^.\n]{0,45}?\bTO\s+AVOID\b|"
    r"\b(?:ABORTED\s+(?:APPROACH|LANDING|TAKEOFF)|GO-?AROUND|WENT\s+AROUND|"
    r"TCAS\s+RA|RESOLUTION\s+ADVISORY)\b",
    re.IGNORECASE,
)

_CLOSE_PHRASE_RE = re.compile(
    r"\b(?:NMAC|NEAR\s+MISS|NEAR\s+MID-?AIR|DANGEROUSLY\s+CLOSE|SAME\s+ALTITUDE|CO-?ALTITUDE|"
    r"DIRECTLY\s+(?:OVER(?:HEAD)?|UNDER(?:NEATH)?|ABOVE|BELOW|IN\s+FRONT)|OVERHEAD|"
    r"(?:FLEW|PASSED)\s+UNDERNEATH)\b",
    re.IGNORECASE,
)

_PROXIMITY_FT_RE = re.compile(
    r"(?<!\bAT\s)\b(?:WITHIN|PASSED(?:\s+WITHIN)?)\s+(\d{1,4})\s*(?:FEET|FT)\b|"
    r"\b(\d{1,4})\s*(?:FEET|FT)\s+(?:LATERAL|VERTICAL|HORIZONTALLY|VERTICALLY|"
    r"OFF\s+(?:THE\s+)?(?:LEFT|RIGHT|NOSE|WING)|AWAY|SEPARATION|"
    r"FROM\s+(?:THE\s+)?(?:ACFT|AIRCRAFT|UAS|DRONE))\b",
    re.IGNORECASE,
)

_ALT_TOKEN_PAT = r"(?:FL\s*\d{2,3}|\d{1,5}\s*(?:FEET|FT))"
_SAME_ALT_RE = re.compile(r"\b(?:SAME\s+ALTITUDE|CO-?ALTITUDE)\b", re.IGNORECASE)
_REL_OFFSET_RE = re.compile(
    r"\b(\d{1,5})\s*(?:FEET|FT)\s+(BELOW|ABOVE|UNDER(?:NEATH)?|OVER)\b",
    re.IGNORECASE,
)
_DUAL_UAS_FIRST_RE = re.compile(
    rf"\b(?:REPORTED|OBSERVED|SAW|SIGHTED|SPOTTED)\b[^.\n]{{0,85}}?"
    rf"\b(?:UAS|DRONE|QUAD-?COPTER|UNMANNED|BALLOON|OBJECT)\b[^.\n]{{0,55}}?"
    rf"\bAT\s+({_ALT_TOKEN_PAT})[^.\n]{{0,65}}?\bWHILE\b[^.\n]{{0,55}}?\bAT\s+({_ALT_TOKEN_PAT})",
    re.IGNORECASE,
)
_DUAL_ACFT_FIRST_RE = re.compile(
    rf"\b(?:WHILE|AT)\s+({_ALT_TOKEN_PAT})[^.\n]{{0,70}}?"
    rf"\b(?:REPORTED|OBSERVED|SAW|SIGHTED)\b[^.\n]{{0,65}}?"
    rf"\b(?:UAS|DRONE|QUAD-?COPTER|UNMANNED)\b[^.\n]{{0,45}}?\bAT\s+({_ALT_TOKEN_PAT})",
    re.IGNORECASE,
)
_RANGE_ALT_RE = re.compile(
    r"\bBETWEEN\s+(\d{1,5})\s*(?:-|TO|AND)\s*(\d{1,5})\s*(?:FEET|FT)\b",
    re.IGNORECASE,
)
_SURFACE_TO_ALT_RE = re.compile(
    r"\b(?:SURFACE|SFC)\s+TO\s+(\d{1,5})\s*(?:FEET|FT)\b",
    re.IGNORECASE,
)
_ANY_AT_ALT_RE = re.compile(
    rf"\b(?:AT|OUT\s+OF|THROUGH|APPROX(?:\.|IMATELY)?|ALTITUDE(?:\s+OF)?)"
    rf"\s+(?:AN\s+ALTITUDE\s+OF\s+)?({_ALT_TOKEN_PAT})",
    re.IGNORECASE,
)
_FL_ANY_RE = re.compile(r"\bFL\s*(\d{2,3})\b", re.IGNORECASE)

_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)\.(?!\d)(?=\s|[A-Z]|$)|\n+")
_OUTCOME_SENTENCE_RE = re.compile(
    r"\bEVASIVE\b|"
    r"\b(?:DEVIAT(?:E|ED|ING)|MANEUVER(?:ED|ING)?|TURN(?:ED)?|CLIMB(?:ED)?|DESCEND(?:ED)?|"
    r"BANK(?:ED)?|SWERV(?:ED)?)\b[^.\n]{0,45}?\bTO\s+AVOID\b|"
    r"\b(?:PIC|PILOT)\s+REPORTED\s+NMAC\b|"
    r"\bNOTIFI?ED\b|"
    r"\bLEO\s+(?:NOTIFICATION|INFORMATION)\b|"
    r"\bLAW\s+ENFORCEMENT\b|"
    r"\bDEN\s+ADVISED\b|"
    r"\bWOC\s+(?:\d|[A-Z]{2}/[A-Z]{2})|"
    r"^(?:[A-Z0-9 .'-]{2,40}\s+)?(?:PD|POLICE|SHERIFF|DPS|HIGHWAY\s+PATROL|STATE\s+POLICE)"
    r"(?:\s+AVIATION(?:\s+UNIT)?)?$",
    re.IGNORECASE,
)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two WGS-84 `(lat, lon)` points."""
    r_earth = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return float(2.0 * r_earth * math.asin(min(1.0, math.sqrt(a))))


def _parse_alt_token_ft(token: str) -> float | None:
    """Convert `'FL190'` -> `19000.0` or `'2600 FEET'` -> `2600.0`."""
    up = token.strip().upper()
    fl_match = _FL_ANY_RE.search(up)
    if fl_match is not None:
        val = float(int(fl_match.group(1)) * 100)
        return val if 0.0 <= val <= 65000.0 else None
    digits = re.search(r"(\d{1,5})", up)
    if digits is None:
        return None
    val = float(int(digits.group(1)))
    return val if 0.0 <= val <= 65000.0 else None


def _normalize_for_altitude(text: str) -> str:
    """Normalize comma-separated thousands, apostrophe feet, and strip non-altitude ft tokens."""
    cleaned = _SPACE_COMMA_DIGITS_RE.sub(r"\1\2", text.upper())
    cleaned = _SPACE_COMMA_DIGITS_RE.sub(r"\1\2", cleaned)
    cleaned = _BOILERPLATE_400_RE.sub(" ", cleaned)
    cleaned = _DIMENSION_FT_RE.sub(" ", cleaned)
    cleaned = _APOSTROPHE_FT_RE.sub(r"\1 FEET", cleaned)
    cleaned = _COMPACT_FT_RE.sub(r"\1 \2", cleaned)
    return cleaned


def _extract_altitudes_from_section(
    section_text: str,
) -> tuple[float | None, float | None, float | None]:
    """Return `(uas_altitude_ft, aircraft_altitude_ft, relative_vertical_offset_ft)`."""
    norm = _normalize_for_altitude(section_text)

    # 1. Explicit dual altitude clauses (UAS at X while aircraft at Y, or vice versa)
    dual1 = _DUAL_UAS_FIRST_RE.search(norm)
    if dual1 is not None:
        uas_alt = _parse_alt_token_ft(dual1.group(1))
        acft_alt = _parse_alt_token_ft(dual1.group(2))
        if uas_alt is not None and acft_alt is not None:
            return uas_alt, acft_alt, abs(acft_alt - uas_alt)

    dual2 = _DUAL_ACFT_FIRST_RE.search(norm)
    if dual2 is not None:
        acft_alt = _parse_alt_token_ft(dual2.group(1))
        uas_alt = _parse_alt_token_ft(dual2.group(2))
        if uas_alt is not None and acft_alt is not None:
            return uas_alt, acft_alt, abs(acft_alt - uas_alt)

    # Collect candidate "AT <ALT>" values and range altitudes
    at_alts: list[float] = []
    for m in _ANY_AT_ALT_RE.finditer(norm):
        parsed = _parse_alt_token_ft(m.group(1))
        if parsed is not None:
            at_alts.append(parsed)

    range_match = _RANGE_ALT_RE.search(norm)
    if range_match is not None and not at_alts:
        a1, a2 = float(range_match.group(1)), float(range_match.group(2))
        if 0.0 <= a1 <= 65000.0 and 0.0 <= a2 <= 65000.0:
            at_alts.append(0.5 * (a1 + a2))

    sfc_match = _SURFACE_TO_ALT_RE.search(norm)
    if sfc_match is not None and not at_alts:
        a2 = float(sfc_match.group(1))
        if 0.0 <= a2 <= 65000.0:
            at_alts.append(a2)

    # 2. Relative offset ("500 FEET BELOW", "200 FEET ABOVE")
    rel_match = _REL_OFFSET_RE.search(norm)
    if rel_match is not None:
        offset_ft = float(int(rel_match.group(1)))
        direction = rel_match.group(2).upper()
        acft_alt = at_alts[0] if at_alts else None
        if acft_alt is not None:
            if direction.startswith("BELOW") or direction.startswith("UNDER"):
                uas_alt = max(0.0, acft_alt - offset_ft)
            else:
                uas_alt = acft_alt + offset_ft
            return uas_alt, acft_alt, offset_ft
        return None, None, offset_ft

    # 3. SAME ALTITUDE / CO-ALTITUDE
    if _SAME_ALT_RE.search(norm) is not None and at_alts:
        return at_alts[0], at_alts[0], 0.0

    # 4. Single explicit altitude in clause
    if at_alts:
        # Distinguish whether single altitude is specifically WHILE BOUND AT vs direct UAS AT
        if len(at_alts) >= 2:
            return at_alts[0], at_alts[-1], None
        return at_alts[0], at_alts[0], None

    return None, None, None


def _normalize_candidate_code(raw_code: str) -> str | None:
    """Validate and normalize a 3- or 4-character FAA/ICAO facility code (`KPIT -> PIT`)."""
    tok = raw_code.strip().upper()
    if not tok or tok in _STOPWORD_CODES:
        return None
    if len(tok) == 4:
        # Valid 4-char US ICAO codes start with K (CONUS), P (AK/HI), or T (PR/VI)
        if tok.startswith("K") and tok[1:].isalnum():
            stripped = tok[1:]
            return stripped if stripped not in _STOPWORD_CODES else None
        if (tok.startswith("P") or tok.startswith("T")) and tok.isalpha():
            return tok
        return None
    if len(tok) == 3 and tok[0].isalnum():
        return tok
    return None


def _extract_facility_code(summary_upper: str) -> str | None:
    """Extract canonical reporting facility or referenced airport code from an FAA narrative."""
    # 1. Explicit `<CODE> ATCT/TRACON/APD/FCT/ATC` (avoiding `SANTA ANA ATCT` / `DEL RIO`)
    for match in _CODE_FACILITY_RE.finditer(summary_upper):
        raw_tok = match.group(1)
        start_pos = match.start(1)
        prefix_ctx = summary_upper[max(0, start_pos - 8) : start_pos]
        if raw_tok == "ANA" and "SANTA" in prefix_ctx:
            return "SNA"
        if raw_tok == "RIO" and "DEL" in prefix_ctx:
            continue
        code = _normalize_candidate_code(raw_tok)
        if code is not None:
            return code

    # 2. Named ATC facility phrase (`KENNEDY ATCT -> JFK`, `PITTSBURGH ATCT -> PIT`, etc.)
    for pattern, mapped_code in _NAMED_FACILITY_MAP:
        if pattern.search(summary_upper) is not None:
            return mapped_code

    # 3. MOR Alert header (`UAS MOR Alert for DAL`)
    mor_match = _MOR_ALERT_RE.search(summary_upper)
    if mor_match is not None:
        code = _normalize_candidate_code(mor_match.group(1))
        if code is not None:
            return code

    # 4. Bearing-distance (`12 SW LGA`, `7 WNW MIA`) or parenthesized `(VRB)` or `APPROACH TO CLT`
    for regex in (_BEARING_CODE_RE, _APCH_TO_CODE_RE, _PAREN_CODE_RE):
        for match in regex.finditer(summary_upper):
            code = _normalize_candidate_code(match.group(1))
            if code is not None:
                return code

    return None


def build_masked_pre_outcome_text(summary: str) -> str:
    """Strip `[NO ]EVASIVE ACTION` and law-enforcement notification sentences to prevent leakage."""
    if not summary:
        return ""
    kept_clauses: list[str] = []
    for raw_clause in _SENTENCE_SPLIT_RE.split(summary):
        clause = raw_clause.strip().rstrip(".")
        if not clause:
            continue
        if _OUTCOME_SENTENCE_RE.search(clause) is not None:
            continue
        kept_clauses.append(clause + ".")
    return " ".join(kept_clauses).strip()


def _normalize_state_name(state: str | None) -> str:
    if not state:
        return ""
    up = re.sub(r"\s+", " ", str(state).strip().upper().rstrip("."))
    return _STATE_ABBREV_TO_FULL.get(up, up)


def match_incident_to_uasfm_airport(
    *,
    facility_code: str | None,
    city: str | None,
    state: str | None,
    airports_df: pd.DataFrame | None,
    max_radius_km: float = 35.0,
) -> tuple[str | None, str]:
    """Deterministically link an FAA sighting to a LAANC airport in `faa_uasfm_airports.parquet`.

    Resolution hierarchy:
      1. Exact `facility_code` match against `airport_faaid`/`airport_icao` (`explicit_facility`).
      2. Known non-standalone metro airport/TRACON coordinates (e.g. `KJFK` governed under `LGA`
         `17.1 km` away; `KDAL` under `DFW` `18.0 km` away) within `<= 35 km`
         (`governing_hub_35km`).
      3. Exact normalized `city + state` match against `airport_name` inside the state's
         geographic bounding box (`city_state_exact`).
      4. Geodesic `<= 35 km` Haversine search from `(city, state)` coordinates to
         `airports_df` `(centroid_lat, centroid_lon)` (`city_state_35km`).
    """
    if airports_df is None or airports_df.empty:
        return facility_code, "facility_only" if facility_code else "unmatched"

    faaid_series = airports_df["airport_faaid"].astype(str).str.strip().str.upper()
    faaid_set = set(faaid_series)
    icao_to_faaid: dict[str, str] = {}
    if "airport_icao" in airports_df.columns:
        for ic, fid in zip(
            airports_df["airport_icao"].fillna("").astype(str).str.strip().str.upper(),
            faaid_series,
            strict=False,
        ):
            if ic:
                icao_to_faaid[ic] = fid
                if len(ic) == 4 and ic.startswith("K"):
                    icao_to_faaid.setdefault(ic[1:], fid)

    lats = airports_df["centroid_lat"].to_numpy(dtype=np.float64)
    lons = airports_df["centroid_lon"].to_numpy(dtype=np.float64)
    faaids = faaid_series.tolist()

    def _nearest_within_radius(lat_pt: float, lon_pt: float) -> str | None:
        best_code: str | None = None
        best_dist = max_radius_km + 1e-9
        for fid, alat, alon in zip(faaids, lats.tolist(), lons.tolist(), strict=False):
            if not (math.isfinite(alat) and math.isfinite(alon)):
                continue
            d_km = _haversine_km(lat_pt, lon_pt, alat, alon)
            if d_km <= max_radius_km and d_km < best_dist:
                best_dist = d_km
                best_code = fid
        return best_code

    if facility_code:
        fc = facility_code.strip().upper()
        if fc in faaid_set:
            return fc, "explicit_facility"
        if fc in icao_to_faaid:
            return icao_to_faaid[fc], "explicit_facility"
        if f"K{fc}" in icao_to_faaid:
            return icao_to_faaid[f"K{fc}"], "explicit_facility"
        if fc in _KNOWN_AIRPORT_COORDS:
            lat_fc, lon_fc = _KNOWN_AIRPORT_COORDS[fc]
            near = _nearest_within_radius(lat_fc, lon_fc)
            if near is not None:
                return near, "governing_hub_35km"

    city_norm = re.sub(r"\s+", " ", (city or "").strip().upper())
    state_norm = _normalize_state_name(state)

    if city_norm:
        # Step 3: Exact city name prefix/word match against airport_name inside state bbox
        bbox = _STATE_BBOX.get(state_norm)
        if "airport_name" in airports_df.columns:
            city_pat = re.compile(rf"\b{re.escape(city_norm)}\b", re.IGNORECASE)
            candidates: list[tuple[int, str]] = []
            total_cells_col = (
                airports_df["total_cells"].to_numpy(dtype=np.int64)
                if "total_cells" in airports_df.columns
                else np.ones(len(airports_df), dtype=np.int64)
            )
            for fid, aname, alat, alon, n_cells in zip(
                faaids,
                airports_df["airport_name"].fillna("").astype(str).tolist(),
                lats.tolist(),
                lons.tolist(),
                total_cells_col.tolist(),
                strict=False,
            ):
                if bbox is not None:
                    lat_lo, lat_hi, lon_lo, lon_hi = bbox
                    if not (lat_lo <= alat <= lat_hi and lon_lo <= alon <= lon_hi):
                        continue
                if city_pat.search(aname) is not None:
                    candidates.append((int(n_cells), fid))
            if candidates:
                candidates.sort(key=lambda item: (-item[0], item[1]))
                return candidates[0][1], "city_state_exact"

        # Step 4: Geodesic <= 35 km search from static (city, state) metro/suburb coordinate table
        coord = _CITY_STATE_COORDS.get((city_norm, state_norm))
        if coord is not None:
            near = _nearest_within_radius(coord[0], coord[1])
            if near is not None:
                return near, "city_state_35km"

    return None, "unmatched"


def parse_faa_narrative(
    summary: str,
    *,
    city: str | None = None,
    state: str | None = None,
    airports_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Parse an unstructured FAA UAS sighting narrative without post-outcome leakage.

    Disambiguates UAS altitude from reporting-aircraft altitude, extracts reporting facility,
    terminal approach/departure phase, close-proximity/evasive outcome target, and builds
    `masked_pre_outcome_text` stripped of evasive-action and police-notification sentences.
    """
    raw_text = str(summary or "").strip()
    upper_text = raw_text.upper()

    # Primary operational brief (before optional secondary MOR Alert attachment)
    prelim_section = re.split(r"\n\s*(?:UAS\s+)?MOR\s+ALERT\b", raw_text, maxsplit=1, flags=re.I)[0]

    uas_alt_ft, acft_alt_ft, rel_offset_ft = _extract_altitudes_from_section(prelim_section)
    altitude_known = uas_alt_ft is not None
    exceeds_400ft = bool(uas_alt_ft is not None and uas_alt_ft > 400.0)

    # Extract header city/state fallback if caller did not supply them
    eff_city = city
    eff_state = state
    if not eff_city or not eff_state:
        hdr_match = _HEADER_CITY_STATE_RE.search(prelim_section)
        if hdr_match is not None:
            eff_city = eff_city or hdr_match.group(1).strip().upper()
            eff_state = eff_state or hdr_match.group(2).strip().upper()

    facility_code = _extract_facility_code(prelim_section.upper()) or _extract_facility_code(
        upper_text
    )
    matched_faaid, match_method = match_incident_to_uasfm_airport(
        facility_code=facility_code,
        city=eff_city,
        state=eff_state,
        airports_df=airports_df,
    )

    is_approach_departure = _APPROACH_DEPARTURE_RE.search(prelim_section) is not None

    # Close-proximity or evasive maneuver evaluation on full report outcome
    evasive_stripped = _NEGATED_EVASIVE_RE.sub(" ", upper_text)
    has_positive_evasive = _POSITIVE_EVASIVE_RE.search(evasive_stripped) is not None
    has_close_phrase = _CLOSE_PHRASE_RE.search(upper_text) is not None
    has_close_offset = rel_offset_ft is not None and rel_offset_ft <= 500.0
    has_close_prox_ft = False
    norm_full = _normalize_for_altitude(upper_text)
    for m in _PROXIMITY_FT_RE.finditer(norm_full):
        raw_num = m.group(1) or m.group(2)
        if raw_num is not None and float(int(raw_num)) <= 500.0:
            has_close_prox_ft = True
            break

    is_close_or_evasive = bool(
        has_positive_evasive or has_close_phrase or has_close_offset or has_close_prox_ft
    )
    masked_text = build_masked_pre_outcome_text(raw_text)

    return {
        "uas_altitude_ft": uas_alt_ft,
        "aircraft_altitude_ft": acft_alt_ft,
        "altitude_known": altitude_known,
        "exceeds_400ft": exceeds_400ft,
        "facility_code": facility_code,
        "matched_airport_faaid": matched_faaid,
        "match_method": match_method,
        "is_approach_departure": is_approach_departure,
        "is_close_or_evasive": is_close_or_evasive,
        "masked_pre_outcome_text": masked_text,
    }


_IMPLICIT_APPROACH_MOR_RE = re.compile(
    r"\b(?:UPWIND|TURNING\s+BASE|EXTENDED\s+CENTERLINE|GLIDE\s*PATH|ROTAT(?:ING|ION)|"
    r"PATTERN\s+ALTITUDE|TRAFFIC\s+PATTERN|VOR\s+\d{1,2}[LRC]?|VISUAL\s+(?:APCH|RWY)|"
    r"ILS\s+RWY|SHORT\s+OF\s+THE\s+RUNWAY|THRESHOLD)\b",
    re.IGNORECASE,
)

_IMPLICIT_CLOSE_MOR_RE = re.compile(
    r"\b(?:JUST\s+(?:OFF|UNDER|OVER|ABOVE|BELOW)|RIGHT\s+(?:OFF|OVER|UNDER|IN\s+FRONT)|"
    r"(?:JUST|RIGHT|DIRECTLY|CLOSE)\s+OFF\s+(?:HIS|HER|THEIR|THE)\s+(?:LEFT|RIGHT)\s+WING(?:TIP)?|"
    r"PASS(?:ED|ING)?\s+OFF\s+(?:HIS|HER|THEIR|THE)\s+(?:LEFT|RIGHT)\s+WING(?:TIP)?\s+BY\s+"
    r"(?:[1-9]\d?|1\d\d|2\d\d|3\d\d|4\d\d|500)\s*(?:FEET|FT)|"
    r"UNDER\s+(?:THE\s+)?(?:NOSE|BELLY|FUSELAGE|COCKPIT)|"
    r"VERY\s+CLOSE|EXTREMELY\s+CLOSE|TOO\s+CLOSE|CLOSE\s+ENOUGH|"
    r"(?:ALMOST|NEARLY)\s+(?:HIT|STRUCK|COLLIDED)|"
    r"(?:UAS|DRONE|OBJECT)\s+STRUCK|STRUCK\s+(?:BY\s+(?:A\s+)?(?:UAS|DRONE)|WINDSHIELD)|"
    r"UAS\s+STRIKE|PASSED\s+DIRECTLY|EYE\s+LEVEL|WINDSHIELD|WINDSCREEN|TCAS\s+TA)\b",
    re.IGNORECASE,
)

_CODED_HUNDREDS_ALT_RE = re.compile(
    r"\b(?:FLEW\s+UNDERNEATH|REPORTED\s+.*?)\s+AT\s+0(\d{2})\b",
    re.IGNORECASE,
)


def adjudicate_gold_faa_narrative(summary: str) -> dict[str, Any]:
    """Independent multi-section adjudicator reconciling `PRELIM INFO` + `MOR Alert` clauses.

    Unlike `parse_faa_narrative` (which operates strictly as a fast deterministic single-brief
    baseline on `PRELIM INFO`), this adjudicator parses and cross-validates secondary `MOR Alert`
    narrative summaries, implicit cockpit/wingtip/windshield near-collision descriptions,
    instrument procedure/pattern leg terminology, and ATC coded flight-level shorthand.
    """
    raw_text = str(summary or "").strip()
    parts = re.split(r"\n\s*(?:UAS\s+)?MOR\s+ALERT\b", raw_text, maxsplit=1, flags=re.I)
    prelim_text = parts[0]
    mor_text = parts[1] if len(parts) > 1 else ""

    uas_p, acft_p, off_p = _extract_altitudes_from_section(prelim_text)
    uas_m, acft_m, off_m = (
        _extract_altitudes_from_section(mor_text) if mor_text else (None, None, None)
    )

    notes: list[str] = []
    # Reconcile UAS altitude across PRELIM and MOR sections
    gold_uas_alt = uas_p
    if gold_uas_alt is None and uas_m is not None:
        gold_uas_alt = uas_m
        notes.append("mor_section_recovered_altitude")
    elif (
        gold_uas_alt is not None
        and uas_m is not None
        and off_p is None
        and abs(gold_uas_alt - uas_m) >= 100.0
    ):
        # When MOR summary states an explicit drone altitude distinct from aircraft altitude
        if acft_p is not None and abs(uas_m - acft_p) <= 1500.0 and uas_m < gold_uas_alt:
            gold_uas_alt = uas_m
            notes.append("mor_refined_drone_vs_acft_altitude")

    if gold_uas_alt is None and mor_text:
        coded = _CODED_HUNDREDS_ALT_RE.search(mor_text)
        if coded is not None:
            gold_uas_alt = float(int(coded.group(1)) * 100)
            notes.append("atc_hundreds_shorthand")

    gold_exceeds_400ft = bool(gold_uas_alt is not None and gold_uas_alt > 400.0)

    # Approach / departure across full multi-section text + implicit pattern/procedure lexicon
    prelim_apch = _APPROACH_DEPARTURE_RE.search(prelim_text) is not None
    full_apch = (
        prelim_apch
        or (_APPROACH_DEPARTURE_RE.search(mor_text) is not None)
        or (_IMPLICIT_APPROACH_MOR_RE.search(raw_text) is not None)
    )
    if full_apch and not prelim_apch:
        notes.append("mor_or_implicit_terminal_phase")

    # Close or evasive across full report + implicit wingtip/nose/windshield proximity clauses
    base_parsed = parse_faa_narrative(raw_text)
    implicit_close = _IMPLICIT_CLOSE_MOR_RE.search(raw_text) is not None
    mor_offset_close = off_m is not None and off_m <= 500.0
    gold_close = bool(base_parsed["is_close_or_evasive"] or implicit_close or mor_offset_close)
    if gold_close and not base_parsed["is_close_or_evasive"]:
        notes.append("implicit_proximity_clause")

    if not notes:
        notes.append("verified_consensus")

    return {
        "gold_uas_altitude_ft": gold_uas_alt,
        "gold_exceeds_400ft": gold_exceeds_400ft,
        "gold_is_approach_departure": bool(full_apch),
        "gold_is_close_or_evasive": gold_close,
        "audit_notes": ";".join(notes),
    }


def assign_faa_chronological_split(fiscal_quarter: str) -> str:
    """Assign `'train'` (`<= FY24_Q4`), `'val'` (`FY25`), or `'test'` (`FY26`) split."""
    q_key = quarter_sort_key(fiscal_quarter)
    train_max_key = quarter_sort_key(FAA_SPLIT_QUARTERS["train_max"])
    if q_key <= train_max_key:
        return "train"
    fy_prefix = f"FY{q_key[0]:02d}"
    if fy_prefix == FAA_SPLIT_QUARTERS["val_fy"]:
        return "val"
    if fy_prefix == FAA_SPLIT_QUARTERS["test_fy"]:
        return "test"
    raise ValueError(f"Fiscal quarter {fiscal_quarter!r} outside canonical split contract.")


def _classify_gold_stratum(summary: str, parsed: dict[str, Any], gold: dict[str, Any]) -> str:
    """Assign stratum prioritizing multi-altitude, implicit edge cases, FL, and negatives."""
    up = str(summary or "").upper()
    disagrees = (
        (parsed["exceeds_400ft"] != gold["gold_exceeds_400ft"])
        or (parsed["is_approach_departure"] != gold["gold_is_approach_departure"])
        or (parsed["is_close_or_evasive"] != gold["gold_is_close_or_evasive"])
    )
    if disagrees:
        return "edge_semantic_divergence"
    if re.search(r"\bFEET\s+(?:BELOW|ABOVE)\b", up):
        return "multi_altitude_relative_offset"
    if re.search(r"\bFL\s*\d{2,3}\b", up):
        return "flight_level_high_altitude"
    if gold["gold_is_close_or_evasive"]:
        return "close_or_evasive_positive"
    if gold["gold_uas_altitude_ft"] is not None and not gold["gold_exceeds_400ft"]:
        return "low_altitude_compliant_le_400ft"
    return "routine_sighting_negative"


def build_faa_gold_audit_240(
    incidents_df: pd.DataFrame,
    *,
    per_split: int = 80,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Build the 240-row (`80` train / `80` val / `80` test) stratified non-circular gold set."""
    rng = np.random.default_rng(seed)
    sampled_frames: list[pd.DataFrame] = []

    stratum_quotas = [
        ("edge_semantic_divergence", 14),
        ("multi_altitude_relative_offset", 18),
        ("close_or_evasive_positive", 16),
        ("flight_level_high_altitude", 10),
        ("low_altitude_compliant_le_400ft", 10),
        ("routine_sighting_negative", 12),
    ]

    for split_name in ("train", "val", "test"):
        sub = incidents_df.loc[incidents_df["split"] == split_name].copy()
        if len(sub) < per_split:
            raise ValueError(
                f"Split {split_name!r} has only {len(sub)} rows; need >= {per_split} for gold set."
            )

        gold_records = [adjudicate_gold_faa_narrative(s) for s in sub["summary"].tolist()]
        gold_sub_df = pd.DataFrame(gold_records, index=sub.index)
        for col in gold_sub_df.columns:
            sub[col] = gold_sub_df[col]

        sub["stratum"] = [
            _classify_gold_stratum(
                s,
                {
                    "exceeds_400ft": bool(ex),
                    "is_approach_departure": bool(ap),
                    "is_close_or_evasive": bool(ce),
                },
                g,
            )
            for s, ex, ap, ce, g in zip(
                sub["summary"].tolist(),
                sub["exceeds_400ft"].tolist(),
                sub["is_approach_departure"].tolist(),
                sub["is_close_or_evasive"].tolist(),
                gold_records,
                strict=False,
            )
        ]

        chosen_indices: list[int] = []
        chosen_set: set[int] = set()
        for stratum_name, quota in stratum_quotas:
            pool = sub.index[sub["stratum"] == stratum_name].tolist()
            avail = [idx for idx in pool if idx not in chosen_set]
            if not avail:
                continue
            take = min(quota, len(avail))
            picks = rng.choice(avail, size=take, replace=False).tolist()
            chosen_indices.extend(picks)
            chosen_set.update(picks)

        if len(chosen_indices) < per_split:
            rem_pool = [idx for idx in sub.index.tolist() if idx not in chosen_set]
            need = per_split - len(chosen_indices)
            extra = rng.choice(rem_pool, size=need, replace=False).tolist()
            chosen_indices.extend(extra)
        elif len(chosen_indices) > per_split:
            chosen_indices = chosen_indices[:per_split]

        picked = sub.loc[sorted(chosen_indices)].copy()
        sampled_frames.append(picked)

    gold_all = pd.concat(sampled_frames, ignore_index=True)
    out = pd.DataFrame(
        {
            "incident_id": gold_all["incident_id"],
            "fiscal_quarter": gold_all["fiscal_quarter"],
            "split": gold_all["split"],
            "event_date": pd.to_datetime(gold_all["event_date"]).dt.strftime("%Y-%m-%d"),
            "state": gold_all["state"],
            "city": gold_all["city"],
            "facility_code": gold_all["facility_code"],
            "airport_faaid": gold_all["airport_faaid"],
            "summary": gold_all["summary"],
            "masked_pre_outcome_text": gold_all["masked_pre_outcome_text"],
            "parser_uas_altitude_ft": gold_all["uas_altitude_ft"],
            "parser_exceeds_400ft": gold_all["exceeds_400ft"].astype(int),
            "parser_is_approach_departure": gold_all["is_approach_departure"].astype(int),
            "parser_is_close_or_evasive": gold_all["is_close_or_evasive"].astype(int),
            "gold_uas_altitude_ft": gold_all["gold_uas_altitude_ft"],
            "gold_exceeds_400ft": gold_all["gold_exceeds_400ft"].astype(int),
            "gold_is_approach_departure": gold_all["gold_is_approach_departure"].astype(int),
            "gold_is_close_or_evasive": gold_all["gold_is_close_or_evasive"].astype(int),
            "stratum": gold_all["stratum"],
            "audit_notes": gold_all["audit_notes"],
        }
    )
    return out


def _enrich_hub_grids_with_local_cliffs(hub_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Annotate `faa_hub_grids.gpkg` polygons with per-cell local `30"x30"` LAANC ceiling cliffs."""
    work = hub_gdf.copy()
    if "airport_faaid" not in work.columns:
        work["airport_faaid"] = work["APT1_FAAID"].fillna("").astype(str).str.strip().str.upper()
    if "ceiling_ft" not in work.columns:
        work["ceiling_ft"] = pd.to_numeric(work["CEILING"], errors="coerce").fillna(0.0)
    else:
        work["ceiling_ft"] = pd.to_numeric(work["ceiling_ft"], errors="coerce").fillna(0.0)

    work["is_zero_ceiling"] = (work["ceiling_ft"] == 0.0).astype(np.int8)
    max_cliffs = np.zeros(len(work), dtype=np.float32)
    mean_cliffs = np.zeros(len(work), dtype=np.float32)

    for _, grp in work.groupby("airport_faaid", sort=False):
        idxs = grp.index.to_numpy()
        lats = pd.to_numeric(grp["LATITUDE"], errors="coerce").to_numpy(dtype=np.float64)
        lons = pd.to_numeric(grp["LONGITUDE"], errors="coerce").to_numpy(dtype=np.float64)
        ceils = grp["ceiling_ft"].to_numpy(dtype=np.float64)
        if len(idxs) < 2:
            continue
        rows = np.rint((lats - np.nanmin(lats)) * 120.0).astype(np.int64)
        cols = np.rint((lons - np.nanmin(lons)) * 120.0).astype(np.int64)
        grid_lookup: dict[tuple[int, int], float] = {}
        for r, c, val in zip(rows.tolist(), cols.tolist(), ceils.tolist(), strict=False):
            key = (r, c)
            prev = grid_lookup.get(key)
            if prev is None or val < prev:
                grid_lookup[key] = val

        for pos_idx, r, c, val in zip(
            idxs.tolist(), rows.tolist(), cols.tolist(), ceils.tolist(), strict=False
        ):
            nbr_diffs = [
                abs(val - grid_lookup[nbr])
                for nbr in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                if nbr in grid_lookup
            ]
            if nbr_diffs:
                max_cliffs[pos_idx] = float(max(nbr_diffs))
                mean_cliffs[pos_idx] = float(np.mean(nbr_diffs))

    work["cell_cliff_max_ft"] = max_cliffs
    work["cell_cliff_mean_ft"] = mean_cliffs
    return work


def build_faa_panels(
    sightings_df: pd.DataFrame,
    airports_df: pd.DataFrame,
    hub_gdf: gpd.GeoDataFrame,
    *,
    gold_per_split: int = 80,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, gpd.GeoDataFrame, pd.DataFrame]:
    """Build `faa_incidents`, `faa_airport_quarter`, enriched `faa_hub_grids` & `gold_240`."""
    work = sightings_df.copy()
    work["event_date"] = pd.to_datetime(work["event_date"], errors="coerce")
    work["_q_sort"] = [quarter_sort_key(q) for q in work["fiscal_quarter"].astype(str)]
    work = work.sort_values(
        ["_q_sort", "event_date", "state", "city"], kind="mergesort"
    ).reset_index(drop=True)
    work = work.drop(columns=["_q_sort"])

    parsed_rows = [
        parse_faa_narrative(
            summary=s,
            city=c if pd.notna(c) else None,
            state=st if pd.notna(st) else None,
            airports_df=airports_df,
        )
        for s, c, st in zip(
            work["summary"].tolist(),
            work["city"].tolist(),
            work["state"].tolist(),
            strict=False,
        )
    ]
    parsed_df = pd.DataFrame(parsed_rows)

    incidents = pd.DataFrame(
        {
            "incident_id": [f"FAA_{idx + 1:05d}" for idx in range(len(work))],
            "fiscal_quarter": work["fiscal_quarter"].astype(str),
            "fiscal_year": [2000 + quarter_sort_key(q)[0] for q in work["fiscal_quarter"]],
            "split": [assign_faa_chronological_split(q) for q in work["fiscal_quarter"]],
            "event_date": work["event_date"],
            "state": work["state"],
            "city": work["city"],
            "source_file": work["source_file"],
            "facility_code": parsed_df["facility_code"],
            "airport_faaid": parsed_df["matched_airport_faaid"],
            "match_method": parsed_df["match_method"],
            "aircraft_altitude_ft": pd.to_numeric(
                parsed_df["aircraft_altitude_ft"], errors="coerce"
            ),
            "uas_altitude_ft": pd.to_numeric(parsed_df["uas_altitude_ft"], errors="coerce"),
            "altitude_known": parsed_df["altitude_known"].astype(bool),
            "exceeds_400ft": parsed_df["exceeds_400ft"].astype(np.int8),
            "is_approach_departure": parsed_df["is_approach_departure"].astype(np.int8),
            "is_close_or_evasive": parsed_df["is_close_or_evasive"].astype(np.int8),
            "summary": work["summary"],
            "masked_pre_outcome_text": parsed_df["masked_pre_outcome_text"],
        }
    )

    # Left-join LAANC static grid morphology onto matched incidents
    morph_cols = [
        "airport_faaid",
        "airport_icao",
        "airport_name",
        "region",
        "primary_airspace_class",
        "total_cells",
        "pct_zero_ceiling",
        "mean_ceiling_ft",
        "ceiling_cliff_index",
        "multi_airport_overlap_share",
        "centroid_lat",
        "centroid_lon",
    ]
    avail_morph = [c for c in morph_cols if c in airports_df.columns]
    incidents = incidents.merge(
        airports_df[avail_morph].drop_duplicates(subset=["airport_faaid"]),
        on="airport_faaid",
        how="left",
    )

    # Aggregate airport x fiscal_quarter panel across matched LAANC airports
    matched_inc = incidents.loc[incidents["airport_faaid"].notna()].copy()
    aq_rows: list[dict[str, Any]] = []
    for (faaid, fq), grp in matched_inc.groupby(["airport_faaid", "fiscal_quarter"], sort=True):
        first = grp.iloc[0]
        uas_alts = grp["uas_altitude_ft"].dropna()
        close_arr = grp["is_close_or_evasive"].to_numpy(dtype=np.int64)
        exc_arr = grp["exceeds_400ft"].to_numpy(dtype=np.int64)
        apch_arr = grp["is_approach_departure"].to_numpy(dtype=np.int64)
        aq_rows.append(
            {
                "airport_faaid": str(faaid),
                "airport_icao": first.get("airport_icao"),
                "airport_name": first.get("airport_name"),
                "region": first.get("region"),
                "primary_airspace_class": first.get("primary_airspace_class"),
                "airspace_class": first.get("primary_airspace_class"),
                "fiscal_quarter": str(fq),
                "fiscal_year": int(first["fiscal_year"]),
                "split": str(first["split"]),
                "total_sightings": int(len(grp)),
                "close_or_evasive_count": int(close_arr.sum()),
                "exceeds_400ft_count": int(exc_arr.sum()),
                "approach_departure_count": int(apch_arr.sum()),
                "severe_or_exceed_count": int(np.logical_or(close_arr > 0, exc_arr > 0).sum()),
                "altitude_known_count": int(grp["altitude_known"].sum()),
                "mean_uas_altitude_ft": float(uas_alts.mean()) if len(uas_alts) > 0 else np.nan,
                "total_cells": int(first["total_cells"])
                if pd.notna(first.get("total_cells"))
                else 0,
                "pct_zero_ceiling": float(first["pct_zero_ceiling"])
                if pd.notna(first.get("pct_zero_ceiling"))
                else np.nan,
                "mean_ceiling_ft": float(first["mean_ceiling_ft"])
                if pd.notna(first.get("mean_ceiling_ft"))
                else np.nan,
                "ceiling_cliff_index": float(first["ceiling_cliff_index"])
                if pd.notna(first.get("ceiling_cliff_index"))
                else np.nan,
                "multi_airport_overlap_share": float(first["multi_airport_overlap_share"])
                if pd.notna(first.get("multi_airport_overlap_share"))
                else np.nan,
                "centroid_lat": float(first["centroid_lat"])
                if pd.notna(first.get("centroid_lat"))
                else np.nan,
                "centroid_lon": float(first["centroid_lon"])
                if pd.notna(first.get("centroid_lon"))
                else np.nan,
            }
        )

    airport_quarter_df = pd.DataFrame(aq_rows)
    if not airport_quarter_df.empty:
        airport_quarter_df["_q_sort"] = [
            quarter_sort_key(q) for q in airport_quarter_df["fiscal_quarter"]
        ]
        airport_quarter_df = (
            airport_quarter_df.sort_values(["airport_faaid", "_q_sort"], kind="mergesort")
            .drop(columns=["_q_sort"])
            .reset_index(drop=True)
        )

    enriched_hub_gdf = _enrich_hub_grids_with_local_cliffs(hub_gdf)
    gold_240_df = build_faa_gold_audit_240(
        incidents,
        per_split=gold_per_split,
        seed=seed,
    )
    return incidents, airport_quarter_df, enriched_hub_gdf, gold_240_df
