"""Capture annual bidding-zone wind and solar capacity for the net-load study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from epgnn.live_forecast import feeds
from epgnn.paths import ROOT
from epgnn.walk_forward import publish_json
from scripts.operations.check_morning_renewables import SOURCES, query

SEM_SOURCE = ("https://cms.eirgrid.ie/sites/default/files/publications/"
              "All-Island-Transmission-System-Performance-Report-2024.pdf#page=14")


def parse_capacity(raw, eic, year):
    root = ET.fromstring(raw)
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1]
    if root.tag == "Acknowledgement_MarketDocument":
        return {}
    if root.findtext("type") != "A68":
        raise ValueError("Expected an installed generation capacity document")
    quantities = {}
    year_start = pd.Timestamp(f"{year}-01-01T12:00Z")
    for series in root.findall("TimeSeries"):
        source = SOURCES.get(series.findtext("MktPSRType/psrType"))
        if source is None:
            continue
        areas = [value.text for value in series if value.tag.endswith("_Domain.mRID")]
        if areas and set(areas) != {eic}:
            raise ValueError("Capacity response has a different area")
        if series.findtext("quantity_Measure_Unit.name") not in ("MAW", "MW"):
            raise ValueError("Capacity response has an unexpected unit")
        for period in series.findall("Period"):
            start = pd.Timestamp(period.findtext("timeInterval/start"))
            end = pd.Timestamp(period.findtext("timeInterval/end"))
            if not start <= year_start < end:
                continue
            points = {float(point.text) for point in period.findall("Point/quantity")}
            if not points or any(not np.isfinite(value) or value < 0 for value in points):
                raise ValueError("Invalid annual capacity quantity")
            quantities.setdefault(source, set()).update(points)
    if any(len(values) != 1 for values in quantities.values()):
        raise ValueError("Conflicting annual capacities for one production type")
    return {name: next(iter(values)) for name, values in quantities.items()}


def collect(output, zones, year):
    roster = {row["zone"]: row["eic"] for row in json.loads((ROOT / "configs/live_forecast_zones.json").read_text())}
    token = feeds.credential()
    output.mkdir(parents=True, exist_ok=True)

    def one(zone):
        eic = roster[zone]
        raw, receipt = query(feeds.ENTSOE, {
            "documentType": "A68", "processType": "A33", "in_Domain": eic,
            "periodStart": f"{year}01010000", "periodEnd": f"{year}12310000", "securityToken": token,
        }, output / "receipts", secret=token)
        capacities = parse_capacity(raw, eic, year) if raw else {}
        source = "ENTSO-E A68/A33"
        if not capacities and zone == "IE_SEM" and year == 2025:
            # EirGrid/SONI report operational utility-scale all-island capacity at 31 December 2024.
            capacities = {"total_wind": 6010, "solar": 872}
            source = SEM_SOURCE
        print(f"{zone}: {capacities or 'capacity unavailable'}", flush=True)
        return zone, {"capacity_mw": capacities, "source": source,
                      "request_id": receipt["request_id"], "http_status": receipt["http_status"]}

    with ThreadPoolExecutor(max_workers=2) as pool:
        by_zone = dict(pool.map(one, zones))
    publish_json(output / "capacity.json", {"year": year, "document": "ENTSO-E A68/A33", "by_zone": by_zone})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--zones", required=True, nargs="+")
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--through-year", type=int, help="Write one annual table per year subdirectory")
    args = parser.parse_args()
    if args.through_year is None:
        collect(args.output, args.zones, args.year)
    else:
        if args.through_year < args.year:
            parser.error("--through-year must follow --year")
        for year in range(args.year, args.through_year + 1):
            print(f"Annual capacity for {year}", flush=True)
            collect(args.output / str(year), args.zones, year)


if __name__ == "__main__":
    main()
