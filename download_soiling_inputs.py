"""Download hourly inputs for the ENER958 Corse B.5 soiling analysis.

Run with Python 3 and requests, pandas, and numpy installed.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests


OUTPUT_DIR = Path(__file__).resolve().parent
NODES_CSV = Path(__file__).resolve().with_name("nodes.csv")
QUALITAIR_DOWNLOAD = "https://qualitair.corsica/requete/requete-simple.php"
QUALITAIR_DATA = "https://gw.qc20.nawan.fr:8443/dms-api/public/v2/data?"
RAIN_ARCHIVE = (
    "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/"
    "BASE/HOR/H_20_previous-2020-2024.csv.gz"
)
PM_SERIES = {
    "2A": {"pm25_ug_m3": "FID25_CAN", "pm10_ug_m3": "FID10_CAN"},
    "2B": {"pm25_ug_m3": "P2BVEN", "pm10_ug_m3": "P1BVEN"},
}
START = pd.Timestamp("2022-12-01", tz="UTC")
STOP = pd.Timestamp("2024-01-01", tz="UTC")
HOURS = pd.date_range(START, STOP, freq="h", inclusive="left", name="time_utc")


def fetch_pm_month(start, stop):
    """Get co-located hourly PM concentrations for both air-quality stations."""
    series_ids = [code for station in PM_SERIES.values() for code in station.values()]
    query = urlencode({
        "from": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "to": stop.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "measures": ",".join(series_ids),
        "dataTypes": "hourly",
    })
    response = requests.get(
        QUALITAIR_DOWNLOAD,
        params={"siteurl": QUALITAIR_DATA, "suiteurl": query},
        timeout=45,
    )
    response.raise_for_status()

    series = {}
    for entry in response.json()["data"]:
        hourly = entry["hourly"]
        if hourly["unit"]["id"] != "microg/m3":
            raise ValueError(f"Unexpected PM unit for {entry['id']}")
        frame = pd.DataFrame(hourly["data"])
        if frame.empty:
            continue
        # Qualitair timestamps each hour at its end. The PV index labels its start.
        times = pd.to_datetime(frame["date"], utc=True) - pd.Timedelta(hours=1)
        valid = frame["advalValidated"].eq(True) & frame["value"].ge(0)
        series[entry["id"]] = pd.Series(frame["value"].where(valid).to_numpy(), index=times)

    return pd.DataFrame(series).reindex(
        pd.date_range(start, stop, freq="h", inclusive="left")
    )


def fetch_pm():
    month_starts = pd.date_range(START, STOP, freq="MS")
    with ThreadPoolExecutor(max_workers=4) as pool:
        monthly = pool.map(fetch_pm_month, month_starts[:-1], month_starts[1:])
        return pd.concat(monthly).reindex(HOURS)


def fetch_rain(nodes):
    """Download hourly rain and choose the nearest complete gauge to each PV node."""
    columns = ["NUM_POSTE", "NOM_USUEL", "LAT", "LON", "AAAAMMJJHH", "RR1", "QRR1"]
    with TemporaryDirectory(prefix="corse-rain-") as tmp_dir:
        archive = Path(tmp_dir) / "corse.csv.gz"
        with requests.get(RAIN_ARCHIVE, stream=True, timeout=60) as response:
            response.raise_for_status()
            with archive.open("wb") as file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    file.write(chunk)

        # Rain timestamps mark the end of the recorded hour.
        first = int((START + pd.Timedelta(hours=1)).strftime("%Y%m%d%H"))
        last = int(STOP.strftime("%Y%m%d%H"))
        parts = []
        for chunk in pd.read_csv(
            archive, sep=";", usecols=columns, chunksize=200_000,
            dtype={"NUM_POSTE": str, "AAAAMMJJHH": "int64"},
        ):
            valid = (
                chunk["AAAAMMJJHH"].between(first, last)
                & chunk["RR1"].ge(0)
                & chunk["QRR1"].isin([0, 1, 9])
            )
            parts.append(chunk.loc[valid])
    rain = pd.concat(parts, ignore_index=True)

    by_station = rain.groupby("NUM_POSTE")
    stations = by_station[["NOM_USUEL", "LAT", "LON"]].first()
    stations["hours"] = by_station["AAAAMMJJHH"].nunique()
    stations = stations.loc[stations["hours"].eq(len(HOURS))]
    if stations.empty:
        raise ValueError("No rain gauge has complete hourly coverage for the study period.")

    output = {}
    for node in nodes.itertuples(index=False):
        # Great-circle distance in km.
        lat_delta = np.radians(stations["LAT"] - node.lat)
        lon_delta = np.radians(stations["LON"] - node.lon)
        a = (
            np.sin(lat_delta / 2) ** 2
            + np.cos(np.radians(node.lat)) * np.cos(np.radians(stations["LAT"]))
            * np.sin(lon_delta / 2) ** 2
        )
        distance_km = 6371 * 2 * np.arcsin(np.sqrt(a.clip(0, 1)))
        station_id = distance_km.idxmin()
        gauge = by_station.get_group(station_id).set_index(
            "AAAAMMJJHH", verify_integrity=True
        )
        times = pd.to_datetime(gauge.index.astype(str), format="%Y%m%d%H", utc=True)
        times -= pd.Timedelta(hours=1)
        output[node.dept] = pd.Series(gauge["RR1"].to_numpy(), index=times).reindex(HOURS)
        station_name = stations.at[station_id, "NOM_USUEL"]
        print(f"{node.dept} {node.node_name}: {station_name} ({station_id}), "
              f"{distance_km[station_id]:.1f} km from weather node")
    return output


def main():
    nodes = pd.read_csv(NODES_CSV, dtype={"dept": str})
    pm = fetch_pm()
    rain = fetch_rain(nodes)
    for dept, station in PM_SERIES.items():
        inputs = pd.DataFrame({"rain_mm": rain[dept]}, index=HOURS)
        for column, code in station.items():
            inputs[column] = pm[code]
        filename = OUTPUT_DIR / f"soiling_{dept}.csv"
        inputs.to_csv(filename)
        gaps = inputs.loc["2023"].isna().sum().to_dict()
        print(f"{filename.name}: {len(inputs)} hours including December 2022. "
              f"Missing 2023 hours by column: {gaps}")


if __name__ == "__main__":
    main()
