"""Rebuild the six monthly cohorts from locally obtained portal exports."""
from datetime import datetime, time, timedelta, timezone
import re

import numpy as np
import pandas as pd

KST = timezone(timedelta(hours=9))
WEATHER_COLUMNS = {
    "풍향(deg)": "wind_direction_deg",
    "풍속(KT)": "wind_speed_kt",
    "시정(m)": "visibility_m",
    "전운량(1/8)": "cloud_cover_oktas",
    "기온(°C)": "temperature_c",
    "이슬점온도(°C)": "dew_point_c",
    "현지기압(hPa)": "station_pressure_hpa",
}


def valid_time(value):
    return isinstance(value, str) and re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value)


def inspect_clocks(row):
    try:
        scheduled = datetime.strptime(
            row["일자"] + row["계획시간"], "%Y%m%d%H:%M"
        ).replace(tzinfo=KST) if valid_time(row["계획시간"]) else None
    except (ValueError, TypeError):
        scheduled = None
    if scheduled is None or not valid_time(row["출발시간"]):
        return scheduled, None, ""
    actual_clock = time.fromisoformat(row["출발시간"])
    delta = (actual_clock.hour - scheduled.hour) * 60 + actual_clock.minute - scheduled.minute
    if scheduled.hour < 3 and actual_clock.hour >= 21:
        flag = "possible_previous_day"
    elif scheduled.hour >= 21 and actual_clock.hour < 3:
        flag = "possible_next_day"
    elif abs(delta) >= 720:
        flag = "large_same_day_difference"
    else:
        flag = ""
    return scheduled, delta, flag


def read_weather(path, names):
    for encoding in ("utf-8-sig", "cp949"):
        try:
            frame = pd.read_csv(path, encoding=encoding, dtype={"지점":str})
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Unsupported AMOS encoding: {path}")
    assert set(frame["지점"])=={"113"} and set(frame["지점명"])=={"인천공항"}
    assert set(names).issubset(frame)
    observed = pd.to_datetime(frame["일시"], format="%Y-%m-%d %H:%M")
    assert observed.eq(observed.dt.floor("h")).all() and observed.is_unique
    weather = frame[list(names)].apply(pd.to_numeric).rename(columns=names)
    weather.index = pd.DatetimeIndex(observed, name="observation")
    return weather.sort_index()


def weather_series(folder):
    parts = [read_weather(path, WEATHER_COLUMNS)
             for path in sorted(folder.glob("*.csv"))]
    if not parts:
        raise ValueError("No AMOS CSV in weather/")
    wx = pd.concat(parts)
    overlap = wx[wx.index.duplicated(keep=False)]
    if overlap.groupby(level=0).nunique(dropna=False).gt(1).any().any():
        raise ValueError("Conflicting AMOS observations for the same hour")
    wx = wx[~wx.index.duplicated()].sort_index()
    hours = pd.date_range("2024-12-30", "2025-06-30 23:00", freq="h")
    if len(hours.difference(wx.index)):
        raise ValueError("Incomplete hourly coverage, including December warm-up")
    return wx.loc[hours]


def flights(path, month):
    raw = pd.read_excel(path, sheet_name="Data", keep_default_na=False).astype(str)
    dates = pd.to_datetime(raw["일자"], format="%Y%m%d")
    if not (dates.dt.strftime("%Y-%m").eq(month).all()
            and raw["공항명"].eq("인천").all() and raw["출발/도착"].eq("출발").all()):
        raise ValueError(f"Check airport, month and direction for {month}")
    if dates.nunique() != dates.dt.days_in_month.iloc[0]:
        raise ValueError(f"Missing dates in {month}")
    if month >= "2025-04" and raw.duplicated(["일자", "편명", "계획시간"]).any():
        raise ValueError(f"Duplicate flight keys in {month}")
    rows = []
    for row in raw.to_dict("records"):
        if (row["구분"] != "여객" or row["상태"] not in {"출발", "지연"}
                or row["지연원인"] == "회항"):
            continue
        scheduled, delta, flag = inspect_clocks(row)
        if delta is None or flag:
            continue
        rows.append(dict(scheduled=scheduled.replace(tzinfo=None),
                         actual=scheduled.replace(tzinfo=None) + timedelta(minutes=delta),
                         delay_15min=int(delta >= 15), month=month,
                         airline=row["항공사"] or np.nan, destination=row["도착지"] or np.nan))
    return pd.DataFrame(rows)


def prepare(folder):
    wx = weather_series(folder / "weather")
    months = [f"2025-{i:02d}" for i in range(1, 7)]
    frames = [flights(folder / "flights" / f"{m}.xlsx", m) for m in months]
    history = pd.concat(frames[:3], ignore_index=True)
    if len(history) != 46191:
        raise ValueError("Check the Q1 passenger and clock filters")
    # The original as-of join sorted Q1 before eligibility filtering.
    history = history.sort_values("scheduled")
    df = pd.concat([history, *frames[3:]], ignore_index=True)
    t = df.scheduled
    df["scheduled_minute"] = t.dt.hour * 60 + t.dt.minute
    df["scheduled_weekday"] = t.dt.weekday
    cutoff = t - pd.Timedelta(hours=2)
    boundary = (t.dt.to_period("M") + 1).dt.start_time
    same_month = cutoff.dt.strftime("%Y-%m").eq(df.month)
    mature = (df.actual + pd.Timedelta(hours=24)).lt(boundary)
    eligible = same_month & (t.dt.month.gt(2) | mature)

    # A complete hourly calendar makes this equivalent to a strict backward
    # as-of join on next-day 10:00, with the latest observation breaking ties.
    target = (cutoff - pd.Timedelta(hours=10, nanoseconds=1)).dt.normalize() - pd.Timedelta(hours=1)
    release = target.dt.normalize() + pd.Timedelta(hours=34)
    if not (target.lt(release) & release.lt(cutoff)).all():
        raise ValueError("Weather proxy violates prediction cutoff")
    for col in WEATHER_COLUMNS.values():
        df[col] = target.map(wx[col])
    df = df.loc[eligible].reset_index(drop=True)
    if not np.isfinite(df[list(WEATHER_COLUMNS.values())].to_numpy()).all():
        raise ValueError("Missing weather at eligible times")
    for col, low, high in [("wind_direction_deg", 0, 360), ("wind_speed_kt", 0, np.inf),
                           ("visibility_m", 0, np.inf), ("cloud_cover_oktas", 0, 8)]:
        if not df[col].between(low, high).all():
            raise ValueError(f"Check measurement units for {col}")
    if df.station_pressure_hpa.le(0).any():
        raise ValueError("Invalid station pressure")
    if df.groupby("month").size().reindex(months).tolist() != [15848, 14047, 15192, 14460, 15175, 14930]:
        raise ValueError("Cohort sizes differ from the recorded study")
    return df
