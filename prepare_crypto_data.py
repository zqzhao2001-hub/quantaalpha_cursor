"""
Prepare crypto OHLCV data for QuantaAlpha factor mining.

Downloads daily candles from Binance via ccxt, then converts to:
  1. Qlib binary format  (for backtesting)
  2. HDF5 price-volume   (for factor mining)

Usage:
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate quantaalpha
    python prepare_crypto_data.py
"""

import os
import struct
import time
from datetime import datetime, timezone
from pathlib import Path

import ccxt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SYMBOLS = [
    "BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT", "XRP/USDT",
    "DOGE/USDT", "ADA/USDT", "AVAX/USDT", "DOT/USDT", "LINK/USDT",
    "UNI/USDT", "ATOM/USDT", "LTC/USDT", "ETC/USDT", "MATIC/USDT",
]

START_DATE = "2020-01-01"
END_DATE = "2025-12-31"

PROJECT_ROOT = Path(__file__).resolve().parent
CSV_DIR = PROJECT_ROOT / "data" / "crypto_csv"
QLIB_DIR = PROJECT_ROOT / "data" / "qlib" / "crypto_data"
HDF5_DIR = PROJECT_ROOT / "git_ignore_folder" / "factor_implementation_source_data"
HDF5_DEBUG_DIR = PROJECT_ROOT / "git_ignore_folder" / "factor_implementation_source_data_debug"


def symbol_to_instrument(symbol: str) -> str:
    """BTC/USDT -> BTCUSDT"""
    return symbol.replace("/", "")


# ---------------------------------------------------------------------------
# Step 1: Download from Binance
# ---------------------------------------------------------------------------

def download_from_binance():
    print("=" * 60)
    print("Step 1: Downloading OHLCV from Binance")
    print("=" * 60)

    CSV_DIR.mkdir(parents=True, exist_ok=True)
    exchange = ccxt.binance({"enableRateLimit": True})

    since_ts = int(datetime.strptime(START_DATE, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)
    end_ts = int(datetime.strptime(END_DATE, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)

    for symbol in SYMBOLS:
        instrument = symbol_to_instrument(symbol)
        csv_path = CSV_DIR / f"{instrument}.csv"

        if csv_path.exists():
            print(f"  [skip] {instrument} already downloaded")
            continue

        print(f"  Downloading {symbol} ...")
        all_candles = []
        cursor = since_ts

        while cursor < end_ts:
            try:
                candles = exchange.fetch_ohlcv(symbol, timeframe="1d", since=cursor, limit=1000)
            except Exception as e:
                print(f"    Error fetching {symbol}: {e}, retrying in 5s ...")
                time.sleep(5)
                continue

            if not candles:
                break

            all_candles.extend(candles)
            cursor = candles[-1][0] + 86400_000  # next day
            time.sleep(0.2)

        if not all_candles:
            print(f"    WARNING: no data for {symbol}")
            continue

        df = pd.DataFrame(all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["date"] = pd.to_datetime(df["timestamp"], unit="ms").dt.strftime("%Y-%m-%d")
        df = df.drop_duplicates(subset=["date"], keep="last")
        df = df[df["date"] <= END_DATE]
        df.to_csv(csv_path, index=False)
        print(f"    {instrument}: {len(df)} days")

    print("  Download complete.\n")


# ---------------------------------------------------------------------------
# Step 2: Convert to Qlib binary format
# ---------------------------------------------------------------------------

def convert_to_qlib_format():
    print("=" * 60)
    print("Step 2: Converting to Qlib binary format")
    print("=" * 60)

    cal_dir = QLIB_DIR / "calendars"
    inst_dir = QLIB_DIR / "instruments"
    feat_dir = QLIB_DIR / "features"
    cal_dir.mkdir(parents=True, exist_ok=True)
    inst_dir.mkdir(parents=True, exist_ok=True)

    all_dates = set()
    instrument_records = []
    instrument_data = {}

    for csv_file in sorted(CSV_DIR.glob("*.csv")):
        instrument = csv_file.stem
        df = pd.read_csv(csv_file)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

        all_dates.update(df["date"].dt.strftime("%Y-%m-%d").tolist())

        start = df["date"].min().strftime("%Y-%m-%d")
        end = df["date"].max().strftime("%Y-%m-%d")
        instrument_records.append(f"{instrument}\t{start}\t{end}")
        instrument_data[instrument] = df

    calendar = sorted(all_dates)
    cal_path = cal_dir / "day.txt"
    cal_path.write_text("\n".join(calendar) + "\n")
    print(f"  Calendar: {len(calendar)} trading days ({calendar[0]} ~ {calendar[-1]})")

    inst_path = inst_dir / "all.txt"
    inst_path.write_text("\n".join(sorted(instrument_records)) + "\n")
    print(f"  Instruments: {len(instrument_records)} symbols")

    date_to_idx = {d: i for i, d in enumerate(calendar)}
    cal_len = len(calendar)

    feature_fields = ["open", "close", "high", "low", "volume"]

    for instrument, df in instrument_data.items():
        sym_dir = feat_dir / instrument.lower()
        sym_dir.mkdir(parents=True, exist_ok=True)

        df_dates = df["date"].dt.strftime("%Y-%m-%d")
        indices = np.array([date_to_idx[d] for d in df_dates])
        start_idx = int(indices.min())
        end_idx = int(indices.max())
        data_len = end_idx - start_idx + 1

        for field in feature_fields:
            values = df[field].astype(np.float32).values
            buf = np.full(data_len, np.nan, dtype=np.float32)
            for idx, val in zip(indices, values):
                buf[idx - start_idx] = val

            # Qlib binary format: first float32 = start_index, then data values
            out = np.empty(data_len + 1, dtype=np.float32)
            out[0] = np.float32(start_idx)
            out[1:] = buf

            bin_path = sym_dir / f"{field}.day.bin"
            out.tofile(str(bin_path))

    print(f"  Features written for {len(instrument_data)} instruments.\n")


# ---------------------------------------------------------------------------
# Step 3: Create HDF5 files for factor mining
# ---------------------------------------------------------------------------

def create_hdf5_files():
    print("=" * 60)
    print("Step 3: Creating HDF5 files for factor mining")
    print("=" * 60)

    HDF5_DIR.mkdir(parents=True, exist_ok=True)
    HDF5_DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    frames = []
    for csv_file in sorted(CSV_DIR.glob("*.csv")):
        instrument = csv_file.stem
        df = pd.read_csv(csv_file)
        df["datetime"] = pd.to_datetime(df["date"])
        df["instrument"] = instrument

        sub = df[["instrument", "datetime", "open", "close", "high", "low", "volume"]].copy()
        sub.columns = ["instrument", "datetime", "$open", "$close", "$high", "$low", "$volume"]
        frames.append(sub)

    full = pd.concat(frames, ignore_index=True)
    full = full.set_index(["instrument", "datetime"]).sort_index()

    full["$return"] = full.groupby(level="instrument")["$close"].pct_change().fillna(0)

    print(f"  Full dataset: {len(full)} rows, {full.index.get_level_values('instrument').nunique()} instruments")
    print(full.tail(10))

    h5_path = HDF5_DIR / "daily_pv.h5"
    full.to_hdf(str(h5_path), key="data", mode="w")
    print(f"  Saved full HDF5: {h5_path}")

    # Debug subset: first 5 instruments
    debug_instruments = sorted(full.index.get_level_values("instrument").unique())[:5]
    debug_df = full.loc[debug_instruments]
    h5_debug_path = HDF5_DEBUG_DIR / "daily_pv.h5"
    debug_df.to_hdf(str(h5_debug_path), key="data", mode="w")
    print(f"  Saved debug HDF5: {h5_debug_path} ({len(debug_df)} rows)")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\n=== QuantaAlpha Crypto Data Preparation ===\n")
    download_from_binance()
    convert_to_qlib_format()
    create_hdf5_files()
    print("=" * 60)
    print("All done! Data is ready for QuantaAlpha.")
    print(f"  Qlib data dir:  {QLIB_DIR}")
    print(f"  HDF5 full:      {HDF5_DIR / 'daily_pv.h5'}")
    print(f"  HDF5 debug:     {HDF5_DEBUG_DIR / 'daily_pv.h5'}")
    print("=" * 60)
