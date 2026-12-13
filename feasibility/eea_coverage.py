"""Summarise coverage of EEA Cluj-Napoca station files: span, validity, freshness, yearly completeness."""
import sys, glob, os
import pandas as pd

POLL = {"00005": "PM10", "06001": "PM2.5", "00008": "NO2", "00007": "O3"}
root = sys.argv[1]

for ds in ["e1a", "e2a"]:
    print(f"\n===== {ds} =====")
    for f in sorted(glob.glob(os.path.join(root, ds, "*.parquet"))):
        name = os.path.basename(f)
        st, pc = name.split("_")[0].replace("SPO-", ""), name.split("_")[1]
        df = pd.read_parquet(f)
        if ds == "e1a" and f.endswith("RO0074A_00005_101.parquet"):
            print("columns:", list(df.columns))
            print("Validity counts:", df["Validity"].value_counts().to_dict(), "Verification:", df["Verification"].value_counts().to_dict())
        df["Start"] = pd.to_datetime(df["Start"])
        ok = df[(df["Validity"] > 0) & df["Value"].notna() & (df["Value"] > -999)]
        span = f"{df['Start'].min():%Y-%m-%d} .. {df['Start'].max():%Y-%m-%d %H:%M}"
        line = f"{st} {POLL.get(pc, pc):5s} rows={len(df):6d} valid={len(ok):6d} span={span}"
        if len(ok):
            line += f" last_valid={ok['Start'].max():%Y-%m-%d %H:%M} median={ok['Value'].median():.1f}"
            yrs = ok.groupby(ok["Start"].dt.year).size() / (24 * 365) * 100
            line += " | yearly%: " + " ".join(f"{y % 100:02d}:{p:.0f}" for y, p in yrs.items())
        print(line)
