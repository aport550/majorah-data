"""Create the single public feed for Majorah's Capital Saturation page."""
import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "public/data/saturation.json"
WINDOWS = (5, 10, 20, 40)


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def panel(folder, title, note, summary, history, household=False, annual=False):
    items = []
    by_date = {}
    for row in rows(folder / (summary + ".csv")):
        label = row["bucket" if household else "category"]
        name = row.get("bucket_id", label)
        windows = {}
        for years in WINDOWS:
            k = str(years)+"y_"
            if row[k+"complete"].lower() != "true":
                windows[years] = None
                continue
            metrics = ("avg_pct" if household else "mean_pct", "low_pct", "high_pct",
                       "percentile", "gap_pp")
            windows[years] = dict(zip(("mean","low","high","percentile","gap"),
                                      [round(float(row[k+m]),5) for m in metrics]))
        amount = float(row["value_usd_millions"])/1000 if household else float(row["current_usd_bn"])
        items.append(dict(key=name, label=label, pct=float(row["current_pct"]),
                          usdBn=round(amount,4), windows=windows,
                          asOf=row["as_of_quarter" if household else "as_of"]))
    for row in rows(folder / (history + ".csv")):
        if household:
            by_date[row["quarter_label"]] = {i["key"]:float(row[i["key"]+"_pct"]) for i in items}
        else:
            by_date.setdefault(row["period"], {})[row["category"]] = float(row["pct"])
    keys = [i["key"] for i in items]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Invalid categories in "+title)
    last = max(by_date)
    for date, values in by_date.items():
        if (values.keys()!=set(keys) or not all(0<=v<=100 for v in values.values())
                or not math.isclose(sum(values.values()),100,abs_tol=.001)):
            raise ValueError(f"{title} does not reconcile at {date}")
    for item in items:
        if item["asOf"] != last or abs(item["pct"]-by_date[last][item["key"]]) > .001:
            raise ValueError("Summary disagrees with latest history in "+title)
    def index(date):
        return int(date) if annual else int(date[:4])*4+int(date[-1])-1
    def period(i):
        return str(i) if annual else f"{i//4}Q{i%4+1}"
    series = []
    for n in range(index(min(by_date)),index(last)+1):
        date = period(n)
        data = by_date.get(date)
        series.append([date]+([round(data[k],5) for k in keys] if data else [None]*len(keys)))
    return dict(title=title,note=note,asOf=last,annual=annual,items=items,history=series)


def build(refresh, target):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for filename, flag in [("build_capital_allocation.py","--refresh"),
                               ("build_ownership.py","--refresh-fred")]:
            subprocess.run([sys.executable,str(HERE/filename),"--out",tmp]+([flag] if refresh else []),
                           check=True,timeout=600)
        scope = "U.S. households and nonprofits · financial assets plus gross real estate · Fed Z.1 via FRED"
        panels = [panel(folder,title,scope,kind+"_summary",kind+"_history",True)
                  for title,kind in [("U.S. allocation","observed5"),("Debt breakdown","observed8")]]
        panels += [
            panel(folder,"Treasury holders","Share of Treasury holdings by holder group · households include the residual · Fed Z.1 via FRED",
                  "treasury_holder_saturation_combined","treasury_holder_history_combined"),
            panel(folder,"U.S. holdings abroad","Foreign securities held by U.S. residents · Treasury TIC annual snapshot",
                  "international_portfolio_saturation","international_portfolio_history",annual=True)]
        result = dict(version=1,windows=WINDOWS,panels=panels,fredRefresh=refresh)
        if target.exists() and refresh:
            previous=json.loads(target.read_text())
            for p,old in zip(panels,previous["panels"]):
                if p["asOf"] < old["asOf"]:
                    raise ValueError("Refusing to publish older data for "+p["title"])
        text=json.dumps(result,allow_nan=False,separators=(",",":"))
        target.parent.mkdir(parents=True,exist_ok=True)
        staging=target.with_suffix(".json.tmp")
        staging.write_text(text+"\n",encoding="utf-8")
        staging.replace(target)
        print([(p["title"],p["asOf"],len(p["items"])) for p in panels])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh",action="store_true",help="Refresh FRED only. TIC remains an annual snapshot.")
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    build(args.refresh,args.out)
