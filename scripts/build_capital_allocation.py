#!/usr/bin/env python3
"""MajORAH allocation matrix: verified household baseline and strict 12-bucket input.
Python 3.10+, standard library only. No synthetic historical holdings.
"""
import argparse, csv, datetime as dt, io, json, math, statistics, urllib.parse, urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SERIES={
 "total_financial":"TFAABSHNO",
 "cash_mmf":"DABSHNO",
 "real_estate":"HNOREMV",
 "bonds":"BOGZ1LM154022375Q",
 "equities":"BOGZ1LM153064475Q",
 "direct_treasury":"BOGZ1LM153061105Q",
 "direct_agency":"BOGZ1LM153061705Q",
 "direct_municipal":"BOGZ1LM153062005Q",
 "direct_corporate_foreign":"BOGZ1LM153063005Q",
}
BUCKETS={
 "b01":"Cash and equivalents", "b02":"Domestic equities", "b03":"International equities",
 "b04":"Short/intermediate nominal Treasuries (over 1, under 10 years)",
 "b05":"Long nominal Treasuries (10+ years)", "b06":"Inflation-protected Treasuries",
 "b07":"Domestic corporate bonds", "b08":"International bonds",
 "b09":"Municipal, agency and securitized debt", "b10":"Direct real estate",
 "b11":"Precious metals and commodities", "b12":"Alternative and other assets"
}
BROAD={
 "cash_proxy":"Currency, deposits and MMF shares (excludes directly held bills)",
 "equity_combined":"Corporate equities, direct and measured indirect (US + foreign)",
 "bond_combined":"Debt securities, direct and measured indirect (incl. bills)",
 "real_estate":"Direct real estate, gross market value",
 "other_claims":"Residual financial claims (not pure alternatives)"
}
DETAIL={
 "cash_proxy":BROAD["cash_proxy"],"equity_combined":BROAD["equity_combined"],
 "direct_treasury":"Direct Treasury securities, all maturities and types",
 "direct_muni_agency":"Direct municipal and agency/GSE securities",
 "direct_corporate_foreign":"Direct corporate and foreign bonds",
 "other_bonds":"Remaining debt exposure (principally indirect holdings)",
 "real_estate":BROAD["real_estate"],"other_claims":BROAD["other_claims"]
}
WINDOWS=(5,10,20,40)
def quarter(d):
    d=dt.date.fromisoformat(d)
    if d.day!=1 or d.month not in (1,4,7,10): raise ValueError(f"Not a quarter start: {d}")
    return d.year*4+(d.month-1)//3
def qdate(i): return f"{i//4:04d}-{(i%4)*3+1:02d}-01"
def label(d): return f"{d[:4]}Q{(int(d[5:7])-1)//3+1}"
def ensure(v):
    if not math.isfinite(v) or v<0: raise ValueError(f"Invalid holding {v}")
    return v
def download(id):
    u="https://fred.stlouisfed.org/graph/fredgraph.csv?"+urllib.parse.urlencode({"id":id})
    req=urllib.request.Request(u,headers={"User-Agent":"MajorahCapitalAllocation/1.0"})
    with urllib.request.urlopen(req,timeout=35) as r: raw=r.read().decode("utf-8-sig")
    reader=csv.DictReader(io.StringIO(raw))
    first=reader.fieldnames
    if not first or len(first)!=2 or first[1]!=id: raise ValueError(f"Unexpected CSV header for {id}: {first}")
    out={}
    for row in reader:
        v=row[id]
        if v not in ("",".",None):
            quarter(row[first[0]])
            out[row[first[0]]]=float(v)
    if not out: raise ValueError(f"Empty {id}")
    return out
def load_snapshot(path):
    obj=json.loads(path.read_text())
    for id in SERIES.values():
        if id not in obj: raise ValueError(f"Missing series {id}")
    return obj
def observed(snapshot, detailed=False):
    ids=list(SERIES.values()) if detailed else list(SERIES.values())[:5]
    dates=sorted(set.intersection(*(set(snapshot[x]) for x in ids)))
    # restrict to the contiguous quarterly history with valid positive aggregates
    rows=[]
    for d in dates:
        a={k:float(snapshot[v][d]) for k,v in SERIES.items() if d in snapshot[v]}
        c,e,b,r=(a[k] for k in ("cash_mmf","equities","bonds","real_estate"))
        total=a["total_financial"]+r
        other=a["total_financial"]-c-e-b
        broad=dict(cash_proxy=c,equity_combined=e,bond_combined=b,real_estate=r,other_claims=other)
        if detailed:
            t,m,f=a["direct_treasury"],a["direct_agency"]+a["direct_municipal"],a["direct_corporate_foreign"]
            vals=dict(cash_proxy=c,equity_combined=e,direct_treasury=t,direct_muni_agency=m,
                      direct_corporate_foreign=f,other_bonds=b-t-m-f,real_estate=r,other_claims=other)
        else: vals=broad
        if total<=0 or any(not math.isfinite(v) or v<0 for v in vals.values()):
            continue # source residual occasionally negative in early vintage estimates; never clip
        if not math.isclose(sum(vals.values()),total,rel_tol=1e-10): raise ValueError(f"Does not reconcile {d}")
        rows.append((d,total,vals))
    if not rows: raise ValueError("No valid overlapping quarters")
    return rows
def full_input(path):
    """User-supplied *non-overlapping* market values in USD millions and independent total.
    Blank data is rejected, not treated as zero. Use a single ownership scope across rows.
    """
    with path.open(newline="") as f:
        reader=csv.DictReader(f)
        required={"quarter","scope","total_usd_millions",*BUCKETS}
        if not required.issubset(reader.fieldnames or []): raise ValueError(f"Required columns: {sorted(required)}")
        records=list(reader)
    rows=[]; scopes=set()
    for row in records:
        d=row["quarter"];quarter(d); scopes.add(row["scope"].strip())
        t=ensure(float(row["total_usd_millions"]))
        v={k:ensure(float(row[k])) for k in BUCKETS}
        if t<=0 or not math.isclose(sum(v.values()),t,rel_tol=1e-8,abs_tol=1e-6):
            raise ValueError(f"12 buckets do not reconcile against independent total for {d}")
        rows.append((d,t,v))
    if len(scopes)!=1 or "" in scopes: raise ValueError("Exactly one nonempty ownership scope per run")
    if not rows or len(set(d for d,_,_ in rows))!=len(rows): raise ValueError("Empty or duplicate quarters")
    return sorted(rows),scopes.pop()
def summary(rows,names):
    d,t,now=rows[-1]; by={quarter(x):(total,v) for x,total,v in rows}
    q=quarter(d); result=[]
    for k,name in names.items():
        v=100*now[k]/t
        line={"bucket_id":k,"bucket":name,"as_of_quarter":label(d),"value_usd_millions":now[k],"current_pct":v}
        for y in WINDOWS:
            prior=[by[i] for i in range(q-4*y,q) if i in by]
            a=[100*vals[k]/tot for tot,vals in prior]; p=f"{y}y_"
            # do not silently report a partial-window average as complete
            line[p+"observations"]=len(a); line[p+"complete"]=len(a)==4*y
            for key in ("avg_pct","low_pct","high_pct","percentile","gap_pp","gap_usd_millions"):
                line[p+key]=None
            if len(a)==4*y:
                avg=statistics.mean(a)
                line.update({p+"avg_pct":avg,p+"low_pct":min(a),p+"high_pct":max(a),
                    p+"percentile":100*(sum(x<v for x in a)+.5*sum(x==v for x in a))/len(a),
                    p+"gap_pp":avg-v,p+"gap_usd_millions":t*(avg-v)/100})
        for lag in (1,4,12):
            old=by.get(q-lag)
            line[f"change_{lag}q_pp"]=None if old is None else v-100*old[1][k]/old[0]
        result.append(line)
    return result
def write_csv(path,records):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def output(out,rows,names,tag,scope,snapshot_date):
    hist=[]
    for d,t,vals in rows:
        rec={"quarter":d,"quarter_label":label(d),"total_usd_millions":t}
        for k,v in vals.items(): rec[k+"_usd_millions"]=v;rec[k+"_pct"]=100*v/t
        hist.append(rec)
    s=summary(rows,names)
    write_csv(out/f"{tag}_history.csv",hist)
    write_csv(out/f"{tag}_summary.csv",s)
    (out/f"{tag}_summary.json").write_text(json.dumps({"scope":scope,"snapshot_date":snapshot_date,
        "period":label(rows[-1][0]),"total_usd_millions":rows[-1][1],"window_excludes_current":True,
        "buckets":s},indent=2,allow_nan=False)+"\n")
    print(f"{tag}: {len(rows)} quarters, {label(rows[0][0])}–{label(rows[-1][0])}; latest total ${rows[-1][1]/1e6:.3f}T")
def coverage(rows,out):
    d,t,vals=rows[-1]
    parent={"b01":"cash_proxy","b02":"equity_combined","b03":"equity_combined","b04":"bond_combined",
            "b05":"bond_combined","b06":"bond_combined","b07":"bond_combined","b08":"bond_combined",
            "b09":"bond_combined","b10":"real_estate","b11":"other_claims","b12":"other_claims"}
    # Parents overlap across destination rows; parent weights are context only, never add them.
    notes={
        "b01":"Partial proxy: cash/deposits/MMF shares observed; directly held bills remain in debt total.",
        "b02":"Combined equity exposure observed; US/foreign split not identified.",
        "b03":"Combined equity exposure observed; US/foreign split not identified.",
        "b04":"Direct Treasury total observed; holder-specific nominal maturity split missing.",
        "b05":"Direct Treasury total observed; holder-specific nominal maturity split missing.",
        "b06":"Direct Treasury total observed; holder-specific inflation-linked split missing.",
        "b07":"Direct corporate and foreign bonds combined; indirect breakdown missing.",
        "b08":"Direct corporate and foreign bonds combined; indirect and sovereign split missing.",
        "b09":"Direct municipal/agency subgroup observed; indirect and private ABS coverage missing.",
        "b10":"Measured at gross market value; includes owner-occupied property and nonprofit real estate.",
        "b11":"No comprehensive physical holdings measure within this defined balance-sheet universe; no value assigned.",
        "b12":"Other claims residual is mixed, including pension entitlements and business claims; not a pure alternatives estimate."
    }
    records=[]
    for k,n in BUCKETS.items():
        p=parent[k] if k!="b11" else ""
        records.append({"bucket_id":k,"bucket":n,"quarter":label(d),"status":"measured" if k=="b10" else "unresolved",
            "full_bucket_usd_millions":vals["real_estate"] if k=="b10" else None,
            "full_bucket_pct":100*vals["real_estate"]/t if k=="b10" else None,
            "observed_parent":p,"parent_pct_context_only":100*vals[p]/t if p else None,"coverage_note":notes[k]})
    write_csv(out/"master_12_coverage.csv",records)
    (out/"master_12_coverage.json").write_text(json.dumps(records,indent=2)+"\n")
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot",type=Path,default=ROOT/"data/verified_fred_snapshot.json")
    ap.add_argument("--refresh",action="store_true",help="Fetch latest FRED series CSV; fail rather than silently mix with snapshot")
    ap.add_argument("--as-of",help="Optional quarter start YYYY-MM-DD; observation-date cutoff, NOT historical data vintage")
    ap.add_argument("--full12",type=Path,help="Validated custom 12-bucket long-history CSV (wide format)")
    ap.add_argument("--out",type=Path,default=ROOT/"outputs")
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    if args.as_of: quarter(args.as_of)
    if args.full12:
        rows,scope=full_input(args.full12)
        if args.as_of: rows=[r for r in rows if r[0]<=args.as_of]
        if not rows: raise ValueError("No observations before cutoff")
        output(args.out,rows,BUCKETS,"master12",scope,"user_supplied")
        return
    snap=({id:download(id) for id in SERIES.values()} if args.refresh else load_snapshot(args.snapshot))
    if args.refresh:
        # separate file; preserve immutable supplied snapshot
        (args.out/"refreshed_fred_snapshot.json").write_text(json.dumps(snap)+"\n")
    stamp=dt.date.today().isoformat() if args.refresh else "2026-12-10 release; retrieved 2026-12-24"
    scope="US households and nonprofit organizations; gross financial assets + direct gross real estate; partial Z.1 look-through"
    broad=observed(snap);detail=observed(snap,True)
    if args.as_of:
        broad=[r for r in broad if r[0]<=args.as_of];detail=[r for r in detail if r[0]<=args.as_of]
    if not broad or not detail: raise ValueError("No valid observations before cutoff")
    output(args.out,broad,BROAD,"observed5",scope,stamp)
    output(args.out,detail,DETAIL,"observed8",scope,stamp)
    coverage(broad,args.out)
if __name__=="__main__": main()
