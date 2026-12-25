"""Majorah stage 03. Separate closed ownership views, not additive asset allocation."""
from pathlib import Path
import argparse, csv, json, re, statistics, urllib.request, io
from datetime import date
ROOT=Path(__file__).resolve().parent
GROUPS={"Households (residual sector)":[5],"Nonfinancial businesses":[6,7],
"State/local governments":[8],"Central bank":[9],"Depositories":[12,13,14,15],
"Insurers":[16,19],"Pension funds":[22,25,28],"Money market funds":[29],
"Mutual funds":[32],"ETFs":[36],"Other financial holders":[35,37,38,39,40,41,42],
"Rest of world":[43]}
HIST={"Households (residual sector)":"LM153061105","Central bank":"LM713061103",
"Money market funds":"FL633061105","Mutual funds":"LM653061105",
"ETFs":"LM563061103","Rest of world":"LM263061105"}
TOTAL="FL893061105"
PERIODS=["2023","2024","2025","2025Q2","2025Q3","2025Q4","2026Q1","2026Q2","2026Q3"]
MATRIX={"Deposits/currency":[6,7,8],"Money market fund shares":[26],"Treasuries":[11],
"Agency and municipal securities":[12,13],"Corporate and foreign bonds":[14],
"Open market paper":[10],"Loans":[15],"Corporate equities":[22],
"Mutual fund shares":[27],"Hedge/private debt fund shares":[28,29],
"Insurance and pension claims":[30,31]}
SECTORS={"Households/nonprofits":2,"Nonfinancial business":4,"Federal government":6,
"State/local government":8,"Domestic financial":12,"Rest of world":14}
def write(out,name,rows):
    if not rows: raise ValueError(name)
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
    (out/(name+".json")).write_text(json.dumps(rows,indent=2,allow_nan=False))
def quarter(d):
    y,m=map(int,d[:7].split("-"));return y*4+(m-1)//3
def qname(q):return f"{q//4}Q{q%4+1}"
def parse_table(t):
    rows={}
    for l in t.splitlines():
        m=re.match(r"L\d+: Line (\d+)\s*\|",l)
        if m: rows[int(m[1])]=[x.strip() for x in l.split("|")]
    return rows
def number(s):return 0.0 if s=="--" else float(s.replace(",",""))
def summary(hist,years=(5,10,20,40),freq=4):
    latest=max(hist);cur=hist[latest];total=sum(cur.values())
    ret=[]
    for key,v in cur.items():
        pct=100*v/total
        r={"category":key,"as_of":qname(latest) if freq==4 else str(latest),
           "current_usd_bn":v,"current_pct":pct,"denominator_usd_bn":total}
        for y in years:
            vals=[100*hist[t][key]/sum(hist[t].values()) for t in range(latest-y*freq,latest) if t in hist]
            p=f"{y}y_";r[p+"n"]=len(vals);r[p+"complete"]=len(vals)==y*freq
            if len(vals)==y*freq:
                mean=statistics.mean(vals);gap=mean-pct
                r.update({p+"mean_pct":mean,p+"low_pct":min(vals),p+"high_pct":max(vals),
                p+"percentile":100*(sum(x<pct for x in vals)+0.5*sum(x==pct for x in vals))/len(vals),
                p+"gap_pp":gap,p+"gap_usd_bn":gap*total/100})
            else:
                r.update({p+k:None for k in ("mean_pct","low_pct","high_pct","percentile","gap_pp","gap_usd_bn")})
        ret.append(r)
    return ret
def history_rows(hist,freq=4):
    return [{"period":qname(t) if freq==4 else str(t),"category":k,"usd_bn":v,
             "pct":100*v/sum(b.values()),"denominator_usd_bn":sum(b.values())}
             for t,b in sorted(hist.items()) for k,v in b.items()]
def fred(code):
    id="BOGZ1"+code+"Q"
    url="https://fred.stlouisfed.org/graph/fredgraph.csv?id="+id
    with urllib.request.urlopen(url,timeout=45) as f:
        reader=csv.DictReader(io.StringIO(f.read().decode()))
        if id not in reader.fieldnames: raise ValueError(id)
        return {r["observation_date"]:float(r[id]) for r in reader if r[id] not in ("",".")}
def run(out,refresh=False):
    out.mkdir(parents=True,exist_ok=True)
    raw=json.loads((ROOT/"data/source_extracts.json").read_text())
    s,f=map(parse_table,(raw["stocks"],raw["flows"]))
    rows=[]
    for i,p in enumerate(PERIODS):
        st=lambda n:number(s[n][3+i]);fl=lambda n:number(f[n][3+i])
        total=st(4)
        for name,nums in GROUPS.items():
            v=sum(st(n) for n in nums);net=sum(fl(n) for n in nums)
            q=p.endswith(tuple("Q"+str(j) for j in range(1,5)))
            prior=sum(number(s[n][3+i-1]) for n in nums) if i>=4 else None
            rows.append({"period":p,"holder":name,"holdings_usd_bn":v,"share_pct":100*v/total,
              "total_reported_holdings_usd_bn":total,"net_purchases_reported_usd_bn":net,
              "flow_basis":"SAAR" if q else "annual","quarter_equivalent_flow_usd_bn":net/4 if q else None,
              "quarter_flow_pct_prior_holdings":100*(net/4)/prior if q and prior else None})
        assert abs(sum(r["share_pct"] for r in rows if r["period"]==p)-100)<.01
    write(out,"treasury_ownership_and_flows",rows)
    write(out,"treasury_latest_ownership",[r for r in rows if r["period"]==PERIODS[-1]])
    supply=[];partial=[]
    for i,p in enumerate(PERIODS):
        st=lambda n:number(s[n][3+i]);fl=lambda n:number(f[n][3+i])
        supply.append({"period":p,"issuer_liabilities_usd_bn":st(1),"bills_usd_bn":st(2),
            "other_notes_bonds_tips_usd_bn":st(3),"bills_pct_liability":100*st(2)/st(1),
            "holder_assets_usd_bn":st(4),"issuer_minus_holder_discrepancy_usd_bn":st(1)-st(4),
            "net_bills_issues_reported_usd_bn":fl(2),"net_other_issues_reported_usd_bn":fl(3),
            "flow_basis":"SAAR" if "Q" in p else "annual"})
        for n,label in [(9,"Central bank"),(16,"Property/casualty insurers"),(19,"Life insurers"),(29,"Money market funds"),(32,"Mutual funds"),(43,"Rest of world")]:
            partial.append({"period":p,"holder":label,"bills_usd_bn":st(n+1),
              "other_notes_bonds_tips_usd_bn":st(n+2),"bills_share_of_holder_treasuries_pct":100*st(n+1)/st(n),
              "bill_net_purchases_reported_usd_bn":fl(n+1),"other_net_purchases_reported_usd_bn":fl(n+2),
              "flow_basis":"SAAR" if "Q" in p else "annual"})
    write(out,"treasury_supply",supply);write(out,"treasury_bill_vs_other_known_holders",partial)
    # Common dates only. Seven categories are exhaustive after a residual; distinct from 12-holder latest view.
    snap={x["id"]:x["vals"] for x in json.loads((ROOT/"data/treasury_history_snapshot.json").read_text()) if x["vals"]}
    codes=[TOTAL,*HIST.values()]
    data={c:fred(c) if refresh else snap["BOGZ1"+c+"Q"] for c in codes}
    hist={};combined={};excluded=[]
    for d in sorted(set.intersection(*(set(v) for v in data.values()))):
        total=data[TOTAL][d]/1000;b={k:data[c][d]/1000 for k,c in HIST.items()}
        b["Other holders (residual)"]=total-sum(b.values())
        if total>0:
            if min(b.values())>=0: hist[quarter(d)]=b
            else: excluded.append({"period":qname(quarter(d)),"reason":"negative reported or residual balance","household_usd_bn":b["Households (residual sector)"],"other_usd_bn":b["Other holders (residual)"]})
            c={k:v for k,v in b.items() if k not in ("Households (residual sector)","Other holders (residual)")}
            c["Households + all other holders"]=b["Households (residual sector)"]+b["Other holders (residual)"]
            if min(c.values())>=0: combined[quarter(d)]=c
    write(out,"treasury_holder_history",history_rows(hist))
    write(out,"treasury_holder_saturation",summary(hist))
    write(out,"treasury_holder_history_combined",history_rows(combined))
    write(out,"treasury_holder_saturation_combined",summary(combined))
    if excluded: write(out,"treasury_history_exclusions",excluded)
    # Direct claims matrix: 12 displayed instrument groups, NOT user's 12 look-through buckets.
    m=parse_table(raw["matrix"]);matrix=[]
    for owner,col in SECTORS.items():
        total=number(m[1][col]);b={k:sum(number(m[n][col]) for n in nums) for k,nums in MATRIX.items()}
        b["Other direct claims (residual)"]=total-sum(b.values())
        assert min(b.values())>=0
        matrix.extend({"as_of":"2025Q4","sector":owner,"instrument":k,"usd_bn":v,
           "sector_gross_financial_assets_usd_bn":total,"pct":100*v/total} for k,v in b.items())
    write(out,"sector_direct_claims_matrix",matrix)
    # TIC Exhibit 1, annual survey holdings by instrument, round-off separate.
    tic={};reported=[]
    for m in re.finditer(r"^L(?:18[7-9]|19[0-9]|20[0-4])@P6: (\d{4}) ([\d,]+) ([\d,]+) ([\d,]+) ([\d,]+)",raw["tic"],re.M):
        y=int(m[1]);eq,lt,st,pub=map(number,m.groups()[1:]);b={"Foreign equities":eq,"Foreign long-term debt":lt,"Foreign short-term debt":st};tic[y]=b
        reported.append({"year":y,"reported_total_usd_bn":pub,"components_sum_usd_bn":sum(b.values()),"rounding_difference_usd_bn":pub-sum(b.values())})
    assert len(tic)==18
    write(out,"international_portfolio_history",history_rows(tic,1));write(out,"international_portfolio_saturation",summary(tic,freq=1));write(out,"international_portfolio_reconciliation",reported)
    names=["Mutual funds","Other financial","Nonfinancial","Pension funds","Funds and other","Insurance","Dep. inst."]
    rr=[]
    for name in names:
        m=re.search(re.escape(name)+r"((?: [\d,]+){8})",raw["tic_sectors"])
        vals=list(map(number,m[1].split()))
        total,e,l,st,dt,fin,nf,gov=vals
        rr.append(dict(holder=name,reported_total_usd_bn=total,equity_usd_bn=e,long_debt_usd_bn=l,short_debt_usd_bn=st,reported_debt_usd_bn=dt,financial_debt_usd_bn=fin,nonfinancial_debt_usd_bn=nf,government_debt_usd_bn=gov,equity_pct=100*e/(e+l+st),debt_pct=100*(l+st)/(e+l+st)))
    write(out,"international_portfolio_by_holder",rr)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=ROOT/"outputs");ap.add_argument("--refresh-fred",action="store_true");a=ap.parse_args();run(a.out,a.refresh_fred)
