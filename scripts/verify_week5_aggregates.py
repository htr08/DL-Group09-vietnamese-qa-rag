from pathlib import Path
import csv, json, math, argparse
FLOATS={"TABLE_3_2_WEIGHTED.csv":{3,4,5,6},"TABLE_3_3_ERROR_TAXONOMY.csv":{3,4,5,6,8},"TABLE_3_5_KAPPA.csv":{2,3,4},"DEV_TEST_COMPARISON.csv":{2,4,5,8,9},"EM0_CORRECT_REVIEW_MINIMAL.csv":{4,5},"GENERIC_GOLD_EVIDENCE_IDS.csv":set(),"STRATA_13.csv":{3}}
def number(a,b):
    return math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-10)
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f: return list(csv.reader(f))
def json_equal(a,b):
    if isinstance(a,dict) and isinstance(b,dict): return a.keys()==b.keys() and all(json_equal(a[k],b[k]) for k in a)
    if isinstance(a,list) and isinstance(b,list): return len(a)==len(b) and all(json_equal(x,y) for x,y in zip(a,b))
    if (type(a) is float or type(b) is float) and type(a) in (int,float) and type(b) in (int,float): return number(a,b)
    return type(a)==type(b) and a==b
def verify(base,actual):
    for name,floats in FLOATS.items():
        a,b=rows(base/name.lower()),rows(actual/name)
        if not a or not b or a[0]!=b[0] or len(a)!=len(b): raise ValueError(name+": shape mismatch")
        for i,(r,s) in enumerate(zip(a[1:],b[1:]),2):
            if len(r)!=len(a[0]) or len(s)!=len(a[0]): raise ValueError(name+": column mismatch")
            for j,(x,y) in enumerate(zip(r,s)):
                ok=number(x,y) if j in floats else (json.loads(x)==json.loads(y) if name=="TABLE_3_5_KAPPA.csv" and j in (5,6) else x==y)
                if not ok: raise ValueError(f"{name}: row {i} col {j+1} differs")
        print("PASS",name)
    name="WEEK5_RECALCULATION_SUMMARY.json"
    if not json_equal(json.loads((base/name.lower()).read_text(encoding="utf-8-sig")),json.loads((actual/name).read_text(encoding="utf-8-sig"))): raise ValueError("Summary JSON differs")
    print("PASS summary JSON")
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--expected",type=Path,required=True); ap.add_argument("--actual",type=Path,required=True); a=ap.parse_args(); verify(a.expected,a.actual)
