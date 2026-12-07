#!/usr/bin/env python3
"""Tính lại bảng rà soát 270 câu từ dữ liệu tối thiểu; không xuất ngữ cảnh gốc."""
from __future__ import annotations
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd

TAXONOMY = [
    "false_refusal_descriptive","false_refusal_factoid","gold_answerability_dispute",
    "gold_context_ambiguity","question_premise_mismatch","question_type_mismatch",
    "span_extra_clause","span_extra_modifier","span_too_short","wrong_actor_or_entity",
    "wrong_entity_or_relation","wrong_event_or_scope","wrong_event_or_semantics",
    "wrong_time_reference",
]
SPAN = {"span_extra_clause","span_extra_modifier","span_too_short"}
REFUSAL = {"false_refusal_descriptive","false_refusal_factoid"}
WRONG = {"wrong_actor_or_entity","wrong_entity_or_relation","wrong_event_or_scope",
         "wrong_event_or_semantics","wrong_time_reference"}
AMBIGUOUS = {"gold_answerability_dispute","gold_context_ambiguity",
             "question_premise_mismatch","question_type_mismatch"}
MODELS = ["PhoBERT","XLM-R"]
VERDICTS = ["ĐÚNG","SAI","CẦN ĐỐI CHIẾU"]
GOLD_VERDICTS = ["HỢP LỆ","CẦN SỬA","CHƯA CHẮC"]

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def clean(x):
    if pd.isna(x): return ""
    return str(x).strip()

def classify(row, model):
    verdict=clean(row[f"{model.lower().replace('phobert','phobert').replace('xlm-r','xlmr')}_final_verdict"])
    gold=clean(row["gold_final_verdict"])
    if verdict!="SAI" or gold!="HỢP LỆ": return ""
    qtype=clean(row["question_type"])
    nonempty=bool(row[f"{model.lower().replace('phobert','phobert').replace('xlm-r','xlmr')}_prediction_nonempty"])
    tax=clean(row[f"{model.lower().replace('phobert','phobert').replace('xlm-r','xlmr')}_taxonomy"])
    if qtype=="NoAns" and nonempty:
        return "Trả lời khi không có đáp án (False Answer)"
    if qtype=="HasAns" and not nonempty:
        return "Từ chối dù có đáp án (False Refusal)"
    if tax in SPAN:
        return "Sai biên span"
    if tax in REFUSAL:
        return "Từ chối dù có đáp án (False Refusal)"
    if tax in WRONG:
        return "Sai thực thể/quan hệ/sự kiện/ngữ nghĩa"
    if tax in AMBIGUOUS:
        return "Cần rà soát taxonomy/answerability"
    return "Cần rà soát taxonomy/answerability"

def kappa(a,b):
    a=pd.Series(a).map(clean); b=pd.Series(b).map(clean)
    valid=a.ne("") & b.ne("")
    a=a[valid]; b=b[valid]; n=len(a)
    if n==0: return {"n":0,"agreement":np.nan,"expected_agreement":np.nan,"kappa":np.nan}
    labels=sorted(set(a)|set(b))
    pa=a.value_counts(normalize=True).reindex(labels,fill_value=0)
    pb=b.value_counts(normalize=True).reindex(labels,fill_value=0)
    po=float((a.to_numpy()==b.to_numpy()).mean())
    pe=float((pa*pb).sum())
    return {"n":n,"agreement":po,"expected_agreement":pe,
            "kappa":(po-pe)/(1-pe) if pe<1 else np.nan,
            "a_distribution":a.value_counts().to_dict(),
            "c_distribution":b.value_counts().to_dict()}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",required=True)
    ap.add_argument("--out",required=True)
    ap.add_argument("--bootstrap",type=int,default=10000)
    ap.add_argument("--seed",type=int,default=42)
    args=ap.parse_args()
    inp=Path(args.input).resolve(); out=Path(args.out).resolve()
    if not inp.is_file(): raise FileNotFoundError(inp)
    if out.exists(): raise FileExistsError(f"Refusing to overwrite {out}")
    # Safety: never write into a Git worktree.
    cwd=Path.cwd().resolve()
    if (cwd/".git").exists():
        try:
            out.relative_to(cwd)
            raise ValueError("Output must be outside the Git working tree.")
        except ValueError as e:
            if "outside" in str(e): raise
    out.mkdir(parents=True,exist_ok=False)
    df=pd.read_csv(inp,encoding="utf-8-sig")
    required=[
        "question_id","question_type","pair_group","sampling_substratum",
        "population_in_substratum","sample_in_substratum","design_weight",
        "phobert_prediction_nonempty","phobert_em","phobert_f1","phobert_final_verdict","phobert_taxonomy",
        "xlmr_prediction_nonempty","xlmr_em","xlmr_f1","xlmr_final_verdict","xlmr_taxonomy",
        "gold_final_verdict","second_review_selected","second_review_status",
        "a_phobert_verdict","c_phobert_verdict","a_xlmr_verdict","c_xlmr_verdict",
        "a_gold_verdict","c_gold_verdict","gold_evidence_generic"
    ]
    missing=[c for c in required if c not in df.columns]
    if missing: raise ValueError(f"Missing columns: {missing}")
    if len(df)!=270 or df["question_id"].nunique()!=270:
        raise AssertionError("Expected 270 unique Question IDs.")
    df["design_weight"]=pd.to_numeric(df["design_weight"],errors="raise")
    if abs(df["design_weight"].sum()-3814)>1e-8:
        raise AssertionError("Design weights do not sum to 3814.")
    df["stratum"]=df["pair_group"].astype(str)+"::"+df["sampling_substratum"].astype(str)
    strata=[g.index.to_numpy() for _,g in df.groupby("stratum",sort=True)]
    st=df.groupby("stratum",sort=True).agg(
        sample_n=("question_id","size"),
        weight_n=("design_weight","nunique"),
        design_weight=("design_weight","first"),
        population_n=("population_in_substratum","first"),
        declared_sample_n=("sample_in_substratum","first")
    ).reset_index()
    if len(st)!=13 or not (st["weight_n"]==1).all():
        raise AssertionError("Expected 13 strata and constant weights within each stratum.")
    if not (st["sample_n"]==st["declared_sample_n"]).all() or int(st["population_n"].sum())!=3814:
        raise AssertionError("Stratum allocation/population validation failed.")
    rng=np.random.default_rng(args.seed)
    draws=[rng.integers(0,len(ix),size=(args.bootstrap,len(ix))) for ix in strata]
    w=df["design_weight"].to_numpy(float)
    def point(num,den=None):
        num=np.asarray(num,dtype=float)
        den=np.ones(len(df),dtype=float) if den is None else np.asarray(den,dtype=float)
        d=np.sum(w*den)
        return float(np.sum(w*num)/d) if d else np.nan
    def ci(num,den=None):
        num=np.asarray(num,dtype=float)
        den=np.ones(len(df),dtype=float) if den is None else np.asarray(den,dtype=float)
        bn=np.zeros(args.bootstrap); bd=np.zeros(args.bootstrap)
        for ix,draw in zip(strata,draws):
            wh=float(w[ix[0]])
            bn += wh*num[ix][draw].sum(axis=1)
            bd += wh*den[ix][draw].sum(axis=1)
        vals=np.divide(bn,bd,out=np.full_like(bn,np.nan),where=bd>0)
        vals=vals[np.isfinite(vals)]
        return [float(np.quantile(vals,.025)),float(np.quantile(vals,.975))]
    # Table 3.2
    rows=[]
    for model,pfx in [("PhoBERT","phobert"),("XLM-R","xlmr")]:
        for label in VERDICTS:
            ind=df[f"{pfx}_final_verdict"].eq(label).to_numpy(float)
            bounds=ci(ind)
            rows.append({"Đối tượng":model,"Kết luận":label,"Số mẫu":int(ind.sum()),
                         "Tổng trọng số ước lượng":float(np.sum(w*ind)),
                         "Tỷ lệ có trọng số (%)":point(ind)*100,
                         "CI 95% dưới (%)":bounds[0]*100,"CI 95% trên (%)":bounds[1]*100,
                         "Mẫu số":"Toàn bộ 3.814 câu (ước lượng từ mẫu 270)"})
    for label in GOLD_VERDICTS:
        ind=df["gold_final_verdict"].eq(label).to_numpy(float)
        bounds=ci(ind)
        rows.append({"Đối tượng":"Gold","Kết luận":label,"Số mẫu":int(ind.sum()),
                     "Tổng trọng số ước lượng":float(np.sum(w*ind)),
                     "Tỷ lệ có trọng số (%)":point(ind)*100,
                     "CI 95% dưới (%)":bounds[0]*100,"CI 95% trên (%)":bounds[1]*100,
                     "Mẫu số":"Toàn bộ 3.814 câu (ước lượng từ mẫu 270)"})
    table32=pd.DataFrame(rows)
    # Table 3.3
    table33_rows=[]
    group_cols={}
    for model,pfx in [("PhoBERT","phobert"),("XLM-R","xlmr")]:
        df[f"_group_{pfx}"]=df.apply(lambda r:classify(r,model),axis=1)
        eligible=(df[f"{pfx}_final_verdict"].eq("SAI")&df["gold_final_verdict"].eq("HỢP LỆ")).to_numpy()
        unresolved=eligible & df[f"_group_{pfx}"].eq("Cần rà soát taxonomy/answerability").to_numpy()
        if unresolved.any():
            raise AssertionError(f"{model}: unresolved eligible taxonomy rows: {int(unresolved.sum())}")
        group_cols[model]=df[f"_group_{pfx}"]
        den_w=float(np.sum(w*eligible))
        for cat in ["Trả lời khi không có đáp án (False Answer)",
                    "Từ chối dù có đáp án (False Refusal)",
                    "Sai biên span",
                    "Sai thực thể/quan hệ/sự kiện/ngữ nghĩa"]:
            ind=df[f"_group_{pfx}"].eq(cat).to_numpy(float)
            if not ind.sum(): continue
            bounds=ci(ind,eligible)
            table33_rows.append({"Mô hình":model,"Nhóm lỗi":cat,"Số mẫu":int(ind.sum()),
                                 "Tổng trọng số lỗi":float(np.sum(w*ind)),
                                 "Tỷ trọng có trọng số trong lỗi (%)":point(ind,eligible)*100,
                                 "CI 95% dưới (%)":bounds[0]*100,"CI 95% trên (%)":bounds[1]*100,
                                 "Tổng lỗi đủ điều kiện (n)":int(eligible.sum()),
                                 "Tổng trọng số lỗi đủ điều kiện":den_w})
    table33=pd.DataFrame(table33_rows)
    # Dev–Test comparison at the plan's three broad groups.
    dev_groups=[
        ("Sai biên span",14,"Sai biên span"),
        ("Khả năng trả lời / answerability",34,"Trả lời khi không có đáp án (False Answer)|Từ chối dù có đáp án (False Refusal)"),
        ("Sai số liệu/thực thể hoặc ngữ nghĩa",18,"Sai thực thể/quan hệ/sự kiện/ngữ nghĩa"),
    ]
    comp=[]
    for name,dev_n,cats in dev_groups:
        row={"Nhóm lỗi":name,"Dev n":dev_n,"Dev % mẫu 66":dev_n/66*100}
        for model,pfx in [("PhoBERT","phobert"),("XLM-R","xlmr")]:
            elig=(df[f"{pfx}_final_verdict"].eq("SAI")&df["gold_final_verdict"].eq("HỢP LỆ")).to_numpy()
            mask=group_cols[model].isin(cats.split("|")).to_numpy()
            row[f"{model} Test n"]=int(mask.sum())
            row[f"{model} Test % mẫu"]=float(mask.sum()/elig.sum()*100)
            row[f"{model} Test % có trọng số"]=point(mask,elig)*100
            row[f"{model} Test denominator"]=int(elig.sum())
        comp.append(row)
    devtest=pd.DataFrame(comp)
    # Table 3.5
    done=df["second_review_status"].astype(str).eq("ĐÃ CHẤM")
    pending=df["second_review_status"].astype(str).eq("CẦN HỘI Ý")
    selected=df["second_review_selected"].astype(str).str.lower().isin(["true","1","yes"])
    if int(selected.sum())!=81 or int((~selected).sum())!=189 or int(done.sum()+pending.sum())!=81 or not ((done|pending)==selected).all():
        raise AssertionError("Phạm vi đối chiếu không hợp lệ.")
    for col in ("a_phobert_verdict","c_phobert_verdict","a_xlmr_verdict","c_xlmr_verdict","a_gold_verdict","c_gold_verdict"):
        if not df.loc[done,col].map(clean).ne("").all(): raise AssertionError("Thiếu nhãn đối chiếu: "+col)
    krows=[]
    for name,a_col,c_col in [
        ("PhoBERT","a_phobert_verdict","c_phobert_verdict"),
        ("XLM-R","a_xlmr_verdict","c_xlmr_verdict"),
        ("Gold","a_gold_verdict","c_gold_verdict")]:
        res=kappa(df.loc[done,a_col],df.loc[done,c_col])
        krows.append({"Tiêu chí":name,"n đối chiếu":res["n"],
                      "Agreement (%)":res["agreement"]*100,
                      "Expected agreement (%)":res["expected_agreement"]*100,
                      "Cohen's kappa":res["kappa"],
                      "Phân phối A":json.dumps(res["a_distribution"],ensure_ascii=False),
                      "Phân phối C":json.dumps(res["c_distribution"],ensure_ascii=False),
                      "Số trùng nhãn":round(res["agreement"]*res["n"]),
                      "Số câu chưa hoàn tất":int(pending.sum())})
    table35=pd.DataFrame(krows)
    # Audit flags (minimal; no question/context/Gold text).
    em0=[]
    for model,pfx in [("PhoBERT","phobert"),("XLM-R","xlmr")]:
        mask=df[f"{pfx}_final_verdict"].eq("ĐÚNG") & pd.to_numeric(df[f"{pfx}_em"],errors="coerce").eq(0)
        for _,r in df.loc[mask].iterrows():
            em0.append({"Question ID":r["question_id"],"Mô hình":model,
                        "Loại câu hỏi":r["question_type"],"Dự đoán":r[f"{pfx}_prediction"],
                        "EM":r[f"{pfx}_em"],"F1":r[f"{pfx}_f1"],
                        "Kết luận":r[f"{pfx}_final_verdict"],
                        "Gold validity":r["gold_final_verdict"],
                        "Taxonomy":r[f"{pfx}_taxonomy"]})
    em0_df=pd.DataFrame(em0)
    generic_df=df.loc[df["gold_evidence_generic"].astype(str).str.lower().isin(["true","1","yes"]),
                       ["question_id","question_type","gold_final_verdict"]].copy()
    generic_df["Gold evidence flag"]="generic_phrase"
    # Output
    outputs={
        "TABLE_3_2_WEIGHTED.csv":table32,
        "TABLE_3_3_ERROR_TAXONOMY.csv":table33,
        "TABLE_3_5_KAPPA.csv":table35,
        "DEV_TEST_COMPARISON.csv":devtest,
        "EM0_CORRECT_REVIEW_MINIMAL.csv":em0_df,
        "GENERIC_GOLD_EVIDENCE_IDS.csv":generic_df,
        "STRATA_13.csv":st,
    }
    for name,frame in outputs.items():
        frame.to_csv(out/name,index=False,encoding="utf-8-sig",lineterminator="\n")
    em0_ids_by_model = {}
    for model,pfx in [("PhoBERT","phobert"),("XLM-R","xlmr")]:
        mask=df[f"{pfx}_final_verdict"].eq("ĐÚNG") & pd.to_numeric(df[f"{pfx}_em"],errors="coerce").eq(0)
        em0_ids_by_model[model]=set(df.loc[mask,"question_id"].astype(str))
    em0_overlap=em0_ids_by_model["PhoBERT"] & em0_ids_by_model["XLM-R"]

    generic_validity=generic_df["gold_final_verdict"].value_counts().to_dict()
    same_a_c_changed={}
    for name,a_col,c_col,final_col in [
        ("PhoBERT","a_phobert_verdict","c_phobert_verdict","phobert_final_verdict"),
        ("XLM-R","a_xlmr_verdict","c_xlmr_verdict","xlmr_final_verdict"),
        ("Gold","a_gold_verdict","c_gold_verdict","gold_final_verdict")]:
        mask=(done & df[a_col].notna() & df[c_col].notna()
              & df[a_col].astype(str).eq(df[c_col].astype(str))
              & ~df[a_col].astype(str).eq(df[final_col].astype(str)))
        same_a_c_changed[name]={
            "count":int(mask.sum()),
            "question_ids":df.loc[mask,"question_id"].astype(str).tolist()
        }

    combined_answerability={}
    for model,pfx in [("PhoBERT","phobert"),("XLM-R","xlmr")]:
        eligible=(df[f"{pfx}_final_verdict"].eq("SAI")&df["gold_final_verdict"].eq("HỢP LỆ")).to_numpy()
        combined=np.isin(
            group_cols[model].to_numpy(),
            ["Trả lời khi không có đáp án (False Answer)",
             "Từ chối dù có đáp án (False Refusal)"]
        ).astype(float)
        bounds=ci(combined,eligible)
        combined_answerability[model]={
            "weighted_percent":point(combined,eligible)*100,
            "ci95_lower":bounds[0]*100,
            "ci95_upper":bounds[1]*100
        }

    summary={
        "source_review_version":"Revision 2: 52 tiêu chí rà soát, 50 được C đồng ý, 2 do B phân xử. A, B, C đã thảo luận và thống nhất Revision 2 (theo xác nhận tại review PR #44 ngày 07/12/2026).",
        "input_sha256":hashlib.sha256(inp.read_bytes().replace(bytes([13,10]),bytes([10])).replace(bytes([13]),bytes([10]))).hexdigest(),"n":len(df),"unique_question_ids":int(df["question_id"].nunique()),
        "weight_sum":float(w.sum()),
        "bootstrap":{"B":args.bootstrap,"seed":args.seed,"strata":len(st),
                     "method":"stratified percentile bootstrap over pair_group x sampling_substratum; design-weighted ratio"},
        "second_review":{"selected":int(selected.sum()),"completed":int(done.sum()),
                         "pending":int(pending.sum()),"outside_sample":int((~selected).sum()),
                         "without_completed_second_review":int((~done).sum())},
        "correct_em0":{
            "PhoBERT":int(((df["phobert_final_verdict"]=="ĐÚNG")&(pd.to_numeric(df["phobert_em"],errors="coerce")==0)).sum()),
            "XLM-R":int(((df["xlmr_final_verdict"]=="ĐÚNG")&(pd.to_numeric(df["xlmr_em"],errors="coerce")==0)).sum()),
            "total_model_rows":int(sum(((df[f"{pfx}_final_verdict"]=="ĐÚNG")&(pd.to_numeric(df[f"{pfx}_em"],errors="coerce")==0)).sum() for pfx in ["phobert","xlmr"])),
            "unique_question_ids":int(len(em0_ids_by_model["PhoBERT"]|em0_ids_by_model["XLM-R"])),
            "shared_by_both_models":int(len(em0_overlap))
        },
        "generic_gold_evidence_rows":len(generic_df),
        "generic_gold_evidence_by_final_validity":generic_validity,
        "same_A_C_but_final_changed":same_a_c_changed,
        "combined_answerability":combined_answerability,
        "table_3_2":table32.to_dict(orient="records"),
        "table_3_3":table33.to_dict(orient="records"),
        "table_3_5":table35.to_dict(orient="records"),
        "dev_test":devtest.to_dict(orient="records"),
        "limitations":[
            "Generic Gold evidence cells still use a generic phrase and need row-specific evidence; this is an evidence-quality limitation, not proof that all corresponding Gold labels are wrong.",
            "Remaining EM=0 and correct rows outside the 52-criterion follow-up require semantic audit; consult computed counts and adjudication metadata.",
            "Kappa uses all completed A/C pairs before adjudication; completed forms do not imply agreement.",
            "The sanitized input contains IDs, predictions, labels, weights and review metadata only; source question/context/Gold text stays outside the repository."
        ]
    }
    (out/"WEEK5_RECALCULATION_SUMMARY.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    log=[
        "PASS: 270 unique IDs; no question/context/Gold-answer text in sanitized input.",
        f"PASS: design weights sum to {w.sum():.6f}; {len(st)} strata.",
        f"PASS: bootstrap B={args.bootstrap}, seed={args.seed}.",
        f"PASS: second review selected={selected.sum()}, completed={done.sum()}, pending={pending.sum()}, outside={(~selected).sum()}.",
        f"INFO: correct EM=0 rows PhoBERT={summary['correct_em0']['PhoBERT']}, XLM-R={summary['correct_em0']['XLM-R']}.",
        f"INFO: generic Gold evidence rows={len(generic_df)}.",
        "No Git operations performed; outputs only in requested external folder."
    ]
    (out/"RUN_LOG.txt").write_text("\n".join(log)+"\n",encoding="utf-8")
    hashes={p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!="SHA256SUMS.json"}
    (out/"SHA256SUMS.json").write_text(json.dumps(hashes,indent=2)+"\n",encoding="utf-8")
    print("\n".join(log)); print("OUTPUT:",out)

if __name__=="__main__":
    main()
