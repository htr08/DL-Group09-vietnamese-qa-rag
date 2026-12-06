#!/usr/bin/env python3
"""Tính hai kịch bản nhãn rà soát; không ghi đè nhãn hoặc điểm mô hình."""
import argparse,json
from pathlib import Path
import pandas as pd
from recalculate_week5_review import classify

def calculate(df,findings):
    before=df.copy(deep=True); after=df.copy(deep=True)
    proposed=findings.loc[findings.proposed_model_verdict.eq("reconsider_wrong")]
    assert len(proposed)==15 and proposed.question_id.nunique()==15
    for _,r in proposed.iterrows():
        ix=after.index[after.question_id.eq(r.question_id)]
        assert len(ix)==1 and after.loc[ix,"question_type"].eq("NoAns").all()
        assert after.loc[ix,"gold_final_verdict"].eq("CẦN SỬA").all()
        for m in r.models.split(";"):
            assert m in ("phobert","xlmr") and after.loc[ix,m+"_final_verdict"].eq("ĐÚNG").all()
            after.loc[ix,m+"_final_verdict"]="SAI"
        assert r.proposed_gold_verdict=="reconsider_valid"
        after.loc[ix,"gold_final_verdict"]="HỢP LỆ"
    results=[]
    for model,pfx in [("PhoBERT","phobert"),("XLM-R","xlmr")]:
        for name,d in [("revision_1",before),("15_noans_proposals",after)]:
            w=d.design_weight; correct=d[pfx+"_final_verdict"].eq("ĐÚNG")
            eligible=d[pfx+"_final_verdict"].eq("SAI")&d.gold_final_verdict.eq("HỢP LỆ")
            cats=d.apply(lambda r:classify(r,model),axis=1)
            fa=cats.eq("Trả lời khi không có đáp án (False Answer)")
            fr=cats.eq("Từ chối dù có đáp án (False Refusal)")
            assert not (eligible & cats.eq("Cần rà soát taxonomy/answerability")).any()
            results.append(dict(model=model,scenario=name,correct_n=int(correct.sum()),correct_weighted_pct=float(w[correct].sum()/w.sum()*100),eligible_error_n=int(eligible.sum()),false_answer_n=int(fa.sum()),false_answer_weighted_pct=float(w[fa].sum()/w[eligible].sum()*100),false_refusal_n=int(fr.sum()),false_refusal_weighted_pct=float(w[fr].sum()/w[eligible].sum()*100),answerability_weighted_pct=float(w[fa|fr].sum()/w[eligible].sum()*100)))
    return pd.DataFrame(results)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",required=True);p.add_argument("--findings",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    d=calculate(pd.read_csv(a.input,encoding="utf-8-sig"),pd.read_csv(a.findings,encoding="utf-8-sig"))
    out=Path(a.out);assert not out.exists(),"Không ghi đè kết quả";d.to_csv(out,index=False,encoding="utf-8-sig",lineterminator="\n");print(d.to_string(index=False))
