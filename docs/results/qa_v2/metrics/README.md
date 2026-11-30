# QA V2 metrics — canonical JSON files

The repository keeps one canonical copy for each byte-identical pair. The run-specific files under each experiment directory are canonical because they remain colocated with that run's predictions and n-best outputs.

| Removed duplicate alias | Canonical file retained | SHA256 |
|---|---|---|
| `../official_checkpoint.json` | `A_v2_phobert_lr5e-5_seed12_nbest20/evaluation_record.json` | `3ef87a9d7f900cd2f1f66bce97e318d5166c18bd2a0efe43aaa84683010cd6ff` |
| `../clean_dev_summary.json` | `A_v2_phobert_lr5e-5_seed12_nbest20/summary.json` | `3420dd142d78c0d72afa7aeeae0c8b7d64fdf1159ea157ac5d92613914be95f2` |
| `xlmr_result.json` | `A_v2_xlmr_lr5e-5_seed12_nbest20/evaluation_record.json` | `8dba8c17b2efa02c7fe9fc7259af07d8a98f6049940c391c84a59640290c69c2` |
| `phobert_noseg_result.json` | `A_v2_phobert_noseg_lr5e-5_seed12_nbest20/evaluation_record.json` | `bdf815dd40feb7c3feb8089774da8690f778b355335c85169690a9d7620cada6` |

The four pairs were compared byte-for-byte before removing the duplicate aliases. The notebook/evidence export may still contain convenience copies in its generated ZIP; the Git repository retains the canonical paths above.
