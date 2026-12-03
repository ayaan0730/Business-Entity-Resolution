"""verify_outputs.py - independent checks of the two submission files (complements the official validator)."""
import sys

import polars as pl

out_dir, test_dir = sys.argv[1], sys.argv[2]
rd = lambda p: pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False)
s1 = rd(f"{test_dir}/test_source1.tsv")["entity_id"]
valid = pl.concat([rd(f"{test_dir}/test_source2.tsv")["entity_id"], rd(f"{test_dir}/test_source3.tsv")["entity_id"]])
ok = True
lists = {}
for name, col in (("matching_results.tsv", "matched_entity_ids"), ("candidate_pairs.tsv", "candidate_entity_ids")):
    raw = open(f"{out_dir}/{name}", encoding="utf-8").read()
    header = raw.split("\n", 1)[0]
    df = rd(f"{out_dir}/{name}")
    ex = df.with_columns(pl.col(col).fill_null("").str.split(",")).explode(col).filter(pl.col(col) != "")
    checks = {
        "header exact": header == f"source1_entity_id\t{col}",
        "tab separated, 2 columns": df.width == 2,
        "no quotes": '"' not in raw,
        "no CRLF": "\r" not in raw,
        "row count == test S1": df.height == s1.len(),
        "no duplicate S1 rows": df["source1_entity_id"].n_unique() == df.height,
        "every test S1 present (no missing)": s1.is_in(df["source1_entity_id"].implode()).all(),
        "no extra S1 ids": df["source1_entity_id"].is_in(s1.implode()).all(),
        "only S2-/S3- ids": ex[col].str.contains(r"^S[23]-").all(),
        "all ids exist in test S2/S3": ex[col].is_in(valid.implode()).all(),
        "no duplicate id within a list": ex.group_by("source1_entity_id", col).len()["len"].max() in (None, 1),
    }
    lists[name] = ex.rename({col: "id"})
    print(f"== {name}: rows={df.height:,} ids={ex.height:,} ({ex.height / df.height:.2f}/S1) "
          f"empty_rows={(df[col].fill_null('') == '').sum():,}")
    for k, v in checks.items():
        print(f"   {'PASS' if v else 'FAIL'}  {k}")
        ok &= bool(v)
sub = lists["matching_results.tsv"].join(lists["candidate_pairs.tsv"], on=["source1_entity_id", "id"], how="anti").height
print(f"   {'PASS' if sub == 0 else 'FAIL'}  matches subset of candidates (violations={sub})")
ok &= sub == 0
print("ALL CHECKS PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
