"""prep.py - normalise every source file once and cache as parquet."""
import argparse, os, sys, time
import polars as pl
sys.path.insert(0, os.path.dirname(__file__))
from normalize import prepare

def read_tsv(path):
    return pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="dataset"); ap.add_argument("--art-dir", default="artifacts")
    a = ap.parse_args(); os.makedirs(a.art_dir, exist_ok=True)
    for split in ("train", "test"):
        for k in (1, 2, 3):
            t = time.time()
            df = read_tsv(os.path.join(a.data_dir, split, f"{split}_source{k}.tsv"))
            out = prepare(df)
            assert out.height == df.height
            out.write_parquet(os.path.join(a.art_dir, f"{split}_s{k}.parquet"))
            print(f"{split} s{k}: {df.height:,} rows in {time.time()-t:.0f}s", flush=True)
