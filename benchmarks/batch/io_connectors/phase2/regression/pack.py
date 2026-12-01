#!/usr/bin/env python3
"""Losslessly compress durable sorted row snapshots after comparisons finish."""
import gzip
from pathlib import Path
for p in Path(__file__).resolve().parent.glob('*.rows.json'):
    with p.open('rb') as src,gzip.open(str(p)+'.gz','wb',compresslevel=9) as dst:
        import shutil
        shutil.copyfileobj(src,dst)
    p.unlink()
