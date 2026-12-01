#!/usr/bin/env python3
"""Compile exact candidate dispatcher in isolated minimal crate, then time probe."""
import hashlib,json,shutil,subprocess,tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
source=Path('/tmp/melder-io-final-7qe988on/src/batch/io.rs')
work=Path(tempfile.mkdtemp(prefix='melder-slow-sink-',dir='/tmp'))
(work/'src').mkdir()
shutil.copy2(source,work/'src/io.rs');shutil.copy2(HERE/'slow.rs',work/'src/main.rs')
(work/'Cargo.toml').write_text('[package]\nname="slow_probe"\nversion="0.1.0"\nedition="2024"\n[dependencies]\nthiserror="2"\n')
with (HERE/'slow-build.stdout').open('w') as out,(HERE/'slow-build.stderr').open('w') as err:
    subprocess.run(['cargo','build','--offline','--release','--target-dir',str(work/'target')],cwd=work,stdout=out,stderr=err,check=True)
p=subprocess.run(['/usr/bin/time','-l',str(work/'target/release/slow_probe')],capture_output=True,text=True)
(HERE/'slow-result.json').write_text(json.dumps(dict(work=str(work),source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),exit=p.returncode,stdout=p.stdout,stderr=p.stderr),indent=2)+'\n')
raise SystemExit(p.returncode)
