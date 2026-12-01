import pathlib, subprocess, shutil, json, hashlib, tempfile
R=pathlib.Path.cwd(); H=R/'benchmarks/batch/io_connectors/phase2/scaling/corrected'; W=pathlib.Path(tempfile.mkdtemp(prefix='melder-scaling-',dir='/private/tmp'))
meta={'work':str(W),'sources':{}}
for label in ['baseline','candidate']:
 d=W/label;d.mkdir()
 if label=='baseline':
  subprocess.run(f'git archive 4128083 | tar -x -C {d}',shell=True,check=True)
 else:
  paths=subprocess.check_output(['git','ls-files','-co','--exclude-standard','-z']).split(b'\0')
  for raw in paths:
   if not raw:continue
   p=pathlib.Path(raw.decode())
   if p.parts[0] not in ['src','Cargo.toml','Cargo.lock','build.rs','models']:continue
   if p.is_file(): (d/p).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,d/p)
 p=d/('src/cli/run.rs' if label=='baseline' else 'src/batch/files.rs')
 text=p.read_text(); pos=text.index('fn cmd_run_sqlite(' if label=='baseline' else 'fn run_sqlite('); head=text[:pos];tail=text[pos:]
 # Time from SQLite function entry to matching; matching includes graph assignment and evidence enqueue.
 brace=tail.index(') {') if ') {' in tail[:500] else tail.index('{')
 brace=tail.index('{')
 tail=tail[:brace+1]+'\n    let scaling_start = std::time::Instant::now();\n'+tail[brace+1:]
 needle='    let result = match crate::batch::run_batch('
 tail=tail.replace(needle,'    eprintln!("SCALING input {:.9}", scaling_start.elapsed().as_secs_f64());\n    let scaling_match = std::time::Instant::now();\n'+needle,1)
 end=tail.index('\n    };',tail.index(needle))+len('\n    };')
 tail=tail[:end]+'\n    eprintln!("SCALING matching {:.9}", scaling_match.elapsed().as_secs_f64());\n    let scaling_output = std::time::Instant::now();\n'+tail[end:]
 # end at function's last success (different return type baseline)
 nextfn=tail.index('\nfn ',1); body=tail[:nextfn];rest=tail[nextfn:]
 last=body.rfind('\n}')
 # RAII timing covers all output including cleanup, even baseline no explicit return.
 body=body.replace('    let scaling_output = std::time::Instant::now();','    let _scaling_output = ScalingTimer(std::time::Instant::now());',1)
 helper='\nstruct ScalingTimer(std::time::Instant);\nimpl Drop for ScalingTimer { fn drop(&mut self) { eprintln!("SCALING output {:.9}", self.0.elapsed().as_secs_f64()); } }\n'
 patched=head+body+helper+rest;p.write_text(patched)
 diff=subprocess.run(['diff','-u','--label','original','--label','timing-only','/dev/stdin',str(p)],input=text,text=True,capture_output=True).stdout
 (H/(label+'-timing.patch')).write_text(diff)
 target='/tmp/melder-phase2-target-baseline' if label=='baseline' else '/tmp/melder-phase2-target-output-corrected'
 log=(H/(label+'-build.log')).open('w')
 subprocess.run(['cargo','build','--locked','--release','--features','parquet-format','--target-dir',target],cwd=d,stdout=log,stderr=subprocess.STDOUT,check=True)
 binary=W/(label+'-meld');shutil.copy2(pathlib.Path(target)/'release/meld',binary)
 meta['sources'][label]={'source':str(d),'binary':str(binary),'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest()}
 (H/'provenance.json').write_text(json.dumps(meta,indent=2))
print(W)
