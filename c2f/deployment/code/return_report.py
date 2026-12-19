"""Export compact status/acceptance evidence; leaves scientific outputs in place."""
from pathlib import Path
import argparse,tarfile,time,json
p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);a=p.parse_args()
root=a.root.expanduser().resolve();dest=root/"reports";dest.mkdir(exist_ok=True)
out=dest/("batch_return_"+time.strftime("%Y%m%d_%H%M%S")+".tar.gz")
selected=[root/n for n in ["status.json","outcome.json","binding.json","environment.json","failure.json","manager_error.json","single_gate_acceptance.json"]]
selected+=list((root/"receipts").glob("*.json"))+list((root/"skipped").glob("*.json"))
for folder in (root/"cases").glob("*"):
 if not folder.is_dir():continue
 for pattern in ["status.json","failure.json","finalization.json","case_binding.json","data/physical/*/*/metrics_r03.json","data/labels/*/quality_r03.json"]:
  selected+=list(folder.glob(pattern))
with tarfile.open(out,"w:gz") as t:
 for x in sorted(set(selected)):
  if x.is_file() and x.stat().st_size<4*2**20:t.add(x,arcname=x.relative_to(root).as_posix())
print(out)
