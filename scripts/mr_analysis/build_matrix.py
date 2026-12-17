"""
Build a probe x sample expression matrix from GSE16879 (E-GEOD-16879)
GCOS-normalized per-sample tables. No probe->gene mapping here (done in map_probes.py).

24 UC colon biopsies taken BEFORE first infliximab infusion:
  8 responders (R), 16 non-responders (NR).
"""
import os, json
HERE=os.path.dirname(os.path.abspath(__file__))
SAMP=os.path.join(HERE,"data","samples")

samples=json.load(open(os.path.join(HERE,"data","uc_samples.json")))
mat=None
probes=None
cols=[]
for s in samples:
    f=os.path.join(SAMP,s["gsm"]+".txt")
    id_ref=[]; val=[]
    with open(f,encoding="utf-8",errors="replace") as fh:
        header=fh.readline()
        for line in fh:
            parts=line.rstrip("\n").split("\t")
            if len(parts)<2: continue
            id_ref.append(parts[0]); val.append(float(parts[1]))
    if probes is None:
        probes=id_ref
        mat=[[] for _ in probes]
    if len(id_ref)!=len(probes):
        raise RuntimeError(f"{s['gsm']} has {len(id_ref)} probes, expected {len(probes)}")
    for i,v in enumerate(val): mat[i].append(v)
    cols.append(f"{s['gsm']}_{s['label']}")

print("matrix: %d probes x %d samples"%(len(probes),len(cols)))
import statistics
print("value range: %.2f - %.2f"%(min(min(r) for r in mat),max(max(r) for r in mat)))
# save in compact form: probes as first column, sample labels as header
out=os.path.join(HERE,"data","expression_matrix.tsv")
with open(out,"w",encoding="utf-8") as fh:
    fh.write("ID_REF\t"+"\t".join(cols)+"\n")
    for p,row in zip(probes,mat):
        fh.write(p+"\t"+"\t".join(f"{v:.2f}" for v in row)+"\n")
print("saved",out)
json.dump({"probes":len(probes),"samples":cols},open(os.path.join(HERE,"data","matrix_meta.json"),"w"),indent=1)
