import json,glob,sys,collections
import numpy as np, pandas as pd
R,ROOT=sys.argv[1],sys.argv[2]
cells=collections.defaultdict(list)
for f in glob.glob(f"{R}/runs/*.json"):
    d=json.load(open(f)); name=d["config"]["name"]
    y=np.array(d["test"]["label"]); L=np.array(d["test"]["leaked"],bool); C=~L
    for lr in ("ft_std","ft_mem"):
        pass
    lr=d.get("learner") or d["config"].get("learner") or ("ft_mem" if "ft_mem" in f else "ft_std")
    p=(np.array(d["pred"]["plus"])==y); m=(np.array(d["pred"]["minus"])==y)
    acc=lambda a,mask: a[mask].mean()
    w=L.mean(); dt=p.mean()-acc(p,C); I=p.mean()-m.mean()
    cells[(name,"ft_mem" if "ft_mem" in f else "ft_std")].append(dict(w=w,delta_test=dt,I=I,LB=acc(p,L)-acc(m,L),S=acc(p,C)-acc(m,C),D=acc(m,L)-acc(m,C),check_error=dt-I,acc_L_minus=acc(m,L)))
ex=pd.read_csv(f"{ROOT}/results/tables/exhibits_cells.csv")
worst=0
for (c,lr),rows in sorted(cells.items()):
    mine=pd.DataFrame(rows).mean()
    e=ex[(ex.config==c)&(ex.learner==lr)].iloc[0]
    diffs={k:abs(mine[k]-e[k]) for k in mine.index}
    worst=max(worst,max(diffs.values()))
    print(f"{c:30s} {lr} n={len(rows):2d} dt={100*mine.delta_test:+.2f}/{100*e.delta_test:+.2f} I={100*mine.I:+.2f}/{100*e.I:+.2f} LB={100*mine.LB:+.2f}/{100*e.LB:+.2f} err={100*mine.check_error:+.2f}/{100*e.check_error:+.2f} maxdiff={max(diffs.values()):.2e}")
print("worst abs diff",worst)
