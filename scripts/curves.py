"""Export budget-wise micro-F1 and paired, within-seed area contrasts."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.experiments import PAPER
from src.evaluation.aulc import load_seed_curves, aulc

def export(folder):
    runs={}
    for key,spec in PAPER.items():
        path=folder/(spec.checkpoint_names[0]+'.json')
        if not path.exists():
            continue
        state=json.loads(path.read_text(encoding='utf8'))
        if state.get('seed_ids')!=list(range(5)):
            continue
        if any([r['budget'] for r in seed]!=list(range(10,101,10))
               for seed in state['INIT_FOLDS_TEST_LOG'][0]):
            continue
        runs[key]=load_seed_curves(str(path),seeds=list(range(5)))
    if not runs:
        raise SystemExit('Run a full five-seed experiment first.')
    with (folder/'curves.csv').open('w',encoding='utf8',newline='') as f:
        out=csv.writer(f)
        out.writerow(['experiment','budget','mean_percent','sample_sd'])
        for key,run in runs.items():
            for k in range(10):
                values=[run[s][k] for s in range(5)]
                out.writerow([key,(k+1)*10,mean(values),stdev(values)])
    with (folder/'paired.csv').open('w',encoding='utf8',newline='') as f:
        out=csv.writer(f)
        out.writerow(['rasa','comparator','from_budget','seed0','seed1','seed2','seed3','seed4','mean_pp','sample_sd'])
        for key,a in runs.items():
            if PAPER[key].method!='rasa':
                continue
            for other,b in runs.items():
                if other==key or PAPER[other].dataset!=PAPER[key].dataset:
                    continue
                for lower in (40,30,10):
                    diff=[aulc(a[s],lower)-aulc(b[s],lower) for s in range(5)]
                    out.writerow([key,other,lower,*diff,mean(diff),stdev(diff)])

if __name__=='__main__':
    export(ROOT/'results')
