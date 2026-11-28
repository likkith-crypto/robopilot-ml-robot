"""Generate data, select depth on validation maps and evaluate unseen maps."""
import csv
import hashlib
import json
from pathlib import Path
import platform
from core import ACTIONS, FEATURES, dataset, train_tree, classification, predict, rollout, expert

ROOT = Path(__file__).resolve().parent

def main():
    for name in ['data','models','results']: (ROOT/name).mkdir(exist_ok=True)
    split = {'train':list(range(60)), 'validation':list(range(60,75)), 'test':list(range(75,95))}
    sets = {name:dataset(seeds) for name,seeds in split.items()}
    for name, rows in sets.items():
        with (ROOT/'data'/f'{name}.csv').open('w',newline='') as file:
            w = csv.writer(file); w.writerow(['map_seed']+FEATURES+['action'])
            w.writerows([seed]+v+[ACTIONS[y]] for seed,v,y in rows)
    candidates = []
    trees = {}
    for depth in (3,5,7,9):
        tree = train_tree(sets['train'],depth)
        trees[depth] = tree
        scores = classification(tree,sets['validation'])
        candidates.append({'depth':depth,**scores})
    chosen = max(candidates,key=lambda c:(c['macro_f1'],-c['depth']))['depth']
    tree = trees[chosen]
    model = {'algorithm':'CART-style decision tree','features':FEATURES,
             'actions':ACTIONS,'max_depth':chosen,'min_leaf':12,'tree':tree}
    model_text = json.dumps(model,indent=2)
    (ROOT/'models'/'policy.json').write_text(model_text,encoding='utf-8')
    test = classification(tree,sets['test'])
    majority = max(range(3),key=lambda k:sum(r[2]==k for r in sets['train']))
    evaluation = {
        'python':platform.python_version(),'seed_split':split,
        'sample_counts':{k:len(v) for k,v in sets.items()},
        'class_counts':{k:{ACTIONS[i]:sum(r[2]==i for r in rows) for i in range(3)} for k,rows in sets.items()},
        'validation_candidates':candidates,'chosen_depth':chosen,'test':test,
        'majority_baseline_accuracy':sum(r[2]==majority for r in sets['test'])/len(sets['test']),
        'rollouts':{
            'ML':rollout(lambda v:predict(tree,v)[0],split['test']),
            'Expert':rollout(expert,split['test']),
            'Always forward':rollout(lambda v:0,split['test'])},
        'model_sha256':hashlib.sha256(model_text.encode()).hexdigest(),
        'limits':'Synthetic simulation only. Labels come from a rule-based teacher. No hardware validation. Leaf purity is not calibrated confidence.'}
    (ROOT/'results'/'metrics.json').write_text(json.dumps(evaluation,indent=2),encoding='utf-8')
    template = (ROOT/'web_template.html').read_text(encoding='utf-8')
    (ROOT/'index.html').write_text(template.replace('__MODEL_JSON__',json.dumps(model)).replace('__METRICS_JSON__',json.dumps(evaluation)),encoding='utf-8')
    print(json.dumps({'chosen_depth':chosen,'test':test,'rollouts':evaluation['rollouts']},indent=2))

if __name__ == '__main__': main()
