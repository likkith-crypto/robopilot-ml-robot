"""Deterministic 2-D robot simulator and a small CART-style classifier.

Only the Python standard library is required. Distances are simulation pixels.
"""
import math
import random
from collections import Counter

WIDTH, HEIGHT, RADIUS, RANGE = 800, 500, 12, 140
ACTIONS = ['forward', 'left', 'right']
FEATURES = ['left', 'front', 'right', 'left_minus_right']

def world(seed):
    rng = random.Random(seed)
    return [(rng.uniform(100, 690), rng.uniform(65, 430), rng.uniform(20, 43)) for _ in range(7)]

def clear(x, y, obstacles, margin=RADIUS):
    return (margin < x < WIDTH-margin and margin < y < HEIGHT-margin
            and all(math.hypot(x-ox, y-oy) > r+margin for ox, oy, r in obstacles))

def pose(seed, obstacles):
    rng = random.Random(seed+90000)
    while True:
        x, y = rng.uniform(30, 770), rng.uniform(30, 470)
        if clear(x, y, obstacles):
            return [x, y, rng.uniform(-math.pi, math.pi)]

def ray(x, y, angle, obstacles):
    dx, dy = math.cos(angle), math.sin(angle)
    hits = [RANGE]
    for boundary in (0, WIDTH):
        if abs(dx) > 1e-10:
            t = (boundary-x)/dx
            if t >= 0: hits.append(t)
    for boundary in (0, HEIGHT):
        if abs(dy) > 1e-10:
            t = (boundary-y)/dy
            if t >= 0: hits.append(t)
    for ox, oy, radius in obstacles:
        vx, vy = x-ox, y-oy
        b = vx*dx+vy*dy
        disc = b*b-(vx*vx+vy*vy-radius*radius)
        if disc >= 0:
            t = -b-math.sqrt(disc)
            if t >= 0: hits.append(t)
    return max(0.0, min(hits))

def sense(p, obstacles):
    x, y, a = p
    values = [ray(x, y, a+d, obstacles) for d in (-math.pi/4, 0, math.pi/4)]
    return values+[values[0]-values[2]]

def expert(v):
    left, front, right, diff = v
    if front < 58:
        return 1 if diff >= 0 else 2
    if left < 27: return 2
    if right < 27: return 1
    return 0

def step(p, action, obstacles):
    x, y, a = p
    if action == 1: return [x, y, a-0.18], False, 0.0
    if action == 2: return [x, y, a+0.18], False, 0.0
    nx, ny = x+3*math.cos(a), y+3*math.sin(a)
    # Contact resolution belongs to the physics engine, not the policy.
    # A rejected forward move counts as a collision attempt in the evaluation.
    if not clear(nx, ny, obstacles): return list(p), True, 0.0
    return [nx, ny, a], False, 3.0

def dataset(seeds, per_map=180):
    rows = []
    for seed in seeds:
        obstacles = world(seed)
        rng = random.Random(seed+100000)
        n = 0
        while n < per_map:
            p = [rng.uniform(14, 786), rng.uniform(14, 486), rng.uniform(-math.pi, math.pi)]
            if not clear(p[0], p[1], obstacles): continue
            values = sense(p, obstacles)
            rows.append((seed, values, expert(values)))
            n += 1
    return rows

def counts(rows):
    c = Counter(r[2] for r in rows)
    return [c[i] for i in range(3)]

def gini(c):
    n = sum(c)
    return 1-sum((v/n)**2 for v in c) if n else 0

def train_tree(rows, max_depth=7, min_leaf=12, depth=0):
    c = counts(rows)
    node = {'counts':c, 'prediction':max(range(3), key=lambda i:c[i])}
    if depth >= max_depth or sum(v > 0 for v in c) == 1 or len(rows) < 2*min_leaf:
        return node
    best_score, best = gini(c), None
    for feature in range(4):
        ordered = sorted(rows, key=lambda r:r[1][feature])
        lc, rc = [0,0,0], c.copy()
        for i in range(len(ordered)-1):
            label = ordered[i][2]
            lc[label] += 1; rc[label] -= 1
            nleft, nright = i+1, len(rows)-i-1
            if nleft < min_leaf or nright < min_leaf: continue
            a, b = ordered[i][1][feature], ordered[i+1][1][feature]
            if a == b: continue
            score = (nleft*gini(lc)+nright*gini(rc))/len(rows)
            if score < best_score-1e-12:
                best_score, best = score, (feature, (a+b)/2)
    if best is not None:
        f, threshold = best
        left = [r for r in rows if r[1][f] <= threshold]
        right = [r for r in rows if r[1][f] > threshold]
        node.update(feature=f, threshold=threshold,
                    left=train_tree(left,max_depth,min_leaf,depth+1),
                    right=train_tree(right,max_depth,min_leaf,depth+1))
    return node

def predict(tree, values):
    path = []
    while 'feature' in tree:
        f, t = tree['feature'], tree['threshold']
        yes = values[f] <= t
        path.append(f'{FEATURES[f]} {"<=" if yes else ">"} {t:.2f}')
        tree = tree['left' if yes else 'right']
    n = sum(tree['counts'])
    return tree['prediction'], max(tree['counts'])/n, path

def classification(tree, rows):
    cm = [[0]*3 for _ in range(3)]
    for _, v, y in rows: cm[y][predict(tree,v)[0]] += 1
    f1s = []
    for k in range(3):
        tp = cm[k][k]
        fp = sum(cm[j][k] for j in range(3))-tp
        fn = sum(cm[k])-tp
        f1s.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
    return {'accuracy':sum(cm[k][k] for k in range(3))/len(rows),
            'macro_f1':sum(f1s)/3,'confusion_matrix':cm,'samples':len(rows)}

def rollout(policy, seeds, steps=600):
    collisions, distance, turns = 0, 0.0, 0
    clean_episodes = 0
    for seed in seeds:
        obstacles = world(seed); p = pose(seed,obstacles); contacts = 0
        for _ in range(steps):
            a = policy(sense(p,obstacles))
            p, collision, travelled = step(p,a,obstacles)
            contacts += int(collision); distance += travelled; turns += int(a != 0)
        collisions += contacts; clean_episodes += int(contacts == 0)
    n = len(seeds)
    return {'maps':n,'steps_per_map':steps,'collision_attempts':collisions,
            'collision_free_maps':clean_episodes,
            'mean_distance_px':round(distance/n,2),
            'turn_fraction':round(turns/(n*steps),4)}
