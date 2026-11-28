import sys
import json
import math
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import *

class SimulatorTests(unittest.TestCase):
    def test_ray_wall(self):
        self.assertAlmostEqual(ray(750,250,0,[]),50)
    def test_ray_circle(self):
        self.assertAlmostEqual(ray(100,100,0,[(160,100,20)]),40)
    def test_collision_resolution(self):
        p=[786,100,0]; nxt,collision,distance=step(p,0,[])
        self.assertTrue(collision); self.assertEqual(nxt,p); self.assertEqual(distance,0)
    def test_turns(self):
        self.assertLess(step([100,100,0],1,[])[0][2],0)
        self.assertGreater(step([100,100,0],2,[])[0][2],0)
    def test_tree_learns_threshold(self):
        rows=[(0,[float(i),0,0,0],int(i>30)) for i in range(60)]
        tree=train_tree(rows,3,min_leaf=2)
        self.assertEqual(classification(tree,rows)['accuracy'],1)
    def test_deterministic_maps_and_data(self):
        self.assertEqual(world(6),world(6))
        self.assertEqual(dataset([6],4),dataset([6],4))
    def test_saved_model_and_disjoint_split(self):
        root=Path(__file__).resolve().parents[1]
        metrics=json.loads((root/'results/metrics.json').read_text())
        groups=[set(v) for v in metrics['seed_split'].values()]
        self.assertFalse(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
        model=json.loads((root/'models/policy.json').read_text())
        self.assertIn(predict(model['tree'],[140,140,140,0])[0],range(3))

if __name__=='__main__': unittest.main()
