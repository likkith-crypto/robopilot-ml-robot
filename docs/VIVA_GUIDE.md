# RoboPilot viva and demo guide

## A 90-second demonstration

1. Open `index.html`. Explain that the robot and sensors are simulated.
2. Start ML mode. Point out the three sensor rays and the action label.
3. Pause near an obstacle and read the tree's decision path.
4. Change the map seed, then restart. Explain that the model did not memorize a route.
5. Switch to teacher mode. Explain that the teacher generated the labels, while ML mode follows fitted tree thresholds.
6. Show the confusion matrix, then `results/metrics.json` for the closed-loop comparison.
7. Export a run CSV. Finish with the limitations and possible hardware extension.

## Questions and answers

**What is the project objective?**
To demonstrate how a mobile robot can learn a local obstacle-avoidance policy from labelled virtual sensor observations without physical hardware.

**Why does it count as robotics?**
It models a robot's pose, range sensing, discrete actuator commands and repeated feedback control in a simulated environment.

**Why does it count as ML?**
The classifier fits split features and numerical thresholds from training examples. It predicts actions from new sensor readings using the fitted model. The teacher is only used for labels and as a comparison controller.

**Which algorithm is used?**
A CART-style supervised decision tree using weighted Gini impurity. The project implements training directly in Python rather than calling a third-party package.

**What is Gini impurity?**
Gini = 1 - sum(p_k squared), where p_k is a class fraction in a node. Training chooses the split with the smallest weighted impurity in its children.

**Where did the data come from?**
The simulator generated 17,100 examples over 95 seeded maps, using 180 random valid poses per map. A simple rule-based teacher assigned forward, left or right labels.

**How did you prevent data leakage?**
Training, validation and test groups use disjoint map seeds. Only training examples fit the tree. Validation macro F1 selects depth. The held-out test set is evaluated after selection.

**Why is the accuracy so high?**
The labels come from simple threshold rules that a decision tree can represent well. This measures teacher imitation under the simulator assumptions, not general intelligence or real-world safety.

**Does the robot use hard-coded rules?**
Teacher mode does. ML mode traverses a trained tree. Sensor geometry and motion physics are explicit simulator rules. They are not the learned component.

**Is this reinforcement learning?**
No. There is no reward optimization. It is supervised imitation learning.

**What does leaf purity mean?**
It is the fraction of training examples in the reached leaf belonging to its majority action. It is not a calibrated probability that the action is safe.

**What exactly is a collision attempt?**
A forward command that would intersect an obstacle or wall. The physics engine rejects the move. Repeated commands at the same blocked location each count separately.

**Does it reach a destination?**
No. It demonstrates local avoidance and movement. It has no goal planner, memory or mapping, so it can loop.

**What would you improve next?**
Add sensor noise and obstacle shapes, test denser maps, collect examples on the learned policy's trajectories, and compare a small forest. Hardware transfer would require real sensor calibration and new validation.

**What is your contribution?**
An integrated educational prototype with reproducible synthetic data, transparent tree training, an offline interactive demo, separated evaluation maps and documented limitations. The algorithm itself is established.
