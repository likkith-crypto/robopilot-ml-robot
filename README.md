# RoboPilot

**ML obstacle avoidance for a virtual mobile robot.** A decision tree learns movement decisions from simulated sensor examples. Open the offline demo, inspect the learned decision path, and compare the model with its rule-based teacher.

## Quick start

1. Download or clone the repository.
2. Open **`index.html`** in Chrome, Edge, or Firefox.
3. Click **Start simulation**. Change the map seed to explore different layouts.
4. Switch between **ML decision tree**, **Rule-based teacher**, and **Manual control**.
5. In manual mode, click the arena, then use Up/Left/Right or W/A/D. Space pauses. Export run CSV downloads telemetry from the current run.

No hardware, server, API key, model download, or third-party Python package is required. If your browser restricts local files, run `python serve.py` and open `http://localhost:8000`.

## What makes this machine learning?

`train.py` generates labelled sensor data, learns a CART-style decision tree by minimizing Gini impurity, selects maximum depth using validation maps, and evaluates a held-out test set. The browser follows **the trained tree in `models/policy.json`**, embedded into `index.html`. Teacher rules do not choose actions in ML mode. The implementation uses the Python standard library so a beginner can read every part of training and inference.

This is supervised imitation learning / behaviour cloning. It is **not reinforcement learning**, SLAM, destination navigation, or a hardware experiment. The contribution is an understandable educational implementation, not a new learning algorithm.

## Inputs and actions

- Three ideal ray sensors: left (-45 degrees), front, right (+45 degrees).
- Derived feature: left distance minus right distance.
- Distances use pixels, with a 140 px range.
- Actions: forward 3 px, turn left 0.18 rad in place, turn right 0.18 rad in place.
- Arena: 800 x 500 px. Robot radius: 12 px. Obstacles: seven circles.
- Physics rejects intersecting forward moves and records each rejected command as a contact attempt. It does not select an alternate action.

## Reproduce the experiment

Requires Python 3.10 or newer. No `pip install` step is needed.

```sh
python train.py
python -m unittest discover -s tests -v
node tests/test_browser.cjs  # optional, requires Node.js
```

Training recreates `data/*.csv`, `models/policy.json`, `results/metrics.json`, and the self-contained `index.html`. Modify `web_template.html` when changing the interface, then retrain. The training run is deterministic for a given Python version and source.

## Evaluation protocol

| Split | Map seeds | Examples |
| --- | --- | ---: |
| Train | 0-59 | 10,800 |
| Validation | 60-74 | 2,700 |
| Test | 75-94 | 3,600 |

Each map contributes 180 random valid robot poses. Different splits never share a map seed. Candidate depths are 3, 5, 7 and 9. Validation macro F1 chooses depth, with ties favouring a smaller tree. The training data alone fits the final tree. Test results never select hyperparameters.

### Recorded results

| Metric | Result |
| --- | ---: |
| Selected maximum depth | 3 |
| Held-out action accuracy | 99.9722% |
| Held-out macro F1 | 0.999437 |
| Correct action predictions | 3,599 / 3,600 |
| ML collision-free runs | 20 / 20 |
| ML contact attempts | 0 |
| ML mean travelled distance | 1,651.8 px |
| Teacher mean travelled distance | 1,651.2 px |
| Always-forward mean travelled distance | 179.1 px |

Rollouts use the 20 test maps for 600 commands per map, with identical initial conditions for all policies. Always-forward generated 10,806 rejected commands in total. This counts repeated blocked commands, not 10,806 separate physical crash events. See `results/metrics.json` for the full confusion matrix, validation scores and class counts.

The high action accuracy is expected because a small tree can closely reproduce this simple teacher. It does not demonstrate robustness to sensor noise or real environments. The teacher is an imitation reference, not a competitor the model claims to beat.

## Important limits

- Synthetic, noise-free circular obstacles only. No real sensor dataset or hardware validation.
- The policy avoids obstacles locally. It has no destination, map building, memory, reverse action or guarantee against cycling or getting stuck.
- Random pose evaluation differs from the states a policy visits during a run. Closed-loop rollouts complement the classification score.
- The browser uses a separate seeded pseudo-random generator from Python. Its maps are for interactive exploration; the recorded benchmark uses Python maps and initial poses.
- Training leaf purity is a descriptive statistic, **not calibrated confidence or probability of safety**.

## Files

| Path | Purpose |
| --- | --- |
| `index.html` | Offline interactive demo with embedded trained model |
| `web_template.html` | Interface source used when retraining |
| `core.py` | Geometry, sensors, physics, tree learning and metrics |
| `train.py` | Data generation, model selection and evaluation |
| `serve.py` | Optional local web server |
| `models/policy.json` | Trained model and feature schema |
| `data/*.csv` | Generated train, validation and test examples |
| `results/metrics.json` | Measured benchmark results |
| `tests/` | Geometry, learning and JavaScript inference checks |
| `docs/` | Project report, presentation and viva guide |

## GitHub upload

Create an empty repository named `robopilot-ml-robot`, then run these commands inside this project folder. Replace `YOUR_USERNAME` with your own account.

```sh
git init
git add .
git commit -m "Add RoboPilot ML obstacle avoidance simulator"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/robopilot-ml-robot.git
git push -u origin main
```

Alternatively use GitHub's **Add file > Upload files** after extracting the ZIP. Upload the contents of this folder so `index.html` and `README.md` are at the repository root. To host the demo, enable GitHub Pages from `main` and `/ (root)` in repository settings. Pages availability depends on repository visibility and your GitHub plan. Do not upload the ZIP as your only source file.

## References and attribution

- Ross, S., Gordon, G., and Bagnell, D. (2011). *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*. PMLR 15:627-635. https://proceedings.mlr.press/v15/ross11a.html. Background on policy-induced distribution shift. RoboPilot does not implement DAgger.
- Stanford HAI. *What is a Decision Tree?* https://hai.stanford.edu/ai-definitions/what-is-a-decision-tree
- Dataset: generated by this repository's simulator. No externally sourced training data.
- Implementation prepared with AI assistance. Review and understand the code before presenting it. MIT license.
