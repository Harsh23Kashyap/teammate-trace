# Teammate Trace

A supervised inverse-network experiment and native-trajectory inspector following *Inverse Attention Agents for Multi-Agent Systems*, Long, Li, Zhao, Gao and Terzopoulos, ICLR 2025.

[Trajectory desk](https://harsh23kashyap.github.io/teammate-trace/) · [Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/07c7ea6b89aa8381a8bc927e70d67fe0-Abstract-Conference.html) · [Protocol](PROTOCOL.md) · [Findings](FINDINGS.md) · [Secondary outcomes](results/secondary.json)

Four-observation planning improves landmark coverage in 90 of 384 model-seed/scene comparisons, ties in 276 and loses in 18. Full coverage: single observation 201; four observations 273; known-generator control 304; nearest goal 68; hidden-intention oracle 384. These are 96 authored scenes evaluated with four newly trained models, not independent population draws or original-paper performance.

The application replays actual saved native positions. It supports all 96 scenes, four model seeds, five planning methods, frame stepping and finite playback, goal distributions, regression navigation and JSON export. Playback stops when the map leaves view; reduced-motion users can step manually. Evidence files are hash checked and choices/terminal coverage are verified before controls are enabled.

## What was actually run

The unmodified released `InverseNet_Landmark` is trained from scratch on 8,192 authored goal-inference examples, for a fixed 500 optimizer steps per seed. Validation has 1,024 separate examples and does not select a checkpoint. Its relative-coordinate features and intended-goal labels differ from the paper's learned gradient fields and attention labels. The released `World` supplies physics for four observed steps and every possible 120-step post-choice trajectory. Collisions are disabled, and the post-choice controller is scripted. No MAPPO, original policy checkpoint, learned field, human study, calibrated confidence or general performance claim is made.

The original release's actor integration failures are retained in `results/native-actor-preflight.json` and `results/native-initializer-preflight.json`. Three local-copy preparation repairs are reproducible with `study/prepare_repaired.py`. Those repairs are not used by the supervised study. The author source remains unmodified. The original scenario expects unavailable field checkpoints; the repository's tracked artifact inventory is saved in `SOURCE_INVENTORY.json`.

## Validate saved results

Python 3.12 with NumPy 1.26.4 and Node 22:

```sh
python3 -m pip install numpy==1.26.4
python3 study/check_seals.py
python3 study/check.py
node study/check_site.mjs
python3 -m http.server 4504 --directory website
```

Independent NumPy inference reconstructs 5,120 probability calls from saved JSON weights. Independent dynamics replay checks 235,520 agent steps, all discrete choices and terminal coverage. The public projection check matches 236,192 saved agent positions and 1,920 policy comparisons to the research files. The first checker's unjustified 1e-12 tolerance failed on float32 log aggregation; the failure and numerical correction are preserved. No scientific outputs changed. A fresh complete run reproduced all six output JSON files byte for byte.

## Reproduce training and physics

Native execution was checked on macOS arm64, Python 3.11, CPU PyTorch 2.2.2 and NumPy 1.26.4. Other platforms are unverified.

```sh
sh study/acquire_native.sh
python3.11 -m venv .venv
.venv/bin/pip install torch==2.2.2 numpy==1.26.4 seaborn==0.13.2 absl-py==2.0.0
.venv/bin/python study/run.py results/reproduction
.venv/bin/python study/check.py results/reproduction
```

`study/generate.py` rebuilds the frozen authored inputs and candidate native trajectories. Inputs, protocol, budget, seeds and the initial checker were committed before training at `06ab601` and `a66e2f8`. `study/build_site.py` regenerates website data projections. If presentation data changes intentionally, refresh the index hash embedded in `website/app.js` and the publication manifest; do not overwrite the research seal.

## Accessibility and source attribution

Initial accessibility checks found nested complementary landmarks and a group without a role; both were fixed. Final light/dark automated checks reported zero violations, 40 passes and six SVG contrast incompletes. Keyboard skip, controls, actual export, actual missing-file recovery, 390/800 widths and motion pause were checked. Spoken reader, native 200% zoom and OS reduced-motion emulation remain unverified.

The upstream MAPPO subtree carries the MIT notice reproduced in `THIRD_PARTY_NOTICE.txt`. Source pin and hashes are in `NATIVE_SOURCE.json`. No author PDF, pretrained checkpoint, third-party source tree or native dependency is bundled into the website. Research/model terminology and attribution are retained.
