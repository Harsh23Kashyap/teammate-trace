# Teammate Trace — prospective extension protocol

## Source boundary
Full ICLR 2025 paper read, 18 pages/1,040 layout lines. Author repository pin `8e7513a71b38b6afc4006a618bfdbc0b12afe6fe`. No trained policy, inverse or field checkpoint found in tracked inventory. The original scenario loads missing `/root/targfupdate/score_wolf2.pt` and `score_wall2_fc.pt`. Unmodified actor failures and three isolated preparation repairs are preserved separately. They are not main-study outcomes.

This study trains the released `InverseNet_Landmark` from scratch for a supervised, authored goal-inference task and uses the unmodified released `World` physics. It does NOT reproduce MAPPO training, the learned gradient fields, paper attention-weight ground truth, paper rewards or human experiments. Relative goal coordinates are embedded as the first two of 32 input features, with the other 30 zero; the other-agent input is empty and the wall input zero. Five action features contain the observed force's two components followed by three zeros. Labels are authored intended landmark goals, not the original paper's learned attention weights.

## Question
Does accumulating four past observations improve a focal teammate's distinct-landmark choice relative to one past observation? How does that compare with a control that knows the motion/noise generator?

## Frozen inputs
Train:8,192 independent three-goal examples, seed100001. Validation:1,024 examples, seed200001, reported only, no early stopping or hyperparameter choice. Uniform positions within±.65; goals within±.7 separated by>.22. Each example's intended goal is uniform, control force is its normalized displacement plus independent Gaussian component noise with sigma .25 or .75. Complete inputs generated and committed before model scoring.

Evaluation:96 authored scenes =3/4/6goals ×noise .25/.75 ×16seeds. Each scene has goal_count−1 teammates with distinct hidden intended goals and one focal agent. Teammates move for four observed nativeWorld steps. World dt .1,damping .25,unitmass,maxspeed1.3,collision disabled,no walls or communications. The observed actions are actual forces before each step. Focal agent stays still during observation. This isolates inference; it is not the original collision-enabled MPE scenario.

For every possible focal goal, precompute a120-step nativeWorld rollout after observation. All agents follow fixed PD control `4*(target-position)-2*velocity`, with no additional noise. This is a scripted controller, not a learned/RL policy. Rollouts and inputs are frozen before model training. Downstream score: number of distinct intended goals after focal choice; also count uniquely occupied final landmarks within .08 by exact maximum bipartite matching. Render actual saved trajectories.

## Learning and arms
Four fresh seeds11/23/37/53; CPU PyTorch2.2.2,one thread,deterministic algorithms. Released unmodified InverseNet_Landmark, input/hidden/dk32. Adam learning rate .001,500steps,batch128,seeded uniform training indices. Train negative log probability of target landmark after renormalizing the network's landmark-token attention. No auxiliary actor or pretrained field. Save complete weights as JSON and loss history. No tuning after outcomes.

Arms on the same trained model/scene:
1. Last-frame learned goal probabilities.
2. Four-frame learned: sum log goal probabilities over all four past frames, then softmax, uniform prior.
3. Four-frame known-generator control: sum Gaussian action likelihoods for normalized goal displacements, using the scene's known sigma. This is privileged knowledge of the authored generator; report it explicitly.
4. Nearest goal, no teammate inference.
5. Oracle unoccupied goal using hidden intentions.

For inferred arms choose the goal maximizing product over teammates of (1−predicted goal probability), tie by smaller focal distance then goal index. Clamp log inputs at1e−12. No hidden goal labels enter learned/control selection. Native physics rollouts depend only on frozen choice and source dynamics.

## Outcomes and validation
Primary: four-frame minus last-frame distinct-intended-goal count across384model-seed/scene pairs. Report wins/ties/losses and all seeds/scenes; these are a finite authored census, not independent population draws. Secondary goal inference accuracy, terminal matching coverage, comparisons with known-generator/nearest/oracle, and variable goal counts. No claim that temporal pooling improves the original paper's trained agents.

Independent checker must reconstruct saved network inference with NumPy from JSON weights, verify every inference probability, choice and score, and replay all frozen nativeWorld observations/rollouts with independent Euler dynamics including damping,speed clipping and boundary clipping. It does not reimplement original MARL training. Fresh full training/evaluation must reproduce saved scientific JSON bytes. Preserve failures, stop rather than alter seeds/budget/inputs after outcomes. No GPU, network model API, outreach or untrusted checkpoint deserialization.
