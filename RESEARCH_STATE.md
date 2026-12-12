# Demetri Terzopoulos — current research state

## Completed

- Official UCLA current-role and original-contact exclusion check saved in the campaign census directory.
- Full ICLR 2025 paper read: 18 pages, 1,040 layout lines, appendices A.1–A.10 and references. Rendered figures have not been visually audited.
- Author implementation acquired at `8e7513a71b38b6afc4006a618bfdbc0b12afe6fe`.
- Read all of `attention.py` (31 lines), `inversenet.py` (212 lines), `tom.py` (256 lines) and `r_actor_critic_tom.py` (633 lines). Other imports were inspected selectively, not exhaustively.
- Tracked model/data inventory contains three synthetic expert dataset files. No trained policy, inverse-attention or gradient-field checkpoint was found in the tracked file inventory or README. This says nothing about unpublished artifacts.
- Native initializer smoke test: declared widths of two, three and five blocks fail because the actual weight matrix has four blocks. Four blocks runs.
- Unmodified actor smoke test stops at `obs = c`, with `NameError`. Before that, import required `absl-py`; the missing dependency was installed in project-local `build/pydeps`, leaving existing environments unchanged.
- Three exact local-copy repairs: reshape observations as in the existing evaluation path; allocate the initializer using its declared input dimension; compute same-type block count rather than hard-code three in the actor constructor.
- Repaired Spread actor executes for two, three and four agents, batch five, with deterministic finite outputs. Forward and evaluate-actions log-probabilities agree. Models are randomly initialized; no task rewards or trained-agent quality are claimed.

## Paper interpretation

The work infers teammate attention from observations and previous actions, then uses the inferred weights to update the focal agent. It already evaluates partial visibility, so a simple radius sweep is not a new extension. It explicitly leaves arbitrary numbers of inferred teammate weights and cross-type inference as future work.

The paper's task rewards, large training runs, pretrained policies, human experiments and reported performance have not been reproduced. Appendix Table 11 contains exceptions to its accompanying blanket best-performance statement; this is a reading observation, not a new experimental result.

## Next work, not yet frozen

1. Inspect and exercise the released observation/environment and gradient-field construction path. Preserve missing artifact and import failures. Do not silently replace trained fields with raw distances and call it the original agent.
2. Design a substantive study of variable teammate availability or count, with an explicit permutation/visibility-aware update mechanism, a strong control and a meaningful coordination outcome. Freeze authored inputs, training budget, seeds, independent evaluation split and failure rules before outcomes.
3. If a reduced or newly trained model is necessary, label it clearly and distinguish it from the paper's trained artifacts. A shape repair alone does not complete this research project. Neither does a random-weight invariance test establish improved cooperation.
4. Independently validate results and reproduce the run before presenting them.
5. Build the interactive application around the actual outcomes, including negative results and a useful task. Complete native UI, responsive, error/export, accessibility and deployment verification.

No public repository or website exists yet. No Gmail, email, Slack or LinkedIn actions were performed. The original 294 remain excluded.
