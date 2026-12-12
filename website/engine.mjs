export function pick(probs, scene) {
  const score = scene.goals.map((_, j) =>
    probs.reduce((sum, row) => sum + Math.log(Math.max(1 - row[j], 1e-12)), 0),
  );
  return scene.goals
    .map((g, j) => ({
      j,
      s: score[j],
      d: Math.hypot(
        g[0] - scene.rollout_start[0][0],
        g[1] - scene.rollout_start[0][1],
      ),
    }))
    .sort((a, b) => b.s - a.s || a.d - b.d || a.j - b.j)[0].j;
}
export function coverage(points, goals) {
  const assigned = new Map();
  function visit(i, seen) {
    for (let j = 0; j < goals.length; j++) {
      if (
        seen.has(j) ||
        Math.hypot(points[i][0] - goals[j][0], points[i][1] - goals[j][1]) >
          0.08
      )
        continue;
      seen.add(j);
      if (!assigned.has(j) || visit(assigned.get(j), seen)) {
        assigned.set(j, i);
        return true;
      }
    }
    return false;
  }
  return points.reduce((sum, _, i) => sum + Number(visit(i, new Set())), 0);
}
export function verify(data) {
  for (const r of data.models) {
    for (const [name, p] of [
      ["single", r.frame_probabilities[3]],
      ["temporal", r.temporal_probabilities],
      ["known_motion", r.known_probabilities],
    ])
      if (pick(p, data.scene) !== r.scores[name].choice)
        throw Error("Goal choice disagrees with recorded evidence");
    for (const score of Object.values(r.scores))
      if (
        coverage(data.scene.rollouts[score.choice].at(-1), data.scene.goals) !==
        score.terminal_coverage
      )
        throw Error("Terminal coverage disagrees with recorded evidence");
  }
  return true;
}
