import fs from "node:fs";
import crypto from "node:crypto";
import assert from "node:assert/strict";
import { verify } from "../website/engine.mjs";
const index = JSON.parse(fs.readFileSync("website/index.json")),
  scenes = JSON.parse(fs.readFileSync("study/inputs/scenes.json")),
  records = JSON.parse(fs.readFileSync("results/first/records.json"));
let comparisons = 0,
  positions = 0;
for (const c of index.cases) {
  const body = fs.readFileSync(`website/${c.file}`);
  assert.equal(
    crypto.createHash("sha256").update(body).digest("hex"),
    c.sha256,
  );
  const d = JSON.parse(body);
  assert.deepEqual(d.scene, scenes[c.id - 1]);
  assert.deepEqual(
    d.models,
    records.filter((r) => r.scene === c.id),
  );
  verify(d);
  comparisons += d.models.length * 5;
  positions += d.scene.rollouts.reduce(
    (sum, t) => sum + t.length * t[0].length,
    0,
  );
}
console.log(
  JSON.stringify({
    physical_scenes: index.cases.length,
    policy_comparisons: comparisons,
    saved_agent_positions: positions,
    passed: true,
  }),
);
