import { verify } from "./engine.mjs";
const $ = (id) => document.getElementById(id),
  names = {
    temporal: "Four observations",
    single: "One observation",
    known_motion: "Known motion control",
    nearest: "Nearest goal",
    oracle: "Hidden-goal oracle",
  };
let index,
  data,
  seed = 11,
  method = "temporal",
  frame = 0,
  timer = null,
  serial = 0;
const motion = matchMedia("(prefers-reduced-motion: reduce)");
const digest = async (bytes) =>
  Array.from(
    new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
    (b) => b.toString(16).padStart(2, "0"),
  ).join("");
async function read(url, expected) {
  const r = await fetch(url, { cache: "no-cache" });
  if (!r.ok) throw Error(`Evidence returned ${r.status}`);
  const bytes = await r.arrayBuffer();
  if ((await digest(bytes)) !== expected)
    throw Error("Saved evidence hash mismatch");
  return JSON.parse(new TextDecoder().decode(bytes));
}
function stop() {
  if (timer) clearInterval(timer);
  timer = null;
  $("play").textContent = "Play saved rollout";
}
function ready(value) {
  $("workspace").hidden = !value;
  $("seed").disabled = !value;
  $("export").disabled = !value;
}
function model() {
  return data.models.find((r) => r.seed === seed);
}
function draw() {
  const s = data.scene,
    r = model(),
    score = r.scores[method],
    trajectory = s.rollouts[score.choice],
    positions = trajectory[frame],
    svg = $("map"),
    ns = "http://www.w3.org/2000/svg";
  svg.replaceChildren();
  const el = (tag, attrs, text) => {
    const e = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text) e.textContent = text;
    svg.append(e);
    return e;
  };
  el("rect", {
    x: -1,
    y: -1,
    width: 2,
    height: 2,
    rx: 0.035,
    class: "boundary",
  });
  for (let a = 0; a < positions.length; a++)
    el("polyline", {
      points: trajectory
        .slice(0, frame + 1)
        .map((p) => `${p[a][0]},${-p[a][1]}`)
        .join(" "),
      class: a === 0 ? "trail focal-trail" : "trail",
    });
  s.goals.forEach((p, i) => {
    el("circle", {
      cx: p[0],
      cy: -p[1],
      r: 0.065,
      class: i === score.choice ? "goal chosen" : "goal",
    });
    el("text", { x: p[0] + 0.075, y: -p[1] - 0.06 }, `G${i + 1}`);
  });
  positions.forEach((p, i) => {
    el("circle", {
      cx: p[0],
      cy: -p[1],
      r: i === 0 ? 0.05 : 0.036,
      class: i === 0 ? "focal" : "peer",
    });
    el(
      "text",
      { x: p[0] + 0.045, y: -p[1] + 0.075 },
      i === 0 ? "You" : `T${i}`,
    );
  });
  $("trajectory-text").textContent =
    `Saved native frame ${frame} of 120. Focal agent at (${positions[0][0].toFixed(3)}, ${positions[0][1].toFixed(3)}). Selected goal G${score.choice + 1}. Trails show elapsed saved motion.`;
  $("frame").value = String(frame);
  $("frame-label").textContent = `Frame ${frame} / 120`;
  $("frame").setAttribute("aria-valuetext", `Native frame ${frame} of 120`);
}
function render() {
  const s = data.scene,
    r = model(),
    score = r.scores[method],
    n = s.goals.length;
  $("method-name").textContent = names[method];
  $("choice").textContent = `Choose landmark G${score.choice + 1}`;
  $("outcome").textContent =
    `${score.intended_coverage} of ${n} distinct intended goals; ${score.terminal_coverage} of ${n} landmarks occupied at the end.`;
  $("comparisons").replaceChildren(
    ...Object.entries(names).map(([key, name]) => {
      const p = document.createElement("p"),
        label = document.createElement("span"),
        count = document.createElement("strong");
      label.textContent = name;
      count.textContent = `${r.scores[key].terminal_coverage} / ${n}`;
      p.append(label, count);
      return p;
    }),
  );
  $("method-note").textContent =
    method === "known_motion"
      ? "This control knows the authored force generator and its noise level. That information is not available to the learned network."
      : method === "oracle"
        ? "This upper bound reads the hidden teammate goals. It is not a deployable inference method."
        : method === "nearest"
          ? "This control ignores teammate evidence and picks the nearest landmark."
          : "This is a newly trained supervised goal-inference network on authored coordinates, not the paper’s trained agent.";
  const probs =
    method === "single"
      ? r.frame_probabilities[3]
      : method === "temporal"
        ? r.temporal_probabilities
        : method === "known_motion"
          ? r.known_probabilities
          : null;
  $("probabilities").replaceChildren();
  if (probs) {
    probs.forEach((row, i) => {
      const div = document.createElement("div");
      div.className = "prob-row";
      const label = document.createElement("strong");
      label.textContent = `Teammate ${i + 1}`;
      const values = document.createElement("div");
      values.className = "prob-goals";
      row.forEach((p, j) => {
        const span = document.createElement("span");
        span.textContent = `G${j + 1}: ${(100 * p).toFixed(1)}%`;
        values.append(span);
      });
      div.append(label, values);
      $("probabilities").append(div);
    });
  } else
    $("probabilities").textContent =
      "This method uses no inferred goal distribution.";
  for (const key of Object.keys(names))
    $(key).setAttribute("aria-pressed", String(method === key));
  draw();
}
async function load() {
  const request = ++serial;
  stop();
  ready(false);
  $("retry").hidden = true;
  $("status").textContent =
    "Checking native trajectories and inference evidence…";
  try {
    const entry = index.cases[Number($("scene").value)],
      next = await read(entry.file, entry.sha256);
    verify(next);
    if (request !== serial) return;
    data = next;
    frame = 0;
    ready(true);
    render();
    $("status").textContent =
      `Scene ${data.scene.id} of 96 · ${data.scene.goals.length} landmarks · force noise ${data.scene.sigma} · evidence verified.`;
  } catch (e) {
    if (request !== serial) return;
    $("status").textContent =
      `Cannot open this scene: ${e.message}. Playback and export are unavailable.`;
    $("retry").hidden = false;
  }
}
$("scene").onchange = load;
$("seed").onchange = () => {
  seed = Number($("seed").value);
  stop();
  frame = 0;
  render();
};
for (const key of Object.keys(names))
  $(key).onclick = () => {
    stop();
    method = key;
    frame = 0;
    render();
  };
$("frame").oninput = () => {
  stop();
  frame = Number($("frame").value);
  draw();
};
$("next").onclick = () => {
  stop();
  frame = Math.min(120, frame + 1);
  draw();
};
$("restart").onclick = () => {
  stop();
  frame = 0;
  draw();
};
$("play").onclick = () => {
  if (timer) {
    stop();
    return;
  }
  if (motion.matches) {
    $("motion-note").textContent =
      "Reduced motion is enabled. Use Next frame or the slider to inspect the saved positions.";
    return;
  }
  if (frame === 120) frame = 0;
  $("map").scrollIntoView({ block: "center" });
  $("play").textContent = "Pause playback";
  timer = setInterval(() => {
    frame++;
    draw();
    if (frame >= 120) stop();
  }, 80);
};
new IntersectionObserver((entries) => {
  if (!entries[0].isIntersecting) stop();
}).observe($("map"));
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
motion.addEventListener("change", stop);
$("retry").onclick = () => (index ? load() : start());
$("theme").onclick = () => {
  $("theme").textContent = document.body.classList.toggle("dark")
    ? "Light view"
    : "Dark view";
};
$("export").onclick = () => {
  stop();
  const r = model(),
    s = data.scene,
    evidence = {
      study: "Teammate Trace",
      scope:
        "New supervised model, authored scenes and scripted native physics; not original paper policy or calibrated confidence",
      scene: s.id,
      seed,
      method,
      frame,
      goals: s.goals,
      hidden_teammate_goals: s.assigned,
      recorded: r.scores[method],
      positions: s.rollouts[r.scores[method].choice][frame],
      prediction:
        method === "single"
          ? r.frame_probabilities[3]
          : method === "temporal"
            ? r.temporal_probabilities
            : method === "known_motion"
              ? r.known_probabilities
              : null,
      source: location.href,
    };
  const url = URL.createObjectURL(
      new Blob([JSON.stringify(evidence, null, 2) + "\n"], {
        type: "application/json",
      }),
    ),
    a = document.createElement("a");
  a.href = url;
  a.download = `teammate-trace-scene-${s.id}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
async function start() {
  try {
    index = await read(
      "index.json",
      "568fa2d41baec909487b170b5a60f9ff47822f6b82d9a7c9b27c4e0f8109be34",
    );
    $("scene").replaceChildren(
      ...index.cases.map(
        (c, i) =>
          new Option(`${c.id}. ${c.goals} goals · noise ${c.sigma}`, String(i)),
      ),
    );
    $("scene").disabled = false;
    $("regressions").replaceChildren(
      ...index.cases
        .filter((c) => c.regressions)
        .map((c) => {
          const b = document.createElement("button");
          b.textContent = `Scene ${c.id} · ${c.regressions} seed${c.regressions === 1 ? "" : "s"}`;
          b.onclick = () => {
            $("scene").value = String(c.id - 1);
            load();
          };
          return b;
        }),
    );
    await load();
  } catch (e) {
    $("status").textContent = `Cannot load evidence index: ${e.message}`;
    $("retry").hidden = false;
  }
}
start();
