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
  for (const id of [
    "temporal",
    "single",
    "known_motion",
    "nearest",
    "oracle",
    "frame",
    "next",
    "restart",
    "play",
  ])
    $(id).disabled = !value;
}
function model() {
  return data.models.find((r) => r.seed === seed);
}
function draw() {
  if (!data) return;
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
  const labels = [];
  s.goals.forEach((p, i) => {
    el("circle", {
      cx: p[0],
      cy: -p[1],
      r: 0.065,
      class: i === score.choice ? "goal chosen" : "goal",
    });
    labels.push({ x: p[0], y: -p[1], label: `G${i + 1}` });
  });
  positions.forEach((p, i) => {
    el("circle", {
      cx: p[0],
      cy: -p[1],
      r: i === 0 ? 0.05 : 0.036,
      class: i === 0 ? "focal" : "peer",
    });
    labels.push({ x: p[0], y: -p[1], label: i === 0 ? "You" : `T${i}` });
  });
  placeLabels(svg, labels, el);
  $("trajectory-text").textContent =
    `Saved native frame ${frame} of 120. Focal agent at (${positions[0][0].toFixed(3)}, ${positions[0][1].toFixed(3)}). Selected goal G${score.choice + 1}. Trails show elapsed saved motion.`;
  $("next").disabled = frame === 120;
  $("restart").disabled = frame === 0;
  $("position-caption").textContent =
    `Native frame ${frame} of 120; coordinates rounded to three decimals`;
  $("position-rows").replaceChildren(
    ...[
      ...s.goals.map((p, i) => [`G${i + 1}`, "Landmark", p]),
      ...positions.map((p, i) => [
        i === 0 ? "You" : `T${i}`,
        i === 0 ? "Focal agent" : "Teammate",
        p,
      ]),
    ].map(([name, kind, p]) => {
      const tr = document.createElement("tr"),
        th = document.createElement("th");
      th.scope = "row";
      th.textContent = name;
      tr.append(th);
      for (const value of [kind, p[0].toFixed(3), p[1].toFixed(3)]) {
        const td = document.createElement("td");
        td.textContent = value;
        tr.append(td);
      }
      return tr;
    }),
  );
  $("frame").value = String(frame);
  $("frame-label").textContent = `Frame ${frame} / 120`;
  $("frame").setAttribute("aria-valuetext", `Native frame ${frame} of 120`);
}
function render() {
  if (!data) return;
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
async function load(focusTarget) {
  const request = ++serial;
  stop();
  ready(false);
  data = undefined;
  if ($("retry").getAttribute("aria-disabled") !== "true") $("retry").hidden = true;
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
    focusTarget?.focus({ preventScroll: true });
    $("status").textContent =
      `Scene ${data.scene.id} of 96 · ${data.scene.goals.length} landmarks · force noise ${data.scene.sigma} · evidence verified.`;
  } catch (e) {
    if (request !== serial) return;
    $("status").textContent =
      `Cannot open this scene: ${e.message}. Playback and export are unavailable.`;
    $("retry").hidden = false;
  }
}
$("scene").onchange = () => load($("scene"));
$("seed").onchange = () => {
  if (!data) return;
  seed = Number($("seed").value);
  stop();
  frame = 0;
  render();
};
for (const key of Object.keys(names))
  $(key).onclick = () => {
    if (!data) return;
    stop();
    method = key;
    frame = 0;
    render();
  };
$("frame").oninput = () => {
  if (!data) return;
  stop();
  frame = Number($("frame").value);
  draw();
};
$("next").onclick = () => {
  if (!data) return;
  stop();
  frame = Math.min(120, frame + 1);
  draw();
};
$("restart").onclick = () => {
  if (!data) return;
  stop();
  frame = 0;
  draw();
};
$("play").onclick = () => {
  if (!data) return;
  if (timer) {
    stop();
    return;
  }
  if (motion.matches) {
    motionNote();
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
function motionNote() {
  $("motion-note").textContent = motion.matches
    ? "Reduced motion is enabled. Use Next frame or the slider to inspect the saved positions."
    : "Playback steps through saved native positions. It does not run a new model or interpolate a new trajectory.";
}
motion.addEventListener("change", () => {
  stop();
  motionNote();
});
motionNote();
$("retry").onclick = async () => {
  const retry = $("retry");
  if (retry.getAttribute("aria-disabled") === "true") return;
  retry.setAttribute("aria-disabled", "true");
  try {
    if (index) await load();
    else await start();
    if (data) {
      if (document.activeElement === retry) $("scene").focus({ preventScroll: true });
      retry.hidden = true;
    }
  } finally {
    retry.removeAttribute("aria-disabled");
  }
};
$("theme").onclick = () => {
  $("theme").textContent = document.body.classList.toggle("dark")
    ? "Light view"
    : "Dark view";
};
$("export").onclick = () => {
  if (!data || $("export").disabled) return;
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
async function start(focusTarget) {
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
            load(b);
          };
          return b;
        }),
    );
    await load(focusTarget);
  } catch (e) {
    $("status").textContent = `Cannot load evidence index: ${e.message}`;
    $("retry").hidden = false;
  }
}
function placeLabels(svg, labels, el) {
  const scale =
    Math.min(
      svg.getBoundingClientRect().width,
      svg.getBoundingClientRect().height,
    ) / 2.24;
  const occupied = [],
    edge = 1.1,
    gap = 3 / scale;
  for (const label of labels) {
    const text = el(
      "text",
      { x: 0, y: 0, "text-anchor": "middle", "dominant-baseline": "middle" },
      label.label,
    );
    text.style.fontSize = `${14 / scale}px`;
    const box = text.getBBox(),
      width = box.width,
      height = box.height;
    const choices = [];
    for (const radius of [16, 28, 40, 52, 64, 80])
      for (let i = 0; i < 16; i++) {
        const angle = (i * Math.PI) / 8;
        const x = Math.max(
          -edge + width / 2,
          Math.min(
            edge - width / 2,
            label.x + (radius / scale) * Math.cos(angle),
          ),
        );
        const y = Math.max(
          -edge + height / 2,
          Math.min(
            edge - height / 2,
            label.y + (radius / scale) * Math.sin(angle),
          ),
        );
        const candidate = {
          x: x - width / 2 - gap / 2,
          y: y - height / 2 - gap / 2,
          width: width + gap,
          height: height + gap,
        };
        const overlap = occupied.reduce(
          (sum, b) =>
            sum +
            Math.max(
              0,
              Math.min(candidate.x + candidate.width, b.x + b.width) -
                Math.max(candidate.x, b.x),
            ) *
              Math.max(
                0,
                Math.min(candidate.y + candidate.height, b.y + b.height) -
                  Math.max(candidate.y, b.y),
              ),
          0,
        );
        const obstruction = labels.reduce(
          (sum, p) =>
            sum +
            Number(
              p.x > candidate.x &&
                p.x < candidate.x + candidate.width &&
                p.y > candidate.y &&
                p.y < candidate.y + candidate.height,
            ),
          0,
        );
        choices.push({
          x,
          y,
          candidate,
          score:
            overlap * 1e6 +
            obstruction * 100 +
            Math.hypot(x - label.x, y - label.y),
        });
      }
    choices.sort((a, b) => a.score - b.score);
    const best = choices[0];
    occupied.push(best.candidate);
    const guide = el("line", {
      x1: label.x,
      y1: label.y,
      x2: best.x,
      y2: best.y,
      class: "label-guide",
    });
    svg.insertBefore(guide, text);
    text.setAttribute("x", best.x - box.x - width / 2);
    text.setAttribute("y", best.y - box.y - height / 2);
  }
}
new ResizeObserver(() => {
  if (data && !$("workspace").hidden) draw();
}).observe($("map"));
start();
