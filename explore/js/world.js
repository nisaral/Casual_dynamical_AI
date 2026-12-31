(function () {
  const L = {
    stay: "../Calculus%20%26%20Dynamics/1D%20flows/Stability%20%26%20Potential/Flows_on_the_Line.ipynb",
    split: "../Calculus%20%26%20Dynamics/1D%20flows/Bifurcations/Bifurcations.ipynb",
    spiral: "../Calculus%20%26%20Dynamics/2D%20flows/Linear%20system/Linear_Systems.ipynb",
    basin: "../Calculus%20%26%20Dynamics/2D%20flows/Phase_Plane/Phase_Plane.ipynb",
    rhythm: "../Calculus%20%26%20Dynamics/2D%20flows/Limit%20Cycles/Limit_Cycles.ipynb",
    chaos: "../Calculus%20%26%20Dynamics/chaos/Discrete_Maps_Hyperbolic.ipynb",
  };

  AL.register({
    id: "stay", chapter: "world", chapterFull: "I · Geometry of state",
    verb: "World", title: "Stay", nav: "Stay",
    blurb: "Memory is a basin. Nudge the ball; it comes back.",
    lede: "A hidden state is a point sliding on a line. Stability is the slope at a rest point — not a closed-form solution.",
    formula: "dx/dt = r + x − x³    ·    V′ = −f    ·    f′(x*) &lt; 0 is stable",
    link: L.stay,
    render: renderStay,
  });

  AL.register({
    id: "split", chapter: "world", chapterFull: "I · Geometry of state",
    verb: "World", title: "Split", nav: "Split",
    blurb: "Drag r until a well is born or dies. That is a bifurcation.",
    lede: "A hyperparameter can change the number of memories, not just the loss smoothness. Watch a saddle-node: two rest points collide and vanish.",
    formula: "saddle-node · transcritical · pitchfork — qualitative jumps",
    link: L.split,
    render: renderSplit,
  });

  AL.register({
    id: "spiral", chapter: "world", chapterFull: "I · Geometry of state",
    verb: "World", title: "Spiral", nav: "Spiral",
    blurb: "Eigenvalues of A are the health check for a latent SSM.",
    lede: "ẋ = A x in the plane. Sink, saddle, spiral, source. Click to drop a trajectory. This is how you read an SSM matrix.",
    formula: "Re(λ) &lt; 0 forgets safely · Re(λ) &gt; 0 blows up · ±iω oscillates",
    link: L.spiral,
    render: renderSpiral,
  });

  AL.register({
    id: "basin", chapter: "world", chapterFull: "I · Geometry of state",
    verb: "World", title: "Basin", nav: "Basin",
    blurb: "Separatrices are decision boundaries. Guardrails keep you in a well.",
    lede: "Nonlinear 2D: two attractors and a ridge between them. Drop the state on either side. Ambiguous prompts live on the ridge.",
    formula: "ẋ = x − x³    ẏ = −y    ·    separatrix x = 0",
    link: L.basin,
    render: renderBasin,
  });

  AL.register({
    id: "rhythm", chapter: "world", chapterFull: "I · Geometry of state",
    verb: "World", title: "Rhythm", nav: "Rhythm",
    blurb: "A limit cycle is an isolated orbit — a heartbeat, not a rest point.",
    lede: "Van der Pol: for μ &gt; 0 the origin is unstable and a cycle is born (Hopf). Gradient systems cannot oscillate. True chaos needs a third dimension.",
    formula: "ẋ = y    ẏ = μ(1 − x²)y − x",
    link: L.rhythm,
    render: renderRhythm,
  });

  AL.register({
    id: "chaos", chapter: "world", chapterFull: "I · Geometry of state",
    verb: "World", title: "Chaos", nav: "Chaos",
    blurb: "Autoregression is an iterated map. Temperature is a chaos knob (analogy).",
    lede: "x → r x (1 − x). Period doubling, then sensitive dependence. The cobweb is next-token prediction drawn as geometry. Lorenz (3D) sits beside it.",
    formula: "xₙ₊₁ = r xₙ (1 − xₙ)    ·    Lyapunov ≈ ⟨ log |r − 2 r x| ⟩",
    link: L.chaos,
    hoodExtra: "Fractals notebook is the attractor-dimension sequel.",
    render: renderChaos,
  });

  function renderStay(stage, side) {
    const R = AL.room("stay");
    AL.mount(stage, R,
      "<canvas class='play' id='c' width='680' height='280' aria-label='Potential well'></canvas>" +
      "<div class='row'><label class='ctrl'>r = <span id='rv'>0.00</span><input id='r' type='range' min='-1' max='1' step='0.01' value='0'></label>" +
      "<button class='act' id='kick' type='button'>Nudge</button></div><p class='stats' id='st'></p>"
    );
    const canvas = stage.querySelector("#c");
    const ctx = AL.hidpi(canvas, 680, 280);
    let x = -0.25, r = 0, split = false;
    function f(xx) { return r + xx - xx * xx * xx; }
    function V(xx) { return -r * xx - 0.5 * xx * xx + 0.25 * Math.pow(xx, 4); }
    function draw() {
      const g = ctx.g, W = ctx.w, H = ctx.h;
      g.fillStyle = "#fffaf1"; g.fillRect(0, 0, W, H);
      const xMin = -2.2, xMax = 2.2;
      const xs = function (xx) { return ((xx - xMin) / (xMax - xMin)) * W; };
      const vs = [];
      let vMin = Infinity, vMax = -Infinity;
      for (let i = 0; i <= 220; i++) {
        const xx = xMin + (i / 220) * (xMax - xMin);
        const vv = V(xx);
        vs.push([xx, vv]);
        vMin = Math.min(vMin, vv); vMax = Math.max(vMax, vv);
      }
      const ys = function (vv) { return H - 36 - ((vv - vMin) / (vMax - vMin + 1e-6)) * (H - 80); };
      g.beginPath();
      vs.forEach(function (p, i) { if (i === 0) g.moveTo(xs(p[0]), ys(p[1])); else g.lineTo(xs(p[0]), ys(p[1])); });
      g.strokeStyle = "#2a726c"; g.lineWidth = 2.2; g.stroke();
      // flow arrows on the x-axis
      g.strokeStyle = "#c14b3c";
      for (let xx = -2; xx <= 2.01; xx += 0.4) {
        const X = xs(xx), Y = H - 18, s = Math.sign(f(xx)) || 0;
        g.beginPath(); g.moveTo(X, Y); g.lineTo(X + 14 * s, Y); g.stroke();
      }
      g.fillStyle = "#d4a84b";
      g.beginPath(); g.arc(xs(x), ys(V(x)) - 9, 9, 0, Math.PI * 2); g.fill();
      g.fillStyle = "#6a6358"; g.font = "12px Figtree,sans-serif";
      g.fillText("potential V(x)  ·  red ticks = flow on the line", 12, 18);
    }
    const stop = AL.loop(function () {
      x += f(x) * 0.04;
      x = Math.max(-2.2, Math.min(2.2, x));
      draw();
      stage.querySelector("#st").textContent = "x=" + x.toFixed(2) + "  f(x)=" + f(x).toFixed(2) +
        (Math.abs(f(x)) < 0.03 ? "  · resting (memory)" : "  · still flowing");
    });
    stage.querySelector("#r").oninput = function (e) {
      r = Number(e.target.value);
      stage.querySelector("#rv").textContent = r.toFixed(2);
      if (Math.abs(r) > 0.38) { split = true; AL.mark("stay", "A basin is memory"); }
      paintCoach();
    };
    canvas.onpointerdown = function (e) { x = -2.2 + AL.pointerX(canvas, e) * 4.4; };
    stage.querySelector("#kick").onclick = function () { x += 0.4; };
    function paintCoach() {
      AL.coach(side, "What to notice",
        "<p>Stop solving the ODE. Draw arrows. If the slope at a zero is negative, the state is a memory: nudge it, it returns.</p>" +
        "<p>World-model latents need this. Unstable hidden dynamics blow up rollouts.</p>",
        [
          { ok: true, text: "Click the well to drop the ball" },
          { ok: split, text: "Drag |r| past ~0.4 until a second well appears" },
        ]
      );
    }
    paintCoach();
    return stop;
  }

  function renderSplit(stage, side) {
    const R = AL.room("split");
    AL.mount(stage, R,
      "<canvas class='play' id='c' width='680' height='300' aria-label='Bifurcation diagram'></canvas>" +
      "<div class='row'><label class='ctrl'>r = <span id='rv'>0.00</span><input id='r' type='range' min='-1.2' max='1.2' step='0.01' value='0'></label>" +
      "<span class='stats' id='st'></span></div>"
    );
    const canvas = stage.querySelector("#c");
    const ctx = AL.hidpi(canvas, 680, 300);
    let r = 0, seen = false;
    function roots(rr) {
      // x - x^3 + r = 0  => x^3 - x - r = 0
      const out = [];
      for (let x = -2; x <= 2.001; x += 0.002) {
        const f0 = rr + x - x * x * x;
        const f1 = rr + (x + 0.002) - Math.pow(x + 0.002, 3);
        if (f0 === 0 || f0 * f1 < 0) out.push(x);
      }
      return out;
    }
    function draw() {
      const g = ctx.g, W = ctx.w, H = ctx.h;
      g.fillStyle = "#fffaf1"; g.fillRect(0, 0, W, H);
      g.strokeStyle = "#e8dfce";
      g.beginPath(); g.moveTo(40, H / 2); g.lineTo(W - 10, H / 2); g.stroke();
      // diagram of rest points vs r
      g.fillStyle = "#2a726c";
      for (let i = 0; i <= 160; i++) {
        const rr = -1.2 + (i / 160) * 2.4;
        const xs = roots(rr);
        const X = 40 + (i / 160) * (W - 60);
        xs.forEach(function (x) {
          const Y = H / 2 - x * 55;
          const stab = (1 - 3 * x * x) < 0;
          g.fillStyle = stab ? "#2a726c" : "#c14b3c";
          g.fillRect(X, Y, 2.2, 2.2);
        });
      }
      const X0 = 40 + ((r + 1.2) / 2.4) * (W - 60);
      g.strokeStyle = "#d4a84b"; g.beginPath(); g.moveTo(X0, 10); g.lineTo(X0, H - 10); g.stroke();
      g.fillStyle = "#6a6358"; g.font = "12px Figtree,sans-serif";
      g.fillText("teal = stable rest  ·  red = unstable  ·  gold line = your r", 12, 18);
    }
    draw();
    stage.querySelector("#r").oninput = function (e) {
      r = Number(e.target.value);
      stage.querySelector("#rv").textContent = r.toFixed(2);
      const n = roots(r).length;
      stage.querySelector("#st").textContent = n + " rest point(s)";
      if (n !== 3 && n !== 1) { /* */ }
      if (Math.abs(r) > 0.4) { seen = true; AL.mark("split", "A parameter can create or kill a memory"); }
      draw();
      AL.coach(side, "What to notice",
        "<p>Saddle-node: two rest points collide and vanish. Pitchfork: one symmetric rest splits into two choices. Training knobs do this to networks.</p>",
        [{ ok: seen, text: "Cross |r| ≈ 0.38 and watch the count of rest points jump" }]
      );
    };
    AL.coach(side, "What to notice",
      "<p>This picture is the bifurcation diagram of ẋ = r + x − x³. Count the teal dots at your gold line.</p>",
      [{ ok: false, text: "Cross the threshold so the number of wells jumps" }]
    );
    return function () {};
  }

  function renderSpiral(stage, side) {
    const R = AL.room("spiral");
    const presets = {
      sink: { A: [-1, 0, 0, -0.45], name: "sink (stable node)" },
      spiral: { A: [-0.25, -1, 1, -0.25], name: "spiral sink" },
      saddle: { A: [0.8, 0, 0, -1], name: "saddle" },
      center: { A: [0, -1, 1, 0], name: "center (pure imaginary)" },
      source: { A: [0.35, 0, 0, 0.2], name: "source (unstable)" },
    };
    AL.mount(stage, R,
      "<canvas class='play' id='c' width='680' height='320' aria-label='Linear phase plane'></canvas>" +
      "<div class='row' id='presets'></div><p class='stats' id='st'></p>"
    );
    const box = stage.querySelector("#presets");
    Object.keys(presets).forEach(function (k) {
      const b = document.createElement("button");
      b.type = "button"; b.textContent = k; b.dataset.k = k;
      box.appendChild(b);
    });
    const canvas = stage.querySelector("#c");
    const ctx = AL.hidpi(canvas, 680, 320);
    let A = presets.spiral.A.slice();
    let trails = [];
    let used = {};
    function fx(x, y) { return A[0] * x + A[1] * y; }
    function fy(x, y) { return A[2] * x + A[3] * y; }
    function eig() {
      const tr = A[0] + A[3], det = A[0] * A[3] - A[1] * A[2];
      const disc = tr * tr - 4 * det;
      if (disc >= 0) {
        const s = Math.sqrt(disc);
        return [(tr + s) / 2, (tr - s) / 2];
      }
      return [tr / 2, tr / 2];
    }
    function draw() {
      const g = ctx.g, W = ctx.w, H = ctx.h;
      g.fillStyle = "#fffaf1"; g.fillRect(0, 0, W, H);
      const S = 55, cx = W / 2, cy = H / 2;
      function X(x) { return cx + x * S; }
      function Y(y) { return cy - y * S; }
      g.strokeStyle = "#e8dfce";
      g.beginPath(); g.moveTo(0, cy); g.lineTo(W, cy); g.moveTo(cx, 0); g.lineTo(cx, H); g.stroke();
      g.strokeStyle = "#b9cfcb";
      for (let i = -4; i <= 4; i += 0.7) {
        for (let j = -3; j <= 3; j += 0.7) {
          const u = fx(i, j), v = fy(i, j);
          const n = Math.hypot(u, v) + 1e-6;
          g.beginPath();
          g.moveTo(X(i), Y(j));
          g.lineTo(X(i + 0.25 * u / n), Y(j + 0.25 * v / n));
          g.stroke();
        }
      }
      trails.forEach(function (tr) {
        g.beginPath();
        tr.forEach(function (p, i) {
          if (i === 0) g.moveTo(X(p[0]), Y(p[1])); else g.lineTo(X(p[0]), Y(p[1]));
        });
        g.strokeStyle = "#d4a84b"; g.lineWidth = 1.6; g.stroke(); g.lineWidth = 1;
      });
    }
    const stop = AL.loop(function () {
      trails.forEach(function (tr) {
        const p = tr[tr.length - 1];
        const nx = p[0] + fx(p[0], p[1]) * 0.03;
        const ny = p[1] + fy(p[0], p[1]) * 0.03;
        if (Math.hypot(nx, ny) < 6) tr.push([nx, ny]);
        if (tr.length > 400) tr.shift();
      });
      draw();
      const ev = eig();
      stage.querySelector("#st").textContent = "λ ≈ " + ev[0].toFixed(2) + ", " + ev[1].toFixed(2) + "  ·  " + (presetsName());
    });
    function presetsName() {
      for (const k in presets) {
        if (presets[k].A.join() === A.join()) return presets[k].name;
      }
      return "";
    }
    box.onclick = function (e) {
      const b = e.target.closest("[data-k]");
      if (!b) return;
      A = presets[b.dataset.k].A.slice();
      trails = [];
      used[b.dataset.k] = true;
      if (used.saddle && used.spiral) AL.mark("spiral", "Eigenvalues classify latent health");
      paint();
    };
    canvas.onpointerdown = function (e) {
      const x = (AL.pointerX(canvas, e) - 0.5) * (ctx.w / 55);
      const y = (0.5 - AL.pointerY(canvas, e)) * (ctx.h / 55);
      trails.push([[x, y]]);
    };
    function paint() {
      AL.coach(side, "What to notice",
        "<p>Re(λ) &lt; 0 is a healthy SSM memory. Positive real part is a latent that explodes. A saddle is a decision: one direction forgets, one runs away.</p>",
        [
          { ok: !!used.spiral, text: "Click Spiral, then click the plane" },
          { ok: !!used.saddle, text: "Switch to Saddle and drop two starts" },
        ]
      );
    }
    paint();
    return stop;
  }

  function renderBasin(stage, side) {
    const R = AL.room("basin");
    AL.mount(stage, R,
      "<canvas class='play' id='c' width='680' height='320' aria-label='Two basins'></canvas>" +
      "<p class='stats'>Click left of the dashed ridge, then right. Two memories, one choice.</p>"
    );
    const canvas = stage.querySelector("#c");
    const ctx = AL.hidpi(canvas, 680, 320);
    let trails = [];
    let left = false, right = false;
    function fx(x) { return x - x * x * x; }
    function fy(y) { return -y; }
    function draw() {
      const g = ctx.g, W = ctx.w, H = ctx.h;
      g.fillStyle = "#fffaf1"; g.fillRect(0, 0, W, H);
      const S = 90, cx = W / 2, cy = H / 2;
      function X(x) { return cx + x * S; }
      function Y(y) { return cy - y * S; }
      g.setLineDash([6, 6]); g.strokeStyle = "#c14b3c";
      g.beginPath(); g.moveTo(cx, 8); g.lineTo(cx, H - 8); g.stroke();
      g.setLineDash([]);
      g.strokeStyle = "#b9cfcb";
      for (let i = -2.2; i <= 2.2; i += 0.45) {
        for (let j = -1.6; j <= 1.6; j += 0.45) {
          const u = fx(i), v = fy(j);
          const n = Math.hypot(u, v) + 1e-6;
          g.beginPath(); g.moveTo(X(i), Y(j)); g.lineTo(X(i + 0.22 * u / n), Y(j + 0.22 * v / n)); g.stroke();
        }
      }
      g.fillStyle = "#2a726c";
      g.beginPath(); g.arc(X(1), Y(0), 6, 0, 7); g.arc(X(-1), Y(0), 6, 0, 7); g.fill();
      trails.forEach(function (tr) {
        g.beginPath();
        tr.forEach(function (p, i) { if (i === 0) g.moveTo(X(p[0]), Y(p[1])); else g.lineTo(X(p[0]), Y(p[1])); });
        g.strokeStyle = "#d4a84b"; g.stroke();
      });
      g.fillStyle = "#6a6358"; g.font = "12px Figtree,sans-serif";
      g.fillText("dashed = separatrix (decision boundary)", 12, 18);
    }
    const stop = AL.loop(function () {
      trails.forEach(function (tr) {
        const p = tr[tr.length - 1];
        tr.push([p[0] + fx(p[0]) * 0.04, p[1] + fy(p[1]) * 0.04]);
        if (tr.length > 280) tr.shift();
      });
      draw();
    });
    canvas.onpointerdown = function (e) {
      const x = (AL.pointerX(canvas, e) - 0.5) * (ctx.w / 90);
      const y = (0.5 - AL.pointerY(canvas, e)) * (ctx.h / 90);
      trails.push([[x, y]]);
      if (x < 0) left = true; else right = true;
      if (left && right) AL.mark("basin", "Separatrices are decision boundaries");
      AL.coach(side, "What to notice",
        "<p>Guardrails = keep trajectories in a safe basin. A prompt on the ridge is unstable: tiny noise flips the attractor.</p>",
        [
          { ok: left, text: "Drop a start in the left well" },
          { ok: right, text: "Drop a start in the right well" },
        ]
      );
    };
    AL.coach(side, "What to notice",
      "<p>Two teal attractors, a red ridge. The Jacobian at ±1 is a sink; at 0 it is a saddle along x.</p>",
      [{ ok: false, text: "Click both sides of the ridge" }]
    );
    return stop;
  }

  function renderRhythm(stage, side) {
    const R = AL.room("rhythm");
    AL.mount(stage, R,
      "<canvas class='play' id='c' width='680' height='300' aria-label='Van der Pol'></canvas>" +
      "<div class='row'><label class='ctrl'>μ = <span id='mv'>1.0</span><input id='mu' type='range' min='0' max='3' step='0.05' value='1'></label>" +
      "<button class='ghost' id='kick' type='button'>Kick</button></div>"
    );
    const canvas = stage.querySelector("#c");
    const ctx = AL.hidpi(canvas, 680, 300);
    let mu = 1, x = 0.2, y = 0, cycled = false;
    function draw() {
      const g = ctx.g, W = ctx.w, H = ctx.h;
      g.fillStyle = "#fffaf1"; g.fillRect(0, 0, W, H);
      const S = 70, cx = W / 2, cy = H / 2;
      g.strokeStyle = "#e8dfce";
      g.beginPath(); g.moveTo(0, cy); g.lineTo(W, cy); g.moveTo(cx, 0); g.lineTo(cx, H); g.stroke();
      g.fillStyle = "#d4a84b";
      g.beginPath(); g.arc(cx + x * S, cy - y * S, 8, 0, 7); g.fill();
      g.fillStyle = "#6a6358"; g.font = "12px Figtree,sans-serif";
      g.fillText("phase plane (x, y)  ·  isolated cycle when μ > 0", 12, 18);
    }
    const path = [];
    const stop = AL.loop(function () {
      const dx = y;
      const dy = mu * (1 - x * x) * y - x;
      x += dx * 0.02; y += dy * 0.02;
      path.push([x, y]);
      if (path.length > 500) path.shift();
      draw();
      const g = ctx.g, S = 70, cx = ctx.w / 2, cy = ctx.h / 2;
      g.beginPath();
      path.forEach(function (p, i) {
        if (i === 0) g.moveTo(cx + p[0] * S, cy - p[1] * S);
        else g.lineTo(cx + p[0] * S, cy - p[1] * S);
      });
      g.strokeStyle = "#2a726c"; g.stroke();
      if (mu > 0.2 && path.length > 80) {
        const r0 = Math.hypot(path[0][0], path[0][1]);
        const r1 = Math.hypot(x, y);
        if (Math.abs(r0 - r1) < 0.35 && r1 > 0.8) { cycled = true; AL.mark("rhythm", "A limit cycle is a heartbeat"); }
      }
    });
    stage.querySelector("#mu").oninput = function (e) {
      mu = Number(e.target.value);
      stage.querySelector("#mv").textContent = mu.toFixed(2);
    };
    stage.querySelector("#kick").onclick = function () { x += 0.8; y += 0.4; };
    AL.coach(side, "What to notice",
      "<p>The orbit is isolated: nearby starts are sucked onto the same loop. That is rhythm — periodic inference, central pattern generators, not a fixed point.</p>" +
      "<p>Poincaré–Bendixson: in 2D, trapped flow without a rest point yields a cycle. Chaos waits for Lorenz in the next room.</p>",
      [{ ok: cycled, text: "Let it run until the teal loop closes" }]
    );
    return stop;
  }

  function renderChaos(stage, side) {
    const R = AL.room("chaos");
    AL.mount(stage, R,
      "<div class='pair'><canvas class='play' id='cob' width='340' height='280' aria-label='Logistic cobweb'></canvas>" +
      "<canvas class='play' id='lor' width='340' height='280' aria-label='Lorenz attractor'></canvas></div>" +
      "<div class='row'><label class='ctrl'>r = <span id='rv'>3.70</span><input id='r' type='range' min='2.5' max='4' step='0.01' value='3.7'></label>" +
      "<span class='stats' id='st'></span></div>"
    );
    const cob = AL.hidpi(stage.querySelector("#cob"), 340, 280);
    const lor = AL.hidpi(stage.querySelector("#lor"), 340, 280);
    let r = 3.7, x0 = 0.2;
    let lx = 0.1, ly = 0, lz = 0, lpath = [];
    let sawChaos = false;
    function lyap(rr) {
      let x = 0.3, s = 0;
      for (let i = 0; i < 80; i++) x = rr * x * (1 - x);
      for (let i = 0; i < 120; i++) {
        x = rr * x * (1 - x);
        s += Math.log(Math.abs(rr - 2 * rr * x) + 1e-12);
      }
      return s / 120;
    }
    function drawCob() {
      const g = cob.g, W = cob.w, H = cob.h;
      g.fillStyle = "#fffaf1"; g.fillRect(0, 0, W, H);
      const X = function (x) { return 30 + x * (W - 50); };
      const Y = function (y) { return H - 30 - y * (H - 50); };
      g.strokeStyle = "#2a726c";
      g.beginPath();
      for (let i = 0; i <= 100; i++) {
        const x = i / 100, y = r * x * (1 - x);
        if (i === 0) g.moveTo(X(x), Y(y)); else g.lineTo(X(x), Y(y));
      }
      g.stroke();
      g.strokeStyle = "#c9c2b4";
      g.beginPath(); g.moveTo(X(0), Y(0)); g.lineTo(X(1), Y(1)); g.stroke();
      g.strokeStyle = "#d4a84b";
      g.beginPath();
      let x = x0;
      g.moveTo(X(x), Y(0));
      for (let i = 0; i < 30; i++) {
        const y = r * x * (1 - x);
        g.lineTo(X(x), Y(y));
        g.lineTo(X(y), Y(y));
        x = y;
      }
      g.stroke();
      g.fillStyle = "#6a6358"; g.font = "12px Figtree,sans-serif";
      g.fillText("logistic cobweb", 10, 16);
    }
    function drawLor() {
      const g = lor.g, W = lor.w, H = lor.h;
      g.fillStyle = "#fffaf1"; g.fillRect(0, 0, W, H);
      g.beginPath();
      lpath.forEach(function (p, i) {
        const X = W / 2 + p[0] * 6, Y = H / 2 + p[2] * 5 - 20;
        if (i === 0) g.moveTo(X, Y); else g.lineTo(X, Y);
      });
      g.strokeStyle = "#c14b3c"; g.stroke();
      g.fillStyle = "#6a6358"; g.font = "12px Figtree,sans-serif";
      g.fillText("Lorenz (need 3D for continuous chaos)", 8, 16);
    }
    const stop = AL.loop(function () {
      const dt = 0.008, sig = 10, rho = 28, b = 8 / 3;
      const dx = sig * (ly - lx);
      const dy = lx * (rho - lz) - ly;
      const dz = lx * ly - b * lz;
      lx += dx * dt; ly += dy * dt; lz += dz * dt;
      lpath.push([lx, ly, lz]);
      if (lpath.length > 1400) lpath.shift();
      drawCob(); drawLor();
    });
    function update() {
      const lam = lyap(r);
      stage.querySelector("#st").textContent = "λ̂ ≈ " + lam.toFixed(2) + (lam > 0 ? "  chaotic" : "  ordered");
      if (lam > 0) { sawChaos = true; AL.mark("chaos", "Autoregression can go chaotic"); }
      AL.coach(side, "What to notice",
        "<p>The cobweb is generation: each vertical-then-horizontal step is a next token. r is a temperature-like knob (analogy, not equality).</p>" +
        "<p>Positive Lyapunov ≈ sensitivity to the prompt. Lorenz reminds you: continuous chaos needs ≥ 3 dimensions.</p>",
        [{ ok: sawChaos, text: "Push r past ~3.57 until λ̂ is positive" }]
      );
    }
    stage.querySelector("#r").oninput = function (e) {
      r = Number(e.target.value);
      stage.querySelector("#rv").textContent = r.toFixed(2);
      x0 = 0.2;
      update();
    };
    update();
    return stop;
  }

})();
