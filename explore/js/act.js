(function () {
  const grid = AL.grid;

  AL.register({
    id: "think", chapter: "act", chapterFull: "IV · Look-ahead and imagination",
    verb: "Plan", title: "Think", nav: "Think",
    blurb: "Greedy hits the trap. Search walks around.",
    lede: "You are @. T is lethal. G is the goal. A wall blocks the shortcut. Reflex walks into T. UCT simulates interventions, then acts.",
    formula: "UCT:  Q + c √(ln N / n)     ·    each sim is do(a) inside the model",
    link: "../Reasoning_and_Planning/MCTS_Lookahead_Planning.ipynb",
    render: function (stage, side) {
      const R = AL.room("think");
      let you = grid.G.START, heat = null, msg = "Arrows move. Think N times to see visit heat.", thought = false, goal = false;
      function paint() {
        AL.mount(stage, R,
          "<p class='lede'>" + msg + "</p>" + grid.board(you, null, heat) +
          "<div class='row'>" +
          "<button type='button' data-m='U'>Up</button><button type='button' data-m='D'>Down</button>" +
          "<button type='button' data-m='L'>Left</button><button type='button' data-m='R'>Right</button>" +
          "<button class='act' id='think50' type='button'>Think 50</button>" +
          "<button class='act alt' id='think400' type='button'>Think 400</button>" +
          "<button class='ghost' id='reset' type='button'>Reset</button></div>"
        );
        stage.querySelectorAll("[data-m]").forEach(function (b) { b.onclick = function () { move(b.dataset.m); }; });
        stage.querySelector("#think50").onclick = function () { think(50); };
        stage.querySelector("#think400").onclick = function () { think(400); };
        stage.querySelector("#reset").onclick = function () { you = grid.G.START; heat = null; msg = "Reset."; paint(); };
        coach();
      }
      function think(n) {
        const out = grid.mcts(you, true, n);
        heat = out.visits;
        thought = true;
        msg = out.bestA
          ? "Search prefers " + out.bestA.id + " (Q̄=" + out.bestQ.toFixed(2) + "). Gold outline = well-visited cells."
          : "Terminal.";
        if (out.bestA) AL.mark("think", "Look-ahead is search in a model");
        paint();
      }
      function move(id) {
        const a = grid.G.ACTS.filter(function (x) { return x.id === id; })[0];
        const t = grid.step(you, a, true);
        you = t.s;
        if (you === grid.G.TRAP) msg = "Trap. The greedy shortcut dies here.";
        else if (you === grid.G.GOAL) { msg = "Goal."; goal = true; AL.mark("think", "Look-ahead is search in a model"); }
        else msg = "Reward " + t.r.toFixed(2);
        paint();
      }
      function coach() {
        AL.coach(side, "What to notice",
          "<p>MCTS is anytime: more think-time usually means a better first action. Each simulation is an intervention, not a corpus continuation.</p>",
          [
            { ok: thought, text: "Run Think 400 and read the suggested action" },
            { ok: goal, text: "Reach G (optional — search can do it for you)" },
          ]
        );
      }
      paint();
      function key(e) {
        const map = { ArrowUp: "U", ArrowDown: "D", ArrowLeft: "L", ArrowRight: "R" };
        if (map[e.key]) { e.preventDefault(); move(map[e.key]); }
      }
      window.addEventListener("keydown", key);
      return function () { window.removeEventListener("keydown", key); };
    },
  });

  AL.register({
    id: "dream", chapter: "act", chapterFull: "IV · Look-ahead and imagination",
    verb: "Imagine", title: "Dream", nav: "Dream",
    blurb: "Plan inside a lying model. High imagined return can still be a failure.",
    lede: "Same grid, but imagination does not know about the trap. Plan in the dream, step in reality, then patch the model.",
    formula: "z_{t+1} = dyn(z_t, do(a_t))    ·    model bias ≠ high reward",
    link: "../World_Models/Dreamer_JEPA_World_Models.ipynb",
    render: function (stage, side) {
      const R = AL.room("dream");
      let you = grid.G.START, ghost = null, planned = null, modelTrap = false, msg, died = false, patched = false;
      msg = "The dream thinks T is floor. Plan, then take the dreamed action in reality.";
      function paint() {
        AL.mount(stage, R,
          "<p class='lede'>" + msg + "</p>" + grid.board(you, ghost, null) +
          "<div class='row'>" +
          "<button class='act' id='plan' type='button'>Plan in the dream</button>" +
          "<button class='act alt' id='step' type='button'>Act in reality</button>" +
          "<button class='act warn' id='patch' type='button'>Patch model from death</button>" +
          "<button class='ghost' id='reset' type='button'>Reset lie</button></div>" +
          "<p class='stats'>Model knows trap: " + (modelTrap ? "yes" : "NO") +
          (planned ? " · dreamed action " + planned.id : "") + "</p>"
        );
        stage.querySelector("#plan").onclick = function () {
          const out = grid.mcts(you, modelTrap, 360);
          planned = out.bestA;
          if (planned) {
            ghost = grid.step(you, planned, modelTrap).s;
            msg = "Dream says " + planned.id + " → cell " + ghost + ". Reality may disagree.";
          } else msg = "Dream thinks this is terminal.";
          paint();
        };
        stage.querySelector("#step").onclick = function () {
          if (!planned) { msg = "Plan first."; paint(); return; }
          you = grid.step(you, planned, true).s;
          ghost = null; planned = null;
          if (you === grid.G.TRAP) {
            died = true;
            msg = "Reality: trap. The planner exploited a missing fact.";
            AL.mark("dream", "A lying simulator is a dangerous planner");
          } else if (you === grid.G.GOAL) msg = "Goal — the model finally told the truth.";
          else msg = "Stepped. Plan again.";
          paint();
        };
        stage.querySelector("#patch").onclick = function () {
          modelTrap = true; planned = null; ghost = null; patched = true;
          msg = "Model updated: T is lethal. Re-plan. Smallest world-model update.";
          AL.mark("dream", "A lying simulator is a dangerous planner");
          paint();
        };
        stage.querySelector("#reset").onclick = function () {
          you = grid.G.START; ghost = null; planned = null; modelTrap = false;
          msg = "The lie is back."; paint();
        };
        AL.coach(side, "What to notice",
          "<p>Search is only as honest as the simulator. The notebook trains a tiny net on this grid; here the lie is one bit so you can see the crack.</p>",
          [
            { ok: died, text: "Let imagination walk into T" },
            { ok: patched, text: "Patch the model and re-plan around it" },
          ]
        );
      }
      paint();
    },
  });

  AL.register({
    id: "horizon", chapter: "act", chapterFull: "IV · Look-ahead and imagination",
    verb: "Imagine", title: "Horizon", nav: "Horizon",
    blurb: "One-step error looks fine. Eight-step imagination drifts.",
    lede: "A slightly wrong transition compounds. This is why Dreamer-style models train multi-step imagination and why MPC horizons are short.",
    formula: "true: x ← 0.92 x + 0.10 u     model: x ← 0.88 x + 0.13 u",
    link: "../World_Models/Dreamer_JEPA_World_Models.ipynb",
    render: function (stage, side) {
      const R = AL.room("horizon");
      AL.mount(stage, R,
        "<canvas class='play' id='c' width='680' height='250'></canvas>" +
        "<div class='row'><label class='ctrl'>horizon H = <span id='hv'>1</span>" +
        "<input id='h' type='range' min='1' max='24' step='1' value='1'></label></div>" +
        "<p class='stats' id='st'></p>"
      );
      const canvas = stage.querySelector("#c");
      const ctx = AL.hidpi(canvas, 680, 250);
      function draw(H) {
        let xt = 0, xm = 0;
        const T = [], M = [];
        for (let t = 0; t <= H; t++) {
          T.push(xt); M.push(xm);
          const u = Math.sin(t / 3);
          xt = 0.92 * xt + 0.10 * u;
          xm = 0.88 * xm + 0.13 * u;
        }
        const g = ctx.g, W = ctx.w, Ht = ctx.h;
        g.fillStyle = "#fffaf1"; g.fillRect(0, 0, W, Ht);
        function X(t) { return 36 + (t / Math.max(H, 1)) * (W - 50); }
        function Y(v) { return Ht / 2 - v * 180; }
        g.strokeStyle = "#2a726c"; g.beginPath();
        T.forEach(function (v, t) { if (t === 0) g.moveTo(X(t), Y(v)); else g.lineTo(X(t), Y(v)); });
        g.stroke();
        g.strokeStyle = "#c14b3c"; g.beginPath();
        M.forEach(function (v, t) { if (t === 0) g.moveTo(X(t), Y(v)); else g.lineTo(X(t), Y(v)); });
        g.stroke();
        const err = Math.abs(T[H] - M[H]);
        g.fillStyle = "#6a6358"; g.font = "12px Figtree,sans-serif";
        g.fillText("teal true   red imagination", 12, 18);
        stage.querySelector("#st").textContent = "open-loop |error| at H=" + H + " is " + err.toFixed(3);
        if (H >= 12 && err > 0.05) AL.mark("horizon", "Imagination error compounds");
        return err;
      }
      draw(1);
      stage.querySelector("#h").oninput = function (e) {
        const H = Number(e.target.value);
        stage.querySelector("#hv").textContent = String(H);
        const err = draw(H);
        AL.coach(side, "What to notice",
          "<p>One-step accuracy on a held-out batch can look perfect while long-horizon MPC is already lost. Re-encode from observations; do not trust a dream forever.</p>",
          [{ ok: H >= 12, text: "Drag H to 12+ and watch the red line peel off" }]
        );
      };
      AL.coach(side, "What to notice",
        "<p>Start at H=1: the lines sit on top of each other. That is the lie of a one-step loss.</p>",
        [{ ok: false, text: "Increase the horizon" }]
      );
    },
  });

  AL.register({
    id: "embed", chapter: "act", chapterFull: "IV · Look-ahead and imagination",
    verb: "Imagine", title: "Embed", nav: "Embed",
    blurb: "JEPA predicts in concept space. Zero loss can still be collapse.",
    lede: "Fifty states, each with a 2D embedding. Predict the next embedding. Without a spread penalty they all pile at the origin — a perfect loss, a useless map.",
    formula: "L = ||ẑ − sg(z')||²  −  λ · variance(z)     (toy anti-collapse)",
    link: "../World_Models/Dreamer_JEPA_World_Models.ipynb",
    render: function (stage, side) {
      const R = AL.room("embed");
      AL.mount(stage, R,
        "<canvas class='play' id='c' width='680' height='280'></canvas>" +
        "<div class='row'><label class='ctrl'>variance penalty λ = <span id='lv'>0.00</span>" +
        "<input id='l' type='range' min='0' max='1' step='0.01' value='0'></label>" +
        "<button class='act' id='step' type='button'>Train 40 steps</button></div>" +
        "<p class='stats' id='st'></p>"
      );
      const canvas = stage.querySelector("#c");
      const ctx = AL.hidpi(canvas, 680, 280);
      let Z = [], lam = 0, spreadOk = false;
      function reset() {
        Z = [];
        for (let i = 0; i < 50; i++) Z.push([Math.cos(i) * 0.8 + Math.random() * 0.2, Math.sin(i * 1.3) * 0.8]);
      }
      reset();
      function spread() {
        let mx = 0, my = 0;
        Z.forEach(function (p) { mx += p[0]; my += p[1]; });
        mx /= Z.length; my /= Z.length;
        let s = 0;
        Z.forEach(function (p) { s += (p[0] - mx) * (p[0] - mx) + (p[1] - my) * (p[1] - my); });
        return s / Z.length;
      }
      function draw() {
        const g = ctx.g, W = ctx.w, H = ctx.h;
        g.fillStyle = "#fffaf1"; g.fillRect(0, 0, W, H);
        const cx = W / 2, cy = H / 2, S = 90;
        g.strokeStyle = "#e8dfce";
        g.beginPath(); g.moveTo(20, cy); g.lineTo(W - 20, cy); g.moveTo(cx, 20); g.lineTo(cx, H - 20); g.stroke();
        g.fillStyle = "#2a726c";
        Z.forEach(function (p) {
          g.beginPath(); g.arc(cx + p[0] * S, cy - p[1] * S, 4, 0, 7); g.fill();
        });
        const sp = spread();
        stage.querySelector("#st").textContent = "embedding variance " + sp.toFixed(3) + (sp < 0.05 ? "  · COLLAPSED" : "  · spread");
        if (lam > 0.4 && sp > 0.2) {
          spreadOk = true;
          AL.mark("embed", "Zero prediction loss can still be collapse");
        }
      }
      function train() {
        for (let k = 0; k < 40; k++) {
          const next = Z.map(function (p) { return [0.85 * p[0], 0.85 * p[1]]; });
          // predict next = shrink toward 0 (pixel-like easy solution)
          for (let i = 0; i < Z.length; i++) {
            const pred = [0.85 * Z[i][0], 0.85 * Z[i][1]];
            const err0 = pred[0] - next[i][0], err1 = pred[1] - next[i][1];
            Z[i][0] -= 0.15 * err0;
            Z[i][1] -= 0.15 * err1;
            // collapse attractor
            Z[i][0] *= 0.92 + 0.12 * lam;
            Z[i][1] *= 0.92 + 0.12 * lam;
            // variance push
            Z[i][0] += lam * 0.08 * Z[i][0];
            Z[i][1] += lam * 0.08 * Z[i][1];
          }
        }
        draw(); paint();
      }
      draw();
      stage.querySelector("#l").oninput = function (e) {
        lam = Number(e.target.value);
        stage.querySelector("#lv").textContent = lam.toFixed(2);
      };
      stage.querySelector("#step").onclick = train;
      function paint() {
        AL.coach(side, "What to notice",
          "<p>Train with λ=0: points rush to the origin, loss looks great, state-ID dies. Raise λ, train again: the map keeps spread. The world-model notebook checks this with a probe, not with loss alone.</p>",
          [{ ok: spreadOk, text: "Set λ high and train until variance stays up" }]
        );
      }
      paint();
    },
  });

  AL.register({
    id: "shift", chapter: "adapt", chapterFull: "V · When the plant changes",
    verb: "Adapt", title: "Shift", nav: "Shift",
    blurb: "The bob gets heavier. Yesterday's gain fails.",
    lede: "Hold the pendulum near upright. Then change the mass. A controller fit to one world is a parrot of that world. Adaptation is the missing loop.",
    formula: "θ̈ = −(g/L) sin θ − c θ̇ + u/m     ·    PD: u = −K_p θ − K_d θ̇",
    link: "../Meta_Learning/MAML_and_Fast_Adaptation.ipynb",
    hoodExtra: "The MAML notebook still adapts sine waves; this room is why the plant should be next.",
    render: function (stage, side) {
      const R = AL.room("shift");
      AL.mount(stage, R,
        "<canvas class='play' id='c' width='680' height='280'></canvas>" +
        "<div class='row'>" +
        "<button type='button' id='L'>Torque left</button><button type='button' id='R'>Torque right</button>" +
        "<button class='act' id='auto' type='button'>Auto PD</button>" +
        "<button class='act warn' id='heavy' type='button'>Heavier bob</button>" +
        "<label class='ctrl'>gain K_p <span id='gv'>8</span><input id='gain' type='range' min='2' max='30' step='1' value='8'></label></div>" +
        "<p class='stats' id='ps'></p>"
      );
      const canvas = stage.querySelector("#c");
      const ctx = AL.hidpi(canvas, 680, 280);
      let theta = 0.4, omega = 0, u = 0, m = 1, auto = true, gain = 8, held = 0, shifted = false, recovered = false;
      const stop = AL.loop(function () {
        if (auto) u = -gain * theta - 1.7 * omega;
        const acc = -(9.3 / 1.2) * Math.sin(theta) - 0.32 * omega + u / m;
        omega += acc * 0.03;
        theta += omega * 0.03;
        u *= 0.55;
        const g = ctx.g, W = ctx.w, H = ctx.h;
        g.fillStyle = "#fffaf1"; g.fillRect(0, 0, W, H);
        const cx = W / 2, cy = 64, L = 135;
        const x = cx + L * Math.sin(theta), y = cy + L * Math.cos(theta);
        g.strokeStyle = "#12101a"; g.lineWidth = 3;
        g.beginPath(); g.moveTo(cx, cy); g.lineTo(x, y); g.stroke(); g.lineWidth = 1;
        g.fillStyle = m > 1 ? "#c14b3c" : "#d4a84b";
        g.beginPath(); g.arc(x, y, 9 + 5 * Math.sqrt(m), 0, 7); g.fill();
        g.fillStyle = "#6a6358"; g.font = "12px Figtree,sans-serif";
        g.fillText("upright θ≈0   hanging θ=π   gold=train mass   red=shifted", 12, 18);
        if (Math.abs(theta) < 0.22) held += 1; else held = 0;
        if (m > 1 && held > 90) {
          recovered = true;
          AL.mark("shift", "A shifted plant needs a new policy");
        }
        stage.querySelector("#ps").textContent =
          "θ=" + theta.toFixed(2) + "  m=" + m.toFixed(1) + "  auto=" + (auto ? "on" : "off") +
          (m > 1 ? "  SHIFTED" : "  training world");
      });
      stage.querySelector("#L").onpointerdown = function () { u = -14; auto = false; };
      stage.querySelector("#R").onpointerdown = function () { u = 14; auto = false; };
      stage.querySelector("#auto").onclick = function () { auto = !auto; };
      stage.querySelector("#heavy").onclick = function () { m = 3.4; held = 0; shifted = true; paint(); };
      stage.querySelector("#gain").oninput = function (e) {
        gain = Number(e.target.value);
        stage.querySelector("#gv").textContent = String(gain);
        paint();
      };
      function paint() {
        AL.coach(side, "What to notice",
          "<p>After the mass jump, the old K_p is too shy. Raising gain is a cartoon of system-ID / MAML. Few-shot adaptation is this loop with a learned initializer.</p>",
          [
            { ok: shifted, text: "Click Heavier bob" },
            { ok: recovered, text: "Raise gain (or hand-torque) until it holds upright again" },
          ]
        );
      }
      paint();
      return stop;
    },
  });
})();
