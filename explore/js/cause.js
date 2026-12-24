(function () {
  AL.register({
    id: "believe", chapter: "cause", chapterFull: "II · Belief and interventions",
    verb: "Infer", title: "Believe", nav: "Believe",
    blurb: "A sensor moves the odds. It does not overwrite the prior.",
    lede: "Prior P(rain) = 20%. Wet grass is common in rain (90%) and sometimes happens anyway (25%). One observation should land in the middle, not at 0 or 1.",
    formula: "posterior ∝ likelihood × prior",
    link: "../Probabilistic_Graphs_and_State/Belief_Architecture.ipynb",
    render: function (stage, side) {
      const R = AL.room("believe");
      AL.mount(stage, R,
        "<div class='bars'>" +
        "<div class='bar'><span style='width:20%'></span><em>Prior P(rain) 20%</em></div>" +
        "<div class='bar'><span id='b2' style='width:20%'></span><em id='t2'>Posterior — wait for a sighting</em></div>" +
        "</div>" +
        "<div class='row'>" +
        "<button class='act' id='wet' type='button'>See wet grass</button>" +
        "<button class='act alt' id='dry' type='button'>See dry grass</button>" +
        "<button class='ghost' id='reset' type='button'>Reset</button></div>"
      );
      const prior = 0.2, lw = 0.9, ld = 0.25;
      let seen = false;
      function setPost(p, label) {
        stage.querySelector("#b2").style.width = (p * 100).toFixed(0) + "%";
        stage.querySelector("#t2").textContent = label + " " + (p * 100).toFixed(0) + "%";
        seen = true;
        AL.mark("believe", "Belief is a Bayesian update");
        paint();
      }
      stage.querySelector("#wet").onclick = function () {
        setPost((prior * lw) / (prior * lw + (1 - prior) * ld), "P(rain | wet)");
      };
      stage.querySelector("#dry").onclick = function () {
        setPost((prior * (1 - lw)) / (prior * (1 - lw) + (1 - prior) * (1 - ld)), "P(rain | dry)");
      };
      stage.querySelector("#reset").onclick = function () {
        stage.querySelector("#b2").style.width = "20%";
        stage.querySelector("#t2").textContent = "Posterior — wait for a sighting";
      };
      function paint() {
        AL.coach(side, "What to notice",
          "<p>Wet grass raises rain into the middle (~53%), not to certainty. Dry grass drops it hard. Same move as a Kalman update or an SSM posterior.</p>",
          [{ ok: seen, text: "See wet, then dry, and watch the bar" }]
        );
      }
      paint();
    },
  });

  AL.register({
    id: "paths", chapter: "cause", chapterFull: "II · Belief and interventions",
    verb: "Infer", title: "Paths", nav: "Paths",
    blurb: "d-separation: observing a collider opens a path. Observing a chain closes one.",
    lede: "Graphs encode conditional independence, not just 'arrows of correlation.' Click a node to observe it. Watch whether Rain and Sprinkler stay independent.",
    formula: "chain / fork: observe the middle → block    ·    collider: observe the middle → open (explaining away)",
    link: "../Probabilistic_Graphs_and_State/Belief_Architecture.ipynb",
    render: function (stage, side) {
      const R = AL.room("paths");
      const motifs = {
        chain: { names: ["Rain", "Grass", "Slip"], edges: [[0, 1], [1, 2]], kind: "chain", q: "Rain ⊥ Slip | Grass?" },
        fork: { names: ["Season", "Rain", "Sprinkler"], edges: [[0, 1], [0, 2]], kind: "fork", q: "Rain ⊥ Sprinkler | Season?" },
        collider: { names: ["Rain", "Grass", "Sprinkler"], edges: [[0, 1], [2, 1]], kind: "collider", q: "Rain ⊥ Sprinkler | Grass?" },
      };
      AL.mount(stage, R,
        "<div class='row' id='motifs'><button type='button' data-m='chain'>Chain</button>" +
        "<button type='button' data-m='fork'>Fork</button>" +
        "<button type='button' data-m='collider'>Collider</button></div>" +
        "<div class='dag' id='dag'></div>" +
        "<p class='stats' id='st'></p>" +
        "<div class='quiz'><p id='q'></p></div>"
      );
      let mode = "chain";
      const observed = [false, false, false];
      let understood = false;
      function independent() {
        const m = motifs[mode];
        const mid = 1;
        if (m.kind === "collider") return !observed[mid]; // independent unless middle observed
        return observed[mid]; // chain/fork: independent once middle observed
      }
      function draw() {
        const m = motifs[mode];
        const pos = [{ x: 18, y: 50 }, { x: 50, y: 50 }, { x: 82, y: 50 }];
        if (m.kind === "fork") { pos[0] = { x: 50, y: 22 }; pos[1] = { x: 22, y: 72 }; pos[2] = { x: 78, y: 72 }; }
        if (m.kind === "collider") { pos[0] = { x: 22, y: 28 }; pos[2] = { x: 78, y: 28 }; pos[1] = { x: 50, y: 75 }; }
        let svg = "<svg viewBox='0 0 100 100'>";
        m.edges.forEach(function (e) {
          const a = pos[e[0]], b = pos[e[1]];
          svg += "<line x1='" + a.x + "' y1='" + a.y + "' x2='" + b.x + "' y2='" + b.y +
            "' stroke='#2a726c' stroke-width='1.6' marker-end='url(#arr)'/>";
        });
        svg += "</svg>";
        let btns = "";
        m.names.forEach(function (n, i) {
          const p = pos[i];
          btns += "<button class='node act" + (observed[i] ? " on" : "") + "' data-i='" + i +
            "' style='left:" + p.x + "%;top:" + p.y + "%'>" + n + (observed[i] ? " · seen" : "") + "</button>";
        });
        stage.querySelector("#dag").innerHTML = svg + btns;
        const ind = independent();
        stage.querySelector("#st").textContent = (ind ? "independent (path blocked)" : "dependent (path open)") +
          " · gold node = observed";
        stage.querySelector("#q").textContent = m.q + "  " + (ind ? "Yes in this motif with this evidence." : "No — information still flows.");
        stage.querySelectorAll(".node").forEach(function (b) {
          b.onclick = function () {
            observed[Number(b.dataset.i)] = !observed[Number(b.dataset.i)];
            if (mode === "collider" && observed[1]) {
              understood = true;
              AL.mark("paths", "Observing a collider opens a path");
            }
            draw();
            paint();
          };
        });
      }
      function paint() {
        AL.coach(side, "What to notice",
          "<p>Transformers do not guarantee collider logic. Explaining away: once the grass is wet, rain and sprinkler compete.</p>",
          [
            { ok: mode === "collider", text: "Open the collider motif" },
            { ok: understood, text: "Observe Grass and watch independence flip" },
          ]
        );
      }
      stage.querySelector("#motifs").onclick = function (e) {
        const b = e.target.closest("[data-m]");
        if (!b) return;
        mode = b.dataset.m;
        observed[0] = observed[1] = observed[2] = false;
        draw(); paint();
      };
      draw(); paint();
    },
  });

  AL.register({
    id: "intervene", chapter: "cause", chapterFull: "II · Belief and interventions",
    verb: "Intervene", title: "Intervene", nav: "Intervene",
    blurb: "Seeing the sprinkler on is not turning it on.",
    lede: "Rain makes people skip the sprinkler. Wet grass has two causes. Sample the world two ways: condition on sprinkler, or force it.",
    formula: "P(Y | X = x)  ≠  P(Y | do(X = x))",
    link: "../Probabilistic_Graphs_and_State/Inference_Algorithms_and_Causality.ipynb",
    hoodExtra: "This is the causal-parrot demo.",
    render: function (stage, side) {
      const R = AL.room("intervene");
      AL.mount(stage, R,
        "<div class='bars'>" +
        "<div class='bar'><span id='pr' style='width:20%'></span><em id='prt'>P(rain)</em></div>" +
        "<div class='bar'><span id='pg' style='width:0%'></span><em id='pgt'>P(wet grass)</em></div></div>" +
        "<p class='stats' id='n'>No samples yet. Try both buttons, then answer.</p>" +
        "<div class='row'>" +
        "<button class='act' id='obs' type='button'>Observe: days with sprinkler ON</button>" +
        "<button class='act alt' id='doit' type='button'>do(sprinkler ON)</button></div>" +
        "<div class='quiz' id='quiz'><p>If you <em>see</em> the sprinkler on, is rain more or less likely than the 20% base rate?</p>" +
        "<button type='button' data-a='less'>Less likely (explaining away)</button>" +
        "<button type='button' data-a='more'>More likely</button><p id='ans'></p></div>"
      );
      let triedObs = false, triedDo = false, okq = false;
      function sample(force) {
        let rain = 0, wet = 0, kept = 0, tries = 0;
        while (kept < 2000 && tries < 50000) {
          tries += 1;
          const rainToday = Math.random() < 0.2;
          const sprinkler = force ? true : Math.random() < (rainToday ? 0.05 : 0.4);
          if (!force && !sprinkler) continue;
          const grass = rainToday || sprinkler || Math.random() < 0.05;
          kept += 1;
          if (rainToday) rain += 1;
          if (grass) wet += 1;
        }
        return { rain: rain / kept, wet: wet / kept, n: kept };
      }
      function show(res, label) {
        stage.querySelector("#pr").style.width = (res.rain * 100).toFixed(0) + "%";
        stage.querySelector("#prt").textContent = "P(rain) " + label + ": " + (res.rain * 100).toFixed(0) + "%";
        stage.querySelector("#pg").style.width = (res.wet * 100).toFixed(0) + "%";
        stage.querySelector("#pgt").textContent = "P(wet) " + label + ": " + (res.wet * 100).toFixed(0) + "%";
        stage.querySelector("#n").textContent = res.n + " samples · " + label;
        paint();
      }
      stage.querySelector("#obs").onclick = function () { triedObs = true; show(sample(false), "seeing ON"); };
      stage.querySelector("#doit").onclick = function () { triedDo = true; show(sample(true), "do(ON)"); };
      stage.querySelector("#quiz").addEventListener("click", function (e) {
        const b = e.target.closest("[data-a]");
        if (!b) return;
        okq = b.dataset.a === "less";
        stage.querySelector("#ans").innerHTML = okq
          ? "<span class='ok'>Yes.</span> People turn the sprinkler on when it is dry, so seeing it on is evidence against rain. Forcing it on does not change the clouds."
          : "<span class='bad'>Flip it.</span> Observationally, sprinkler-on days are dry days. The intervention leaves P(rain) near 20% and soaks the grass.";
        if (okq && triedObs && triedDo) AL.mark("intervene", "Seeing is not doing");
        paint();
      });
      function paint() {
        AL.coach(side, "The one equation",
          "<p>Language models are trained on P(next | context). Planning needs P(future | do(action)) inside a world model.</p>",
          [
            { ok: triedObs, text: "Run the observational sample" },
            { ok: triedDo, text: "Run do(sprinkler)" },
            { ok: okq, text: "Answer the quiz" },
          ]
        );
      }
      paint();
    },
  });
})();
