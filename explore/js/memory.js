(function () {
  AL.register({
    id: "remember", chapter: "memory", chapterFull: "III · Long state",
    verb: "Remember", title: "Remember", nav: "Remember",
    blurb: "How long does a hidden state keep a spike?",
    lede: "A spike hits leaky memory h ← a h + x. Eigenvalues of A set the half-life. That is the SSM picture behind S4.",
    formula: "h′ = A h + B x    ·    a = 2^(−1/τ)    ·    HiPPO chooses A to compress history",
    link: "../State_Space_Models/SSM_S4_Mamba_HiPPO.ipynb",
    render: function (stage, side) {
      const R = AL.room("remember");
      AL.mount(stage, R,
        "<canvas class='play' id='c' width='680' height='240'></canvas>" +
        "<div class='row'><label class='ctrl'>half-life τ = <span id='tv'>8</span>" +
        "<input id='tau' type='range' min='1' max='40' step='1' value='8'></label></div>"
      );
      const canvas = stage.querySelector("#c");
      const ctx = AL.hidpi(canvas, 680, 240);
      let poked = false;
      function draw(tau) {
        const T = 90, a = Math.exp(-Math.LN2 / tau);
        const h = new Array(T).fill(0), x = new Array(T).fill(0);
        x[10] = 1;
        for (let t = 1; t < T; t++) h[t] = a * h[t - 1] + x[t];
        const g = ctx.g, W = ctx.w, H = ctx.h;
        g.fillStyle = "#fffaf1"; g.fillRect(0, 0, W, H);
        g.strokeStyle = "#e8dfce";
        g.beginPath(); g.moveTo(36, H - 28); g.lineTo(W - 8, H - 28); g.stroke();
        g.strokeStyle = "#2a726c"; g.beginPath();
        for (let t = 0; t < T; t++) {
          const X = 36 + (t / (T - 1)) * (W - 50);
          const Y = H - 28 - h[t] * 150;
          if (t === 0) g.moveTo(X, Y); else g.lineTo(X, Y);
        }
        g.stroke();
        g.fillStyle = "#d4a84b";
        g.fillRect(36 + (10 / (T - 1)) * (W - 50) - 2, H - 28 - 150, 4, 150);
        g.fillStyle = "#6a6358"; g.font = "12px Figtree,sans-serif";
        g.fillText("gold = input spike    teal = hidden memory", 12, 18);
      }
      draw(8);
      stage.querySelector("#tau").oninput = function (e) {
        const tau = Number(e.target.value);
        stage.querySelector("#tv").textContent = String(tau);
        draw(tau);
        if (tau <= 3 || tau >= 24) {
          poked = true;
          AL.mark("remember", "A is a lifetime, not a black box");
        }
        paint();
      };
      function paint() {
        AL.coach(side, "What to notice",
          "<p>Short τ: the past dies. Long τ: a stain remains. S4 structures A (HiPPO) so long histories compress into a small state. Next room: make τ depend on the token — that is Mamba.</p>",
          [{ ok: poked, text: "Drag τ to a very short and a very long value" }]
        );
      }
      paint();
    },
  });

  AL.register({
    id: "select", chapter: "memory", chapterFull: "III · Long state",
    verb: "Remember", title: "Select", nav: "Select",
    blurb: "Mamba: write the spike, ignore the noise.",
    lede: "LTI SSMs (S4) use the same lifetime for every token. Selective SSMs let B, C, Δ depend on x. A gate opens for content, stays shut for noise.",
    formula: "g(x) ≈ σ(gain · (|x| − θ))    ·    h ← a h + g(x) x",
    link: "../State_Space_Models/SSM_S4_Mamba_HiPPO.ipynb",
    render: function (stage, side) {
      const R = AL.room("select");
      AL.mount(stage, R,
        "<canvas class='play' id='c' width='680' height='250'></canvas>" +
        "<div class='row'>" +
        "<label class='ctrl'>selectivity <span id='sv'>0.0</span><input id='sel' type='range' min='0' max='1' step='0.01' value='0'></label>" +
        "</div><p class='stats' id='st'></p>"
      );
      const canvas = stage.querySelector("#c");
      const ctx = AL.hidpi(canvas, 680, 250);
      let sel = 0, done = false;
      function gate(x) {
        if (sel < 0.05) return 1;
        return 1 / (1 + Math.exp(-12 * sel * (Math.abs(x) - 0.55)));
      }
      function draw() {
        const T = 120, a = 0.92;
        const x = [], h = [0];
        for (let t = 0; t < T; t++) {
          const wobble = 0.6 + 0.4 * Math.sin(t * 12.9898);
          let v = 0.12 * Math.sin(t * 0.9) * wobble;
          if (t === 40) v = 1;
          if (t === 80) v = 1;
          x.push(v);
        }
        for (let t = 1; t < T; t++) h[t] = a * h[t - 1] + gate(x[t]) * x[t];
        const g = ctx.g, W = ctx.w, H = ctx.h;
        g.fillStyle = "#fffaf1"; g.fillRect(0, 0, W, H);
        function X(t) { return 30 + (t / (T - 1)) * (W - 44); }
        g.strokeStyle = "#d4a84b"; g.beginPath();
        x.forEach(function (v, t) { const Y = 40 - v * 28; if (t === 0) g.moveTo(X(t), Y); else g.lineTo(X(t), Y); });
        g.stroke();
        g.strokeStyle = "#2a726c"; g.beginPath();
        h.forEach(function (v, t) { const Y = H - 24 - v * 18; if (t === 0) g.moveTo(X(t), Y); else g.lineTo(X(t), Y); });
        g.stroke();
        g.fillStyle = "#6a6358"; g.font = "12px Figtree,sans-serif";
        g.fillText("gold input (noise + two spikes)   teal hidden state", 12, 18);
        const noiseEnergy = h.slice(1, 35).reduce(function (s, v) { return s + Math.abs(v); }, 0);
        stage.querySelector("#st").textContent = sel < 0.05
          ? "LTI: noise is written every step"
          : "selective: noise energy " + noiseEnergy.toFixed(1) + " (lower is better filtering)";
        if (sel > 0.7 && noiseEnergy < 8) {
          done = true;
          AL.mark("select", "Selection is input-dependent memory");
        }
      }
      draw();
      stage.querySelector("#sel").oninput = function (e) {
        sel = Number(e.target.value);
        stage.querySelector("#sv").textContent = sel.toFixed(2);
        draw();
        paint();
      };
      function paint() {
        AL.coach(side, "What to notice",
          "<p>S4 is convolution (same kernel every time). Mamba is a scan whose write-gate looks at the token. A world model needs both: long memory and the right to forget.</p>",
          [{ ok: done, text: "Turn selectivity up until the teal trace mostly follows the spikes" }]
        );
      }
      paint();
    },
  });
})();
