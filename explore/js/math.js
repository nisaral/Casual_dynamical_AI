(function () {
  AL.register({
    id: "span", chapter: "math", chapterFull: "Math workshop",
    verb: "Math", title: "Span", nav: "Span",
    blurb: "Drag two vectors. Parallel means rank 1 — a collapsed latent plane.",
    lede: "A representation is a subspace. If your features line up, you cannot tell states apart. That is the same crack as JEPA collapse, in linear algebra.",
    formula: "span{u,v} = { a u + b v }    ·    area = |det[u v]|    ·    rank 1 when area = 0",
    link: "../math-for-machine-learning/01_linear_algebra/vector_spaces.ipynb",
    render: function (stage, side) {
      const R = AL.room("span");
      AL.mount(stage, R,
        "<canvas class='play' id='c' width='680' height='300'></canvas>" +
        "<p class='stats' id='st'></p>"
      );
      const canvas = stage.querySelector("#c");
      const ctx = AL.hidpi(canvas, 680, 300);
      let u = [1.2, 0.3], v = [0.4, 1.1], drag = null, seen = false;
      function toxy(p) {
        return [ctx.w / 2 + p[0] * 80, ctx.h / 2 - p[1] * 80];
      }
      function fromev(e) {
        return [(AL.pointerX(canvas, e) - 0.5) * (ctx.w / 80), (0.5 - AL.pointerY(canvas, e)) * (ctx.h / 80)];
      }
      function draw() {
        const g = ctx.g, W = ctx.w, H = ctx.h;
        g.fillStyle = "#fffaf1"; g.fillRect(0, 0, W, H);
        const o = [W / 2, H / 2];
        const U = toxy(u), V = toxy(v), S = toxy([u[0] + v[0], u[1] + v[1]]);
        g.fillStyle = "rgba(42,114,108,0.18)";
        g.beginPath(); g.moveTo(o[0], o[1]); g.lineTo(U[0], U[1]); g.lineTo(S[0], S[1]); g.lineTo(V[0], V[1]); g.fill();
        function arrow(p, color, label) {
          g.strokeStyle = color; g.fillStyle = color; g.lineWidth = 2.2;
          g.beginPath(); g.moveTo(o[0], o[1]); g.lineTo(p[0], p[1]); g.stroke();
          g.beginPath(); g.arc(p[0], p[1], 8, 0, 7); g.fill();
          g.lineWidth = 1; g.font = "13px Figtree,sans-serif";
          g.fillText(label, p[0] + 8, p[1] - 8);
        }
        arrow(U, "#2a726c", "u"); arrow(V, "#d4a84b", "v");
        const det = u[0] * v[1] - u[1] * v[0];
        const rank = Math.abs(det) < 0.08 ? 1 : 2;
        if (rank === 1) seen = true;
        if (seen && rank === 2) AL.mark("span", "Rank is whether your features span a plane");
        stage.querySelector("#st").textContent = "det = " + det.toFixed(2) + "   rank ≈ " + rank +
          (rank === 1 ? "   collapsed to a line" : "   a 2D span");
        g.fillStyle = "#6a6358"; g.font = "12px Figtree,sans-serif";
        g.fillText("drag the tips", 12, 18);
      }
      draw();
      canvas.onpointerdown = function (e) {
        const p = fromev(e);
        const du = Math.hypot(p[0] - u[0], p[1] - u[1]);
        const dv = Math.hypot(p[0] - v[0], p[1] - v[1]);
        drag = du < dv ? "u" : "v";
        canvas.setPointerCapture(e.pointerId);
      };
      canvas.onpointermove = function (e) {
        if (!drag) return;
        const p = fromev(e);
        if (drag === "u") u = p; else v = p;
        draw(); paint();
      };
      canvas.onpointerup = function () { drag = null; };
      function paint() {
        AL.coach(side, "What to notice",
          "<p>Column space is the set of stories your features can tell. A LoRA / SVD update is a low-rank span on purpose. Collapse is a rank-1 accident.</p>",
          [{ ok: seen, text: "Line the vectors up (rank 1), then pull them apart" }]
        );
      }
      paint();
    },
  });

  AL.register({
    id: "descend", chapter: "math", chapterFull: "Math workshop",
    verb: "Math", title: "Descend", nav: "Descend",
    blurb: "Step size is a dynamical system. Too big and you orbit the bowl.",
    lede: "Gradient descent on a stretched quadratic. This is the same geometry as a discrete map: the learning-rate knob can go stable → oscillatory → chaotic-looking.",
    formula: "x ← x − η ∇f    ·    f = x² + 12 y²    ·    η &lt; 2/L for this bowl",
    link: "../math-for-machine-learning/03_optimization/gradient_descent.ipynb",
    render: function (stage, side) {
      const R = AL.room("descend");
      AL.mount(stage, R,
        "<canvas class='play' id='c' width='680' height='300'></canvas>" +
        "<div class='row'><label class='ctrl'>η = <span id='ev'>0.08</span>" +
        "<input id='eta' type='range' min='0.01' max='0.22' step='0.005' value='0.08'></label>" +
        "<button class='act' id='drop' type='button'>Drop from the side</button></div>" +
        "<p class='stats' id='st'></p>"
      );
      const canvas = stage.querySelector("#c");
      const ctx = AL.hidpi(canvas, 680, 300);
      let eta = 0.08, p = [1.6, 0.7], path = [[1.6, 0.7]], mode = "";
      function grad(x, y) { return [2 * x, 24 * y]; }
      function draw() {
        const g = ctx.g, W = ctx.w, H = ctx.h;
        g.fillStyle = "#fffaf1"; g.fillRect(0, 0, W, H);
        const cx = W / 2, cy = H / 2, Sx = 140, Sy = 140;
        g.strokeStyle = "#c9e3d8";
        for (let k = 1; k <= 6; k++) {
          g.beginPath(); g.ellipse(cx, cy, k * 28, k * 8, 0, 0, 7); g.stroke();
        }
        g.beginPath();
        path.forEach(function (q, i) {
          const X = cx + q[0] * Sx / 2, Y = cy - q[1] * Sy / 0.7;
          if (i === 0) g.moveTo(X, Y); else g.lineTo(X, Y);
        });
        g.strokeStyle = "#c14b3c"; g.stroke();
        const last = path[path.length - 1];
        g.fillStyle = "#d4a84b";
        g.beginPath(); g.arc(cx + last[0] * Sx / 2, cy - last[1] * Sy / 0.7, 7, 0, 7); g.fill();
        g.fillStyle = "#6a6358"; g.font = "12px Figtree,sans-serif";
        g.fillText("ill-conditioned bowl  f=x²+12y²", 12, 18);
      }
      const stop = AL.loop(function () {
        const gr = grad(p[0], p[1]);
        p = [p[0] - eta * gr[0], p[1] - eta * gr[1]];
        path.push(p);
        if (path.length > 120) path.shift();
        const n = Math.hypot(p[0], p[1]);
        if (n > 8) { p = [1.6, 0.7]; path = [p.slice()]; mode = "diverged"; }
        else if (path.length > 8) {
          const prev = path[path.length - 5];
          const jump = Math.hypot(p[0] - prev[0], p[1] - prev[1]);
          mode = jump > 0.35 && n > 0.15 ? "oscillating" : n < 0.08 ? "settled" : "descending";
        }
        if (eta > 0.16 && mode === "oscillating") AL.mark("descend", "Step size is a dynamical system");
        if (eta < 0.05 && mode === "settled") AL.mark("descend", "Step size is a dynamical system");
        stage.querySelector("#st").textContent = mode + "   ||x||=" + Math.hypot(p[0], p[1]).toFixed(3);
        draw();
      });
      stage.querySelector("#eta").oninput = function (e) {
        eta = Number(e.target.value);
        stage.querySelector("#ev").textContent = eta.toFixed(3);
        paint();
      };
      stage.querySelector("#drop").onclick = function () { p = [1.8, 0.9]; path = [p.slice()]; };
      function paint() {
        AL.coach(side, "What to notice",
          "<p>Too small: you crawl. Too big: you hop across the valley (discrete-map energy). Newton / trust-region notebooks exist because this knob is fragile.</p>",
          [{ ok: AL.progress.descend, text: "Try a tiny η and a huge η" }]
        );
      }
      paint();
      return stop;
    },
  });

  AL.register({
    id: "rankk", chapter: "math", chapterFull: "Math workshop",
    verb: "Math", title: "Rank-k", nav: "Rank-k",
    blurb: "SVD keeps the loudest directions. LoRA is this idea inside a net.",
    lede: "A 24×24 picture made of a few outer products. Keep the top k singular pieces. Eckart–Young: that is the best rank-k sketch of the picture.",
    formula: "A = U Σ Vᵀ    ·    A_k = Σᵢ₌₁ᵏ σᵢ uᵢ vᵢᵀ",
    link: "../math-for-machine-learning/01_linear_algebra/svd_from_scratch.ipynb",
    render: function (stage, side) {
      const R = AL.room("rankk");
      AL.mount(stage, R,
        "<canvas class='play' id='c' width='680' height='280'></canvas>" +
        "<div class='row'><label class='ctrl'>rank k = <span id='kv'>1</span>" +
        "<input id='k' type='range' min='1' max='8' step='1' value='1'></label></div>" +
        "<p class='stats' id='st'></p>"
      );
      const n = 24;
      const pieces = [];
      function vec(fn) {
        const a = [];
        for (let i = 0; i < n; i++) a[i] = fn(i);
        let s = 0; a.forEach(function (x) { s += x * x; });
        s = Math.sqrt(s) || 1;
        return a.map(function (x) { return x / s; });
      }
      pieces.push({ s: 5.0, u: vec(function (i) { return Math.exp(-((i - 8) * (i - 8)) / 18); }), v: vec(function (j) { return Math.exp(-((j - 12) * (j - 12)) / 22); }) });
      pieces.push({ s: 3.2, u: vec(function (i) { return Math.sin(i / 3); }), v: vec(function (j) { return Math.cos(j / 4); }) });
      pieces.push({ s: 2.1, u: vec(function (i) { return i > 14 ? 1 : 0.1; }), v: vec(function (j) { return j < 6 ? 1 : 0.05; }) });
      pieces.push({ s: 1.4, u: vec(function (i) { return ((i + jnoise(i)) % 5) - 2; }), v: vec(function (j) { return Math.sin(j); }) });
      pieces.push({ s: 0.9, u: vec(function (i) { return Math.cos(i * 1.7); }), v: vec(function (j) { return Math.sin(j * 1.3); }) });
      pieces.push({ s: 0.5, u: vec(function (i) { return (i * 13) % 7 - 3; }), v: vec(function (j) { return (j * 9) % 5 - 2; }) });
      pieces.push({ s: 0.3, u: vec(function (i) { return Math.sin(i * i); }), v: vec(function (j) { return Math.cos(j * j); }) });
      pieces.push({ s: 0.15, u: vec(function (i) { return ((i * 3) % 11) - 5; }), v: vec(function (j) { return ((j * 7) % 9) - 4; }) });
      function jnoise(i) { return (i * 17) % 3; }
      function recon(k) {
        const A = [];
        for (let i = 0; i < n; i++) {
          A[i] = [];
          for (let j = 0; j < n; j++) {
            let s = 0;
            for (let p = 0; p < k; p++) s += pieces[p].s * pieces[p].u[i] * pieces[p].v[j];
            A[i][j] = s;
          }
        }
        return A;
      }
      const full = recon(8);
      const canvas = stage.querySelector("#c");
      const ctx = AL.hidpi(canvas, 680, 280);
      function drawImg(g, A, x0, y0, scale) {
        let mn = Infinity, mx = -Infinity;
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
          mn = Math.min(mn, A[i][j]); mx = Math.max(mx, A[i][j]);
        }
        const cell = 9;
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
          const t = (A[i][j] - mn) / (mx - mn + 1e-6);
          const c = Math.floor(40 + t * 190);
          g.fillStyle = "rgb(" + c + "," + Math.floor(c * 0.92) + "," + Math.floor(c * 0.78) + ")";
          g.fillRect(x0 + j * cell, y0 + i * cell, cell, cell);
        }
      }
      function rel(k) {
        const A = recon(k);
        let num = 0, den = 0;
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
          const d = A[i][j] - full[i][j];
          num += d * d; den += full[i][j] * full[i][j];
        }
        return Math.sqrt(num / (den + 1e-12));
      }
      function draw(k) {
        const g = ctx.g;
        g.fillStyle = "#fffaf1"; g.fillRect(0, 0, ctx.w, ctx.h);
        drawImg(g, full, 40, 28);
        drawImg(g, recon(k), 360, 28);
        g.fillStyle = "#6a6358"; g.font = "12px Figtree,sans-serif";
        g.fillText("full rank-8 picture", 40, 22);
        g.fillText("rank-" + k + " sketch (LoRA / compression)", 360, 22);
        const e = rel(k);
        stage.querySelector("#st").textContent = "relative Frobenius error " + e.toFixed(3);
        if (k >= 4) AL.mark("rankk", "Low rank keeps the loud structure");
      }
      draw(1);
      stage.querySelector("#k").oninput = function (e) {
        const k = Number(e.target.value);
        stage.querySelector("#kv").textContent = String(k);
        draw(k);
        AL.coach(side, "What to notice",
          "<p>The first singular pieces hold the blob and the stripe. Later pieces are speckle. LoRA fine-tunes in that cheap span. PCA is the same drawing for data, not weights.</p>",
          [{ ok: k >= 4, text: "Raise k until the sketch looks like the original" }]
        );
      };
      AL.coach(side, "What to notice",
        "<p>k=1 is a blurry outer product. That is already a model of the picture.</p>",
        [{ ok: false, text: "Move k" }]
      );
    },
  });
})();
