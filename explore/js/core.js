/* Agent Loop core: register rooms, progress, canvas, grid, MCTS. */
window.AL = (function () {
  const PROGRESS_KEY = "agent-loop-progress-v1";
  const rooms = [];
  const CHAPTERS = [
    { id: "world", title: "I · World", full: "I · Geometry of state" },
    { id: "cause", title: "II · Cause", full: "II · Belief and interventions" },
    { id: "memory", title: "III · Memory", full: "III · Long state" },
    { id: "act", title: "IV · Act", full: "IV · Look-ahead and imagination" },
    { id: "adapt", title: "V · Adapt", full: "V · When the plant changes" },
    { id: "math", title: "Workshop", full: "Math workshop" },
  ];
  const AGENT_PARTS = [
    { id: "world", label: "World" },
    { id: "cause", label: "Belief" },
    { id: "memory", label: "Memory" },
    { id: "act", label: "Imagine" },
    { id: "adapt", label: "Adapt" },
  ];

  let current = "hub";
  let chapterFilter = "all";
  let teardown = function () {};
  const progress = load();

  const els = {};

  function load() {
    try { return JSON.parse(localStorage.getItem(PROGRESS_KEY) || "{}"); }
    catch (e) { return {}; }
  }
  function save() {
    localStorage.setItem(PROGRESS_KEY, JSON.stringify(progress));
  }

  function register(room) {
    rooms.push(room);
  }

  function playable() {
    return rooms.filter(function (r) { return r.id !== "hub"; });
  }

  function byId(id) {
    for (let i = 0; i < rooms.length; i++) if (rooms[i].id === id) return rooms[i];
    return null;
  }

  function mark(id, insight) {
    const first = !progress[id];
    progress[id] = true;
    save();
    paintChrome();
    if (first) toast(insight || ("Insight: " + ((byId(id) && byId(id).title) || id)));
  }

  function toast(msg) {
    const t = document.createElement("div");
    t.className = "toast";
    t.textContent = msg;
    document.body.appendChild(t);
    setTimeout(function () { t.remove(); }, 2200);
  }

  function doneCount() {
    return playable().filter(function (r) { return progress[r.id]; }).length;
  }

  function chapterDone(ch) {
    const list = playable().filter(function (r) { return r.chapter === ch; });
    return list.length && list.every(function (r) { return progress[r.id]; });
  }

  function paintChrome() {
    const total = playable().length;
    const n = doneCount();
    els.meter.innerHTML =
      "<div>" + n + " / " + total + " insights</div>" +
      "<div class='track'><div class='fill' style='width:" + (100 * n / Math.max(total, 1)) + "%'></div></div>";

    els.agent.innerHTML = AGENT_PARTS.map(function (p, i) {
      return (i ? "<i>→</i>" : "") + "<span class='" + (chapterDone(p.id) ? "lit" : "") + "'>" + p.label + "</span>";
    }).join("");

    els.chapters.innerHTML =
      "<button type='button' data-ch='all' aria-current='" + (chapterFilter === "all") + "'>All</button>" +
      CHAPTERS.map(function (c) {
        return "<button type='button' data-ch='" + c.id + "' aria-current='" + (chapterFilter === c.id) + "'>" +
          c.title + (chapterDone(c.id) ? " ✓" : "") + "</button>";
      }).join("");

    const visible = ["hub"].concat(
      playable()
        .filter(function (r) { return chapterFilter === "all" || r.chapter === chapterFilter; })
        .map(function (r) { return r.id; })
    );
    els.nav.innerHTML = visible.map(function (id) {
      if (id === "hub") {
        return "<button type='button' data-room='hub'" + (current === "hub" ? " aria-current='page'" : "") + ">Hub</button>";
      }
      const r = byId(id);
      return "<button type='button' data-room='" + r.id + "' class='" + (progress[r.id] ? "done" : "") + "'" +
        (current === r.id ? " aria-current='page'" : "") + ">" + r.nav + "</button>";
    }).join("");
  }

  function go(id) {
    teardown();
    teardown = function () {};
    current = id || "hub";
    if (location.hash !== "#" + current) history.replaceState(null, "", "#" + current);
    paintChrome();
    if (current === "hub") renderHub();
    else {
      const room = byId(current);
      if (!room) { renderHub(); return; }
      teardown = room.render(els.stage, els.coach) || function () {};
    }
    els.stage.focus();
  }

  function nextId(id) {
    const list = playable();
    for (let i = 0; i < list.length; i++) {
      if (list[i].id === id && list[i + 1]) return list[i + 1].id;
    }
    return "hub";
  }

  function hood(room, extra) {
    const nxt = nextId(room.id);
    return (
      "<p class='hint'>Open the hood: <a href='" + room.link + "'>" + (room.linkLabel || "matching notebook") + "</a>. " +
      (extra || "") + "</p>" +
      "<div class='nextbar'><button class='act' type='button' data-next='" + nxt + "'>Next room</button></div>"
    );
  }

  function mount(stage, room, body) {
    stage.innerHTML =
      "<p class='chapter-tag'>" + room.chapterFull + "</p>" +
      "<h2>" + room.title + "</h2>" +
      "<p class='lede'>" + room.lede + "</p>" +
      (room.formula ? "<p class='formula'>" + room.formula + "</p>" : "") +
      body +
      hood(room, room.hoodExtra || "");
    const nb = stage.querySelector("[data-next]");
    if (nb) nb.onclick = function () { go(nb.dataset.next); };
  }

  function coach(el, title, html, checks) {
    el.innerHTML = "<h2>" + title + "</h2>" + html +
      (checks ? "<ul class='checks'>" + checks.map(function (c) {
        return "<li class='" + (c.ok ? "got" : "") + "'>" + c.text + "</li>";
      }).join("") + "</ul>" : "");
  }

  function hidpi(canvas, w, h) {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.width = "100%";
    canvas.style.maxWidth = w + "px";
    const g = canvas.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { g: g, w: w, h: h };
  }

  function loop(fn) {
    let raf = 0;
    function tick(t) { fn(t); raf = requestAnimationFrame(tick); }
    raf = requestAnimationFrame(tick);
    return function () { cancelAnimationFrame(raf); };
  }

  function pointerX(canvas, e) {
    const r = canvas.getBoundingClientRect();
    return (e.clientX - r.left) / r.width;
  }
  function pointerY(canvas, e) {
    const r = canvas.getBoundingClientRect();
    return (e.clientY - r.top) / r.height;
  }

  /* Grid world shared by Think / Dream */
  const G = {
    N: 5,
    WALLS: { 3: 1, 8: 1, 13: 1 },
    TRAP: 6,
    GOAL: 4,
    START: 20,
    ACTS: [
      { id: "U", di: -1, dj: 0 },
      { id: "D", di: 1, dj: 0 },
      { id: "L", di: 0, dj: -1 },
      { id: "R", di: 0, dj: 1 },
    ],
  };
  function ij(s) { return [Math.floor(s / G.N), s % G.N]; }
  function idx(i, j) { return i * G.N + j; }
  function kind(s) {
    if (G.WALLS[s]) return "wall";
    if (s === G.TRAP) return "trap";
    if (s === G.GOAL) return "goal";
    return "empty";
  }
  function legal(s, trapIsTrap) {
    if (s === G.GOAL) return [];
    if (s === G.TRAP && trapIsTrap) return [];
    const p = ij(s);
    const out = [];
    for (let k = 0; k < G.ACTS.length; k++) {
      const a = G.ACTS[k];
      const ni = p[0] + a.di, nj = p[1] + a.dj;
      if (ni < 0 || nj < 0 || ni >= G.N || nj >= G.N) continue;
      const ns = idx(ni, nj);
      if (G.WALLS[ns]) continue;
      out.push(a);
    }
    return out;
  }
  function step(s, a, trapIsTrap) {
    const p = ij(s);
    const ni = p[0] + a.di, nj = p[1] + a.dj;
    if (ni < 0 || nj < 0 || ni >= G.N || nj >= G.N) return { s: s, r: -0.02, done: false };
    const ns = idx(ni, nj);
    if (G.WALLS[ns]) return { s: s, r: -0.02, done: false };
    if (ns === G.GOAL) return { s: ns, r: 1, done: true };
    if (ns === G.TRAP && trapIsTrap) return { s: ns, r: -1, done: true };
    return { s: ns, r: -0.02, done: false };
  }
  function mcts(start, trapIsTrap, sims) {
    const visits = new Float64Array(G.N * G.N);
    const table = {};
    function rollout(s) {
      let total = 0, g = 1;
      for (let k = 0; k < 24; k++) {
        const acts = legal(s, trapIsTrap);
        if (!acts.length) break;
        const a = acts[Math.floor(Math.random() * acts.length)];
        const t = step(s, a, trapIsTrap);
        total += g * t.r;
        g *= 0.95;
        s = t.s;
        if (t.done) break;
      }
      return total;
    }
    function uct(s, depth) {
      visits[s] += 1;
      if (depth > 20) return 0;
      const acts = legal(s, trapIsTrap);
      if (!acts.length) return 0;
      const key = s + (trapIsTrap ? "T" : "M");
      if (!table[key]) table[key] = acts.map(function (a) { return { a: a, n: 0, w: 0 }; });
      const stats = table[key];
      let pick = 0, best = -Infinity;
      for (let i = 0; i < stats.length; i++) {
        const q = stats[i].n ? stats[i].w / stats[i].n : 0;
        const u = q + 1.25 * Math.sqrt(Math.log(visits[s] + 1) / (stats[i].n + 1e-6));
        if (u > best) { best = u; pick = i; }
      }
      const t = step(s, stats[pick].a, trapIsTrap);
      const v = t.done ? t.r : t.r + 0.95 * (stats[pick].n === 0 ? rollout(t.s) : uct(t.s, depth + 1));
      stats[pick].n += 1;
      stats[pick].w += v;
      return v;
    }
    for (let i = 0; i < sims; i++) uct(start, 0);
    const root = table[start + (trapIsTrap ? "T" : "M")] || [];
    let bestA = null, bestN = -1, bestQ = 0;
    for (let i = 0; i < root.length; i++) {
      if (root[i].n > bestN) { bestN = root[i].n; bestA = root[i].a; bestQ = root[i].w / root[i].n; }
    }
    return { visits: visits, bestA: bestA, bestQ: bestQ, root: root };
  }
  function boardHtml(you, ghost, visits) {
    let max = 1;
    if (visits) for (let i = 0; i < visits.length; i++) max = Math.max(max, visits[i]);
    let html = "<div class='grid-board' role='grid'>";
    for (let s = 0; s < 25; s++) {
      const k = kind(s);
      const label = k === "wall" ? "" : k === "trap" ? "T" : k === "goal" ? "G" : s === G.START ? "S" : "";
      const cls = [k, s === you ? "you" : "", s === ghost ? "ghost" : "", visits && visits[s] > 0.12 * max ? "hot" : ""].join(" ");
      html += "<button type='button' class='" + cls + "' " + (k === "wall" ? "disabled" : "") + ">" +
        (s === you ? "@" : label) + "</button>";
    }
    return html + "</div>";
  }

  function renderHub() {
    const grouped = CHAPTERS.map(function (c) {
      const cards = playable().filter(function (r) { return r.chapter === c.id; }).map(function (r) {
        return "<button class='card' type='button' data-go='" + r.id + "'>" +
          "<div class='n'>" + r.verb + (progress[r.id] ? " · done" : "") + "</div>" +
          "<h3>" + r.title + "</h3><p>" + r.blurb + "</p></button>";
      }).join("");
      return "<section class='chapter-block'><h3>" + c.full + "</h3><div class='grid-cards'>" + cards + "</div></section>";
    }).join("");
    els.stage.innerHTML =
      "<h2>Build an agent that does more than parrot</h2>" +
      "<p class='lede'>A language model predicts what usually comes next. You will play the missing pieces: a world with attractors, a belief that updates, an action that is an intervention, memory with a lifetime, search that looks ahead, a dream that can lie, and a policy that breaks when the plant changes.</p>" +
      "<p class='formula'>observe → infer → imagine → plan → act → adapt</p>" +
      "<div class='hub'>" + grouped + "</div>";
    els.stage.querySelectorAll("[data-go]").forEach(function (b) {
      b.onclick = function () { go(b.dataset.go); };
    });
    coach(
      els.coach,
      "How to play",
      "<p>Each room is one idea. Poke it, predict, then take the notebook link if you want the proof.</p>" +
      "<p><strong>Intervene</strong> and <strong>Dream</strong> are the thesis of the repo.</p>" +
      "<p>About forty minutes for the campaign. Math workshop is optional.</p>" +
      "<p><a href='../START_HERE.md'>START_HERE notebooks</a></p>"
    );
  }

  function start() {
    els.stage = document.getElementById("stage");
    els.coach = document.getElementById("coach");
    els.nav = document.getElementById("nav");
    els.chapters = document.getElementById("chapters");
    els.meter = document.getElementById("meter");
    els.agent = document.getElementById("agent");
    els.chapters.addEventListener("click", function (e) {
      const b = e.target.closest("[data-ch]");
      if (!b) return;
      chapterFilter = b.dataset.ch;
      paintChrome();
    });
    els.nav.addEventListener("click", function (e) {
      const b = e.target.closest("[data-room]");
      if (b) go(b.dataset.room);
    });
    document.getElementById("reset").onclick = function () {
      if (!confirm("Clear all room checkmarks on this device?")) return;
      Object.keys(progress).forEach(function (k) { delete progress[k]; });
      save();
      go("hub");
    };
    window.addEventListener("hashchange", function () {
      const id = location.hash.replace(/^#/, "") || "hub";
      if (id !== current) go(id);
    });
    const initial = location.hash.replace(/^#/, "") || "hub";
    go(initial);
  }

  return {
    register: register,
    start: start,
    go: go,
    mark: mark,
    mount: mount,
    coach: coach,
    hidpi: hidpi,
    loop: loop,
    pointerX: pointerX,
    pointerY: pointerY,
    progress: progress,
    room: byId,
    grid: { G: G, legal: legal, step: step, mcts: mcts, board: boardHtml, kind: kind },
  };
})();
