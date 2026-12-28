// The home page: the sums of the listing, computed here on doubles; the tabs, the copy button and the theme.
(function () {
  "use strict";
  var COUNT = 20000, BLOCK = 256, THREADS = [1, 2, 4, 8, 16], SHOWN = 24;
  var seed = 1;

  function drawn() { // numbers of both signs over eight decades: the rounding of a sum depends on its order
    var state = seed, out = new Float64Array(COUNT);
    function next() { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state / 4294967296; }
    for (var i = 0; i < COUNT; ++i) { out[i] = (next() - 0.35) * Math.pow(10, 8 * next() - 4); }
    return out;
  }
  function total(x, from, to) { var s = 0; for (var i = from; i < to; ++i) { s += x[i]; } return s; }
  function addUp(parts) { return total(parts, 0, parts.length); }
  function byThread(x, threads) { // each thread sums its own share, and the shares are added
    var parts = [];
    for (var t = 0; t < threads; ++t) { parts.push(total(x, Math.floor(t * COUNT / threads), Math.floor((t + 1) * COUNT / threads))); }
    return addUp(parts);
  }
  function byBlock(x, threads) { // the blocks are the same whoever sums them: a thread takes every `threads`-th
    var parts = new Array(Math.ceil(COUNT / BLOCK));
    for (var t = 0; t < threads; ++t) {
      for (var b = t; b < parts.length; b += threads) { parts[b] = total(x, b * BLOCK, Math.min(COUNT, (b + 1) * BLOCK)); }
    }
    return addUp(parts);
  }
  function bitsOf(value) {
    var view = new DataView(new ArrayBuffer(8));
    view.setFloat64(0, value);
    return [0, 4].map(function (at) { return ("0".repeat(32) + view.getUint32(at).toString(2)).slice(-32); }).join("");
  }
  function span(text, name) { var s = document.createElement("span"); s.className = name; s.textContent = text; return s; }
  function fill(table, answers) { // the bits that are not the first row's, under the red pencil
    var body = table.tBodies[0], first = bitsOf(answers[0]);
    body.textContent = "";
    answers.forEach(function (answer, row) {
      var bits = bitsOf(answer), line = body.insertRow(), head = document.createElement("th"), cell;
      head.scope = "row"; head.textContent = THREADS[row]; line.appendChild(head);
      cell = line.insertCell();
      cell.title = String(answer);
      cell.appendChild(span(bits.slice(0, 12), "head"));
      for (var i = 12; i < 64; ++i) { cell.appendChild(span(bits[i], (bits[i] !== first[i] ? "wrong" : "") + (i < 64 - SHOWN ? " lead-bits" : ""))); }
    });
    return new Set(answers.map(bitsOf)).size;
  }
  function show() {
    var x = drawn();
    var apart = fill(document.getElementById("by-thread"), THREADS.map(function (t) { return byThread(x, t); }));
    var same = fill(document.getElementById("by-block"), THREADS.map(function (t) { return byBlock(x, t); }));
    document.getElementById("verdict").textContent = "Five numbers of threads: " + (apart === 1 ? "one answer this time" : apart + " different answers") +
      " with one piece for each thread, " + (same === 1 ? "one answer" : same + " answers") + " with the same pieces for all.";
  }
  document.getElementById("count").textContent = COUNT.toLocaleString("en");
  document.getElementById("again").addEventListener("click", function () { seed += 1; show(); });
  show();

  document.querySelectorAll("[data-copy]").forEach(function (button) {
    button.addEventListener("click", function () {
      navigator.clipboard.writeText(document.getElementById(button.dataset.copy).textContent).then(function () {
        button.textContent = "Copied";
        setTimeout(function () { button.textContent = "Copy"; }, 1600);
      });
    });
  });

  var tabs = Array.prototype.slice.call(document.querySelectorAll("[role=tab]"));
  function choose(tab) {
    tabs.forEach(function (other) {
      var on = other === tab;
      other.setAttribute("aria-selected", on);
      other.tabIndex = on ? 0 : -1;
      document.getElementById(other.getAttribute("aria-controls")).hidden = !on;
    });
  }
  tabs.forEach(function (tab, at) {
    tab.addEventListener("click", function () { choose(tab); });
    tab.addEventListener("keydown", function (event) {
      var step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (step) { var next = tabs[(at + step + tabs.length) % tabs.length]; choose(next); next.focus(); }
    });
  });

  // The theme under the names the inner pages' theme keeps it by.
  var root = document.documentElement, theme = document.getElementById("theme");
  function name() { theme.textContent = root.dataset.theme === "dark" ? "Light" : "Dark"; }
  theme.addEventListener("click", function () {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("mode", root.dataset.theme); localStorage.setItem("theme", root.dataset.theme); } catch (refused) { /* not kept */ }
    name();
  });
  name();
})();
