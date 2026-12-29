// The home page: the sums of the listing, computed here on doubles; the tabs, the copy button and the theme.
(function () {
  "use strict";
  var COUNT = 20000, BLOCK = 256, THREADS = [1, 2, 4, 8, 16], SHOWN = 24;
  var seed = 1;

  function drawn() { // numbers of both signs over eight decades, exact products: conf.py draws the page's first with the same steps
    var state = seed, out = new Float64Array(COUNT);
    function next() { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state / 4294967296; }
    for (var i = 0; i < COUNT; ++i) { var part = next() - 0.35; out[i] = part * Math.pow(2, Math.floor(27 * next()) - 13); }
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
  function element(name, text, kind) { var e = document.createElement(name); if (kind) { e.className = kind; } e.textContent = text; return e; }
  function whole(value) { // the double's place among the doubles, in order: a negative one's bits grow with its size
    var view = new DataView(new ArrayBuffer(8)), bits;
    view.setFloat64(0, value);
    bits = view.getBigInt64(0);
    return bits < 0n ? -(2n ** 63n) - bits : bits;
  }
  function runs(bits, first, from, to, into) { // the bits that are not the first row's, under the red pencil
    for (var i = from; i < to;) {
      var wrong = bits[i] !== first[i], end = i;
      while (end < to && (bits[end] !== first[end]) === wrong) { ++end; }
      into.appendChild(wrong ? element("mark", bits.slice(i, end)) : document.createTextNode(bits.slice(i, end)));
      i = end;
    }
  }
  function fill(table, answers) {
    var body = table.tBodies[0], first = bitsOf(answers[0]);
    body.textContent = "";
    answers.forEach(function (answer, row) {
      var bits = bitsOf(answer), line = body.insertRow(), head = element("th", THREADS[row]), cell, lead, off = String(whole(answer) - whole(answers[0]));
      head.scope = "row"; line.appendChild(head);
      cell = line.insertCell();
      cell.appendChild(element("span", bits[0], "sign"));
      cell.appendChild(element("span", bits.slice(1, 12), "exponent"));
      lead = element("span", "", "lead-bits"); cell.appendChild(lead);
      runs(bits, first, 12, 64 - SHOWN, lead);
      runs(bits, first, 64 - SHOWN, 64, cell);
      line.appendChild(element("td", off === "0" ? "0" : off.replace("-", "\u2212").replace(/^(?=\d)/, "+"), off === "0" ? "ulp" : "ulp off"));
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
  var again = document.getElementById("again");
  again.hidden = false;
  again.addEventListener("click", function () { seed += 1; show(); });
  show();

  function copies(button, text) {
    var said = button.title;
    button.hidden = false;
    button.addEventListener("click", function () {
      function tell(kind, word) {
        button.classList.add(kind); button.title = word;
        setTimeout(function () { button.classList.remove(kind); button.title = said; }, 1600);
      }
      if (!navigator.clipboard) { tell("refused", "The browser refuses: select the text"); return; }
      navigator.clipboard.writeText(text()).then(function () { tell("done", "Copied"); }, function () { tell("refused", "The browser refuses: select the text"); });
    });
  }
  document.querySelectorAll("[data-copy]").forEach(function (button) { copies(button, function () { return document.getElementById(button.dataset.copy).textContent; }); });
  copies(document.getElementById("copy"), function () { return document.querySelector("[role=tabpanel]:not([hidden])").dataset.code; });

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

  // The theme, kept as the inner pages' theme keeps it: the system's until one is chosen.
  var root = document.documentElement, theme = document.getElementById("theme"), modes = ["auto", "light", "dark"], night = matchMedia("(prefers-color-scheme: dark)");
  function dress() {
    var mode = root.dataset.mode;
    root.dataset.theme = mode === "auto" ? (night.matches ? "dark" : "light") : mode;
    theme.title = "Theme: " + mode;
    theme.setAttribute("aria-label", "Theme: " + mode);
  }
  theme.hidden = false;
  theme.addEventListener("click", function () {
    root.dataset.mode = modes[(modes.indexOf(root.dataset.mode) + 1) % modes.length];
    dress();
    try { localStorage.setItem("mode", root.dataset.mode); localStorage.setItem("theme", root.dataset.theme); } catch (refused) { /* not kept */ }
  });
  night.addEventListener("change", dress);
  dress();
})();
