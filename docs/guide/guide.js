// The guide's one script, for the home page and every chapter: the theme switch, the chapter list (open
// beside the text, folded on narrow screens), the left / right arrow keys between chapters, copy buttons
// and the journey's pause button. Everything works without it except those conveniences.
(function () {
  var root = document.documentElement;

  // theme: dark by default; the choice is shared with the exposition and remembered when storage works
  function store(k, v) { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) { return null; } }
  var tb = document.getElementById("themebtn");
  function paint() {
    var light = root.getAttribute("data-theme") === "light";
    tb.textContent = light ? "Dark theme" : "Light theme";
    tb.setAttribute("aria-label", light ? "Switch to the dark theme" : "Switch to the light theme");
  }
  if (tb) {
    paint();
    tb.addEventListener("click", function () {
      var next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
      root.setAttribute("data-theme", next); store("mapal-theme", next); paint();
    });
  }

  // the chapter list: always open beside the text, folded on narrow screens until asked for
  var box = document.getElementById("chapters"), wide = window.matchMedia("(min-width: 1001px)");
  if (box) {
    box.open = wide.matches;
    if (wide.addEventListener) wide.addEventListener("change", function () { if (wide.matches) box.open = true; });
    box.querySelector("summary").addEventListener("click", function (e) { if (wide.matches) e.preventDefault(); });
  }

  // left / right arrow keys: the previous and the next chapter (never while typing or with a modifier held)
  document.addEventListener("keydown", function (e) {
    if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    var t = e.target, tag = t && t.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (t && t.isContentEditable)) return;
    var link = document.querySelector('link[rel="' + (e.key === "ArrowLeft" ? "prev" : "next") + '"]');
    if (link) { e.preventDefault(); window.location.href = link.getAttribute("href"); }
  });

  // copy buttons: the <pre>'s text is the source
  function copyFallback(text) {
    var t = document.createElement("textarea"); t.value = text; t.setAttribute("readonly", "");
    t.style.position = "fixed"; t.style.opacity = "0"; document.body.appendChild(t); t.select();
    var ok = false; try { ok = document.execCommand("copy"); } catch (e) {} document.body.removeChild(t); return ok;
  }
  document.querySelectorAll(".hl-copy").forEach(function (b) {
    b.addEventListener("click", function () {
      var pre = document.getElementById(b.dataset.copy); if (!pre) return;
      var text = pre.textContent + (b.dataset.eol ? "\n" : "");
      function done(ok) { b.textContent = ok ? "Copied" : "Copy failed"; setTimeout(function () { b.textContent = "Copy"; }, 1600); }
      if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(function () { done(true); }, function () { done(copyFallback(text)); });
      else done(copyFallback(text));
    });
  });

  // the journey diagram's animation can be paused (it is off for prefers-reduced-motion)
  var j = document.getElementById("journey"), jp = document.getElementById("jpause");
  if (j && jp) {
    jp.addEventListener("click", function () {
      var p = !j.classList.contains("paused");
      j.classList.toggle("paused", p); jp.setAttribute("aria-pressed", p ? "true" : "false");
      jp.textContent = p ? "Play animation" : "Pause animation";
    });
  }
})();
