/* The reply to the one-time link (g9 step 2). It keeps the page key that the
   reply carries, then opens the viewer. localStorage belongs to one scheme,
   host and port, so a server on another port cannot read it. */
(function () {
  "use strict";
  try {
    const key = document.querySelector('meta[name="hades-page-key"]').content;
    localStorage.setItem("hades.viewer.pageKey", key);
  } catch {
    // Without the key every request of the viewer is refused, so stay here.
    document.getElementById("status").textContent =
      "This browser did not store its page key, so the viewer cannot load. " +
      "Allow site storage for this address, then start hades-viewer again.";
    return;
  }
  location.replace("/");
})();
