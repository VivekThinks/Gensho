// Gensho content script: runs inside the manhwa page.
// Finds the page images, asks the background worker to translate them, and swaps
// each image for the translated version.

(() => {
  if (window.__genshoLoaded) return; // injected more than once: do nothing
  window.__genshoLoaded = true;

  const MIN_SIZE = 300; // ignore icons, avatars, ads and thumbnails
  const CONCURRENCY = 3; // images translated at the same time

  let badge = null;
  let hideTimer = null;

  function showStatus(text, hideAfterMs) {
    if (!badge) {
      badge = document.createElement("div");
      Object.assign(badge.style, {
        position: "fixed",
        right: "16px",
        bottom: "16px",
        zIndex: "2147483647",
        padding: "10px 14px",
        borderRadius: "10px",
        background: "#1b1726",
        color: "#e9e4ff",
        font: "600 13px system-ui, sans-serif",
        boxShadow: "0 4px 18px rgba(0,0,0,0.4)",
      });
      document.documentElement.appendChild(badge);
    }
    badge.textContent = text;
    clearTimeout(hideTimer);
    if (hideAfterMs) {
      hideTimer = setTimeout(() => {
        badge.remove();
        badge = null;
      }, hideAfterMs);
    }
  }

  function findPanels() {
    return [...document.images].filter(
      (img) =>
        img.complete &&
        img.naturalWidth >= MIN_SIZE &&
        img.naturalHeight >= MIN_SIZE &&
        !img.dataset.genshoState
    );
  }

  async function translateAll() {
    const panels = findPanels();
    if (!panels.length) {
      showStatus("Gensho: no new page images found. Scroll so they load, then try again.", 6000);
      return;
    }

    let done = 0;
    let translated = 0;
    let failed = 0;
    let next = 0;

    async function translateOne(img) {
      img.dataset.genshoState = "working";
      img.style.outline = "3px solid #a78bfa";

      try {
        const url = img.currentSrc || img.src;
        const reply = await chrome.runtime.sendMessage({ type: "TRANSLATE_IMAGE", url });

        if (reply && reply.ok && reply.dataUrl) {
          img.dataset.genshoOriginal = url;
          img.removeAttribute("srcset");
          img.src = reply.dataUrl;
          img.dataset.genshoState = "done";
          translated++;
        } else if (reply && reply.ok) {
          img.dataset.genshoState = "nodialogue"; // nothing to translate on this one
        } else {
          img.dataset.genshoState = "";
          failed++;
          console.warn("[Gensho]", reply ? reply.error : "no reply", img);
        }
      } catch (error) {
        img.dataset.genshoState = "";
        failed++;
        console.warn("[Gensho]", error, img);
      }

      img.style.outline = "";
      done++;
      showStatus(`Gensho: translated ${done} of ${panels.length}...`);
    }

    // A few images at once: while one waits on the AI, another is being read
    async function worker() {
      while (next < panels.length) {
        await translateOne(panels[next++]);
      }
    }

    showStatus(`Gensho: translating ${panels.length} images...`);
    await Promise.all(Array.from({ length: Math.min(CONCURRENCY, panels.length) }, worker));

    let summary = `Gensho: translated ${translated} of ${panels.length} images`;
    if (failed) summary += `. ${failed} failed (is the backend running? see the console)`;
    showStatus(summary, 8000);
  }

  function restoreAll() {
    document.querySelectorAll("img[data-gensho-original]").forEach((img) => {
      img.src = img.dataset.genshoOriginal;
      delete img.dataset.genshoOriginal;
      delete img.dataset.genshoState;
    });
    showStatus("Gensho: original images restored", 4000);
  }

  chrome.runtime.onMessage.addListener((message) => {
    if (message.type === "GENSHO_TRANSLATE") translateAll();
    if (message.type === "GENSHO_RESTORE") restoreAll();
  });
})();