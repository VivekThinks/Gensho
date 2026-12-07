// Gensho background service worker.
// Downloads an image (the extension is allowed to fetch images from any site),
// sends it to the local Gensho backend, and returns the translated page image.

const API_URL = "http://127.0.0.1:8000";

// The backend accepts these formats
const EXTENSIONS = { "image/jpeg": "jpg", "image/png": "png", "image/webp": "webp" };

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message.type === "RESEARCH_SERIES") {
    researchSeries(message.name)
      .then(sendResponse)
      .catch((error) => sendResponse({ ok: false, error: String(error) }));
    return true;
  }
  if (message.type !== "TRANSLATE_IMAGE") return;

  translateImage(message.url)
    .then(sendResponse)
    .catch((error) => sendResponse({ ok: false, error: String(error) }));

  return true; // keep the message channel open for the async reply
});

async function translateImage(url) {
  const imageResponse = await fetch(url, { credentials: "include" });
  if (!imageResponse.ok) {
    return { ok: false, error: `Could not download image (HTTP ${imageResponse.status})` };
  }

  const blob = await imageResponse.blob();
  const extension = EXTENSIONS[blob.type];
  if (!extension) {
    return { ok: false, error: `Unsupported image type: ${blob.type || "unknown"}` };
  }

  const form = new FormData();
  form.append("file", blob, `page.${extension}`);

  // The series name typed in the popup lets the backend use that series' profile
  const { series } = await chrome.storage.local.get("series");
  const query = series ? `?series=${encodeURIComponent(series)}` : "";
  const apiResponse = await fetch(`${API_URL}/ocr${query}`, { method: "POST", body: form });
  const data = await apiResponse.json();
  if (!apiResponse.ok) {
    return { ok: false, error: data.detail || `Backend error (HTTP ${apiResponse.status})` };
  }

  return {
    ok: true,
    dataUrl: data.rendered_image, // null when the page had no dialogue to translate
    translationError: data.translation_error,
  };
}

// Asks the backend's research agent to build a profile for a series
async function researchSeries(name) {
  const response = await fetch(`${API_URL}/series/${encodeURIComponent(name)}/research`, {
    method: "POST",
  });
  const data = await response.json();
  if (!response.ok) return { ok: false, error: data.detail || `HTTP ${response.status}` };
  return {
    ok: true,
    terms: Object.keys(data.profile.glossary).length,
    characters: Object.keys(data.profile.characters).length,
  };
}