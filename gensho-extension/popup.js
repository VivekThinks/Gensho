const message = document.getElementById("message");

const seriesInput = document.getElementById("series");

// Remember the series name so the background worker can send it with every page
chrome.storage.local.get("series").then(({ series }) => {
  if (series) seriesInput.value = series;
});
seriesInput.addEventListener("input", () => {
  chrome.storage.local.set({ series: seriesInput.value.trim() });
});

document.getElementById("research").addEventListener("click", async () => {
  const name = seriesInput.value.trim();
  if (!name) {
    message.textContent = "Type a series name first.";
    return;
  }
  message.textContent = "Researching... this can take a minute.";
  const reply = await chrome.runtime.sendMessage({ type: "RESEARCH_SERIES", name });
  message.textContent = reply.ok
    ? `Saved: ${reply.terms} terms, ${reply.characters} characters.`
    : `Research failed: ${reply.error}`;
});

async function run(type) {
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    // Injecting twice is safe: the content script ignores a second injection
    await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["content.js"] });
    await chrome.tabs.sendMessage(tab.id, { type });
    window.close();
  } catch (error) {
    message.textContent = "Can't run on this page (try a normal website).";
    console.warn(error);
  }
}

document.getElementById("translate").addEventListener("click", () => run("GENSHO_TRANSLATE"));
document.getElementById("restore").addEventListener("click", () => run("GENSHO_RESTORE"));