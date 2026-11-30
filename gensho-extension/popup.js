const message = document.getElementById("message");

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
