/**
 * background.js — Service Worker
 *
 * Responsibilities:
 * 1. Register the right-click context menu on install
 * 2. On click: store loading state → open results window → fetch image → call API → store result
 *
 * Why a service worker?
 * Manifest V3 replaced persistent background pages with service workers.
 * They spin up on demand and terminate when idle — no persistent state in memory.
 * That's why we use chrome.storage.session for passing data to results.html.
 */
importScripts('config.js', 'access.js');
const { DEMO_KEY, DEFAULT_API_URL } = AON;

const MENU_ID = 'aon-analyze';
const PICK_ID = 'aon-pick';           // for images a right-click can't reach (see picker.js)
const MAX_PX = 1500;
const TIMEOUT_MS = 90000;           // free hosting can take up to a minute to wake
const UPLOAD_TYPES = ['image/jpeg', 'image/png'];

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({ id: MENU_ID, title: 'Check with To AI or Not to AI', contexts: ['image'] });
    chrome.contextMenus.create({ id: PICK_ID, title: 'Pick an image to check…', contexts: ['page', 'link', 'frame'] });
  });
  syncPassiveScript();
});
chrome.runtime.onStartup.addListener(syncPassiveScript);

// Right-click flow: one storage record per analysis, so several windows never collide.
// If the image lives on a site we may not read yet, the results window asks for access
// first (a permission prompt needs a click) and then sends 'aon-run' to continue.
chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (info.menuItemId === MENU_ID) startCheck(info.srcUrl);
  else if (info.menuItemId === PICK_ID && tab?.id !== undefined) startPicker(tab.id, info.frameId);
});

// The picker runs in the page only after this click, which is what the activeTab permission allows.
// In an embedded frame from another site that can fail, so fall back to the page itself.
async function startPicker(tabId, frameId = 0) {
  for (const frame of new Set([frameId, 0])) {
    try {
      await chrome.scripting.executeScript({ target: { tabId, frameIds: [frame] }, files: ['picker.js'] });
      return;
    } catch { /* try the next frame */ }
  }
  // Still nothing: a page Chrome doesn't let extensions touch (file:// without file access, policy-blocked sites).
}

async function startCheck(srcUrl) {
  if (!/^(https?:|data:image\/)/.test(srcUrl || '')) return;

  const settings = await getSettings();
  const id = crypto.randomUUID();
  const record = { imageUrl: srcUrl, filename: filenameFrom(srcUrl), mode: settings.mode };
  const allowed = await canReach(srcUrl);

  await chrome.storage.session.set({
    [`analysis:${id}`]: allowed
      ? { ...record, status: 'loading', startedAt: Date.now() }
      : { ...record, status: 'needs-access' },
  });
  chrome.windows.create({
    url: chrome.runtime.getURL(`results.html?id=${id}`), type: 'popup', width: 460, height: 640, focused: true,
  });
  if (allowed) runAnalysis(id);
}

async function runAnalysis(id) {
  const key = `analysis:${id}`;
  const record = (await chrome.storage.session.get(key))[key];
  if (!record) return;
  const settings = await getSettings();
  const base = { imageUrl: record.imageUrl, filename: record.filename, mode: settings.mode };

  await chrome.storage.session.set({ [key]: { ...base, status: 'loading', startedAt: Date.now() } });
  try {
    const result = await analyze(record.imageUrl, settings);
    await chrome.storage.session.set({ [key]: { ...base, status: 'success', result, apiUrl: settings.apiUrl } });
  } catch (err) {
    await chrome.storage.session.set({ [key]: { ...base, status: 'error', error: friendly(err) } });
  }
}

// Passive badges: the badge script is registered only while passive mode is on AND
// all-sites access is granted, so the extension adds nothing to pages otherwise.
async function syncPassiveScript() {
  const { passiveBadge } = await chrome.storage.sync.get({ passiveBadge: false });
  const allowed = await chrome.permissions.contains(ALL_SITES);
  if (passiveBadge && !allowed) await chrome.storage.sync.set({ passiveBadge: false });  // access was revoked

  const registered = await chrome.scripting.getRegisteredContentScripts({ ids: [PASSIVE_SCRIPT_ID] });
  const wanted = passiveBadge && allowed;
  if (wanted && !registered.length) {
    await chrome.scripting.registerContentScripts([{
      id: PASSIVE_SCRIPT_ID, matches: ['<all_urls>'], js: ['config.js', 'content.js'], runAt: 'document_idle',
    }]);
  } else if (!wanted && registered.length) {
    await chrome.scripting.unregisterContentScripts({ ids: [PASSIVE_SCRIPT_ID] });
  }
}

chrome.storage.onChanged.addListener((changes, area) => {
  if (area === 'sync' && changes.passiveBadge) syncPassiveScript();
});
chrome.permissions.onAdded.addListener(syncPassiveScript);
chrome.permissions.onRemoved.addListener(syncPassiveScript);

// Passive badges: content scripts ask us to fetch, because this worker is not bound by page CORS.
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (sender.id !== chrome.runtime.id) return;
  if (msg?.type === 'aon-run' && typeof msg.id === 'string') { runAnalysis(msg.id); return; }
  if (msg?.type === 'aon-picked' && typeof msg.src === 'string') { startCheck(msg.src); return; }
  if (msg?.type !== 'aon-predict' || !/^https?:/.test(msg.src || '')) return;
  getSettings()
    .then((s) => analyze(msg.src, { ...s, mode: 'predict' }))
    .then((result) => sendResponse({ ok: true, result }))
    .catch((err) => sendResponse({ ok: false, error: friendly(err) }));
  return true;                      // keep the channel open for the async reply
});

async function getSettings() {
  const s = await chrome.storage.sync.get({ apiKey: DEMO_KEY, apiUrl: DEFAULT_API_URL, mode: 'explain' });
  return { ...s, apiUrl: s.apiUrl.replace(/\/$/, '') };
}

async function analyze(imageUrl, { apiKey, apiUrl, mode }) {
  const source = await fetch(imageUrl);
  if (!source.ok) throw Object.assign(new Error('image'), { imageStatus: source.status });
  const blob = await toUploadable(await source.blob());

  const form = new FormData();
  const name = filenameFrom(imageUrl).replace(/\.\w+$/, '') + (blob.type === 'image/png' ? '.png' : '.jpg');
  form.append('file', blob, name);

  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
  try {
    const res = await fetch(`${apiUrl}/v1/inference/${mode === 'explain' ? 'explain' : 'predict'}`, {
      method: 'POST', headers: { 'X-API-Key': apiKey }, body: form, signal: ctrl.signal,
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));     // the server's reason, when it gives one
      throw Object.assign(new Error('http'), { status: res.status, detail: body?.detail });
    }
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

// WebP, AVIF and GIF are re-encoded to JPEG; large images are shrunk.
async function toUploadable(blob) {
  const bitmap = await createImageBitmap(blob);
  const scale = Math.min(1, MAX_PX / Math.max(bitmap.width, bitmap.height));
  if (UPLOAD_TYPES.includes(blob.type) && scale === 1) { bitmap.close(); return blob; }
  const w = Math.round(bitmap.width * scale);
  const h = Math.round(bitmap.height * scale);
  const ctx = new OffscreenCanvas(w, h).getContext('2d');
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(bitmap, 0, 0, w, h);
  bitmap.close();
  return ctx.canvas.convertToBlob({ type: 'image/jpeg', quality: 0.92 });
}

function friendly(err) {
  const byStatus = {
    400: 'Unsupported or unreadable image.',
    401: 'The key was refused. Check it in the extension popup.',
    413: 'The image is too large.',
    429: 'Rate limit reached. Wait a moment, or switch to Fast mode in the popup.',
    500: 'The model stumbled on this image. Try another one.',
  };
  // a 400 carries a reason written for people ("Image too small..."); other codes get our own wording
  if (err.status === 400 && typeof err.detail === 'string') return err.detail;
  if (err.status) return byStatus[err.status] || `The server answered ${err.status}.`;
  if (err.imageStatus) return `Could not download the image (HTTP ${err.imageStatus}).`;
  if (err.name === 'AbortError') return 'The server took too long to answer. It may be waking up, so try again.';
  if (err instanceof TypeError) return 'Could not reach the server or the image.';
  return 'This image could not be read.';
}

function filenameFrom(url) {
  if (/^data:/.test(url)) return 'image.jpg';     // a data: address has no name, only bytes
  try { return new URL(url).pathname.split('/').filter(Boolean).pop() || 'image.jpg'; }
  catch { return 'image.jpg'; }
}
