# Chrome Web Store listing: To AI or Not to AI

> Last updated: 2026-12-02 · Everything to copy into the developer dashboard, in the order the form asks for it.

---

## 1. Package

Build the ZIP with `manifest.json` at its root (not inside an `extension/` folder):

```bash
cd ~/to-ai-or-not-to-ai/extension && zip -r ../aon-extension-$(grep -oP '"version":\s*"\K[^"]+' manifest.json).zip . -x '*.DS_Store' && cd ..
```

---

## 2. Store listing tab

**Name** (must match `manifest.json`)
```
To AI or Not to AI
```

**Summary** (comes from the manifest `description`, 132 characters max)
```
One click for an honest verdict: is this image AI-made or not? No bluffing when it's unsure.
```

**Description** (plain text; the store strips markdown)
```
To AI, or not to AI: that is the question.

That sea view on the rental site. That listing's spotless living room. That profile photo that's just a little too perfect. Right-click the image and ask whether a camera took it or an AI made it.

To AI or Not to AI sends the image you choose to a detection model and shows its verdict in a small window. It would rather say "I'm not sure" than guess.

THE CAST
• Human Made: "Born of mortal hands."
• AI Generated: "A machine's cold forgery."
• Uncertain, leaning real: "There are more things in heaven and earth."
• Uncertain, leaning AI: "Methinks the lady doth protest too much."
• Uncertain: "Neither here nor there."

WHAT YOU GET
• A verdict with the model's confidence, on a scale from Real to AI
• The Mousetrap: a heatmap of the parts of the image that drove the decision
• Fast mode: the verdict alone, quicker
• An image picker for sites that hide their photos behind invisible layers
• Optional Passive Badge Mode: small badges on large images as you browse (off by default)
• Up and down arrows to tell the model when it got it right or wrong

HOW TO USE
1. Right-click any image and choose "Check with To AI or Not to AI".
2. Some sites cover their photos, so that menu item doesn't appear. Right-click anywhere on the page and choose "Pick an image to check…" instead.
3. The first time you check an image on a site, the extension asks for permission to read images from that site. You can allow just that site.
4. The verdict appears in a small window. "Open full analysis" opens the web playground for a closer look.

The public demo server is built in, so it works straight after installing. It runs on free hosting that sleeps when idle, so the first check of the day can take up to a minute. Later checks are quick.

WHAT IT WON'T PRETEND
• A verdict is a probability, not proof. Weigh it alongside other evidence.
• It is built for photographs. Screenshots, drawings, memes and heavily edited images are outside what it can judge.
• Image generators keep changing, and newer ones can fool it. When the evidence is thin, it says Uncertain instead of guessing.

UNDER THE HOOD
An open-source project: a deep-learning model behind a small web API, with an honest uncertainty zone and the model version stamped on every answer. The whole thing, from training to this extension, is on GitHub.

PRIVACY
Only the images you choose are sent for analysis (or, with Passive Badge Mode on, large images on the pages you visit). The image itself is not stored on the server. A short log keeps the file name, the verdict and its confidence. Nothing is sold or used for advertising. Full policy: https://to-ai-or-not-to-ai.onrender.com/privacy

PERMISSIONS
• Right-click menu: adds "Check with To AI or Not to AI" to images, and "Pick an image to check…" elsewhere on the page.
• Current tab, only after you choose "Pick an image to check…": shows the picker so you can choose a photo.
• Access to other sites: asked for only when you need it, to download the image you chose. You can allow a single site, and remove access at any time.

SUPPORT AND SOURCE
Questions, bugs and ideas: https://github.com/gismal/to-ai-or-not-to-ai/issues
Web playground: https://to-ai-or-not-to-ai.onrender.com

WHAT'S NEW IN 1.4
Some sites hide their photos behind invisible layers. Now a picker looks through them. Also new: site access is asked for only when it's needed, and a quill keeps you company while the server wakes up.

```

**Category:** Tools (under Productivity). If the dashboard offers Photos, that fits too.

**Language:** English

**Homepage URL**
```
https://to-ai-or-not-to-ai.onrender.com
```

**Support URL**
```
https://github.com/gismal/to-ai-or-not-to-ai/issues
```

### Graphics

| Asset | Size | Status | Content |
|---|---|---|---|
| Store icon | 128×128 PNG | ✅ `icons/icon128.png` | |
| Screenshot 1 | 1280×800 | ✅ `docs/store/captioned-1-uncertain-heatmap.png` | Act I · The Mousetrap: Uncertain with heatmap on a car listing |
| Screenshot 2 | 1280×800 | ✅ `docs/store/captioned-2-booking-badges.png` | Act II · The Badges: passive badges on hotel photos |
| Screenshot 3 | 1280×800 | ✅ `docs/store/captioned-3-ai-generated.png` | Act III · The Forgery: AI Generated, 99.1% |
| Screenshot 4 | 1280×800 | ✅ `docs/store/captioned-4-human-made.png` | Act IV · Mortal Hands: Human Made on Unsplash |
| Screenshot 5 | 1280×800 | ✅ `docs/store/captioned-5-picker.png` | Act V · The Picker on a listing page |
| Small promo tile | 440×280 | ✅ `docs/store/promo-tile-440x280.png` | Wordmark, "No bluffing when it's unsure.", the bar on Uncertain |

---

## 3. Privacy practices tab

**Single purpose**
```
Tells the user whether an image they choose on a web page was more likely taken by a camera or generated by AI.
```

**Permission justifications**

`contextMenus`
```
Adds two items to the right-click menu: "Check with To AI or Not to AI" on images, and "Pick an image to check…" elsewhere on the page, for photos a right-click can't reach. These menu items are the main way a user starts a check; nothing is analysed until they click one.
```

`activeTab`
```
Used only when the user chooses "Pick an image to check…" from the right-click menu. Some sites cover their photos with a transparent layer, so a normal right-click can't reach the image. After that click, the extension shows a picker on the current tab so the user can choose the photo. No access is kept after the tab changes.
```

`storage`
```
Saves the user's settings (Fast or Mousetrap mode, the Passive Badge Mode toggle, and an optional custom server address and access key). It also passes the result of a check from the background to the result window while that window is open; this temporary copy is cleared when the window closes.
```

`scripting`
```
Used for two features the user switches on themselves. (1) Passive Badge Mode: when the user turns it on and grants site access, the extension registers its own packaged script that places small verdict badges on large images, and unregisters it when the mode is turned off or access is removed. (2) The image picker: when the user chooses "Pick an image to check…", the extension runs its packaged picker script on the current tab. No remote code is run.
```

Host permission `https://to-ai-or-not-to-ai.onrender.com/*`
```
This is the extension's own analysis server. The image the user chose is uploaded here to get a verdict, and the user's optional right/wrong vote is sent here.
```

Optional host permission `<all_urls>`
```
Not granted at install. It is requested at the moment it is needed, from a click: (1) when the user checks an image hosted on another site, the extension must download that image to analyse it, and the user can choose to allow only that one site; (2) when the user turns on Passive Badge Mode, which badges images on the pages they visit; (3) when the user points the extension at their own analysis server. Access can be removed at any time in Chrome's extension settings, which also turns Passive Badge Mode off.
```

**Remote code:** No, I am not using remote code. (The result window loads a font stylesheet from Google Fonts. That is CSS, not executable code; all JavaScript ships in the package.)

**Data usage: what is collected**

| Category | Tick? | Why |
|---|---|---|
| Personally identifiable information | No | |
| Health information | No | |
| Financial and payment information | No | |
| Authentication information | No | The optional access key stays in the user's own Chrome storage and is only sent to the server the user chose. The built-in demo key is public. |
| Personal communications | No | |
| Location | **Yes** | The server sees the IP address and uses it for rate limiting; it may appear in hosting logs. The form lists IP address under Location. |
| Web history | No | No list of visited pages is collected. The image's file name comes from its address, which the privacy policy discloses. |
| User activity | No | Votes are explicit feedback the user chooses to send, not activity tracking. |
| Website content | **Yes** | The images the user chooses (and, with Passive Badge Mode, large images on pages they visit) are uploaded for analysis. The image is not stored. |

**Certifications** (tick all three)
- I do not sell or transfer user data to third parties, outside of the approved use cases
- I do not use or transfer user data for purposes that are unrelated to my item's single purpose
- I do not use or transfer user data to determine creditworthiness or for lending purposes

**Privacy policy URL**
```
https://to-ai-or-not-to-ai.onrender.com/privacy
```

---

## 4. Distribution tab

- **Visibility:** Public
- **Regions:** All regions
- **Publishing:** tick "defer publishing" if offered, so you choose the launch moment after approval (you then have 30 days to publish).

## 5. Account

- **Publisher name:** Göksu Ismal
- **Contact email:** goksu.develops@gmail.com

---

## Before you press Submit

- [x] Production `/privacy` shows "December 2026" and "Check with To AI or Not to AI"
- [x] The ZIP has `manifest.json` at its root and loads unpacked without errors
- [x] At least one 1280×800 screenshot
- [x] The listing makes no claim the extension can't back up (no "100% accurate", no "detects any AI")
- [x] feat/image-picker released to main; production /privacy shows the "Pick an image to check…" item
- [x] Picker tested on Sahibinden, Hürriyet Emlak, Instagram and a normal site

## After approval

- [x] Change the playground's Act I text from "Coming soon to the Chrome Web Store…" to the store link
- [x] Release `fix/redis-and-pool`

## Version history

| Version | Date | Changes | Status |
|---|---|---|---|
| 1.4.0 | 2026-12-02 | First store submission: site access on demand, image picker for covered photos, quill loading screen, scope notes on the verdict | Submitted 03.12.2026 |
| 1.4.1 | 2026-12-11 | Clearer error messages: a refused image now says why (e.g. too small), the rate-limit message points to Fast mode, and a model failure gets a plain sentence | Published 13.12.2026 |
| 1.4.2 | 2026-12-14 | Looks like the website: the same fonts, sizes and colours (shared tokens.css). The popup shows how to use it first (both right-click menus), the mode buttons say what each mode gives, bigger buttons, readable error text. A Human Made verdict now says how human, e.g. "95% human-made" | Submitted 14.12.2026 |


## Review notes

_(Rejection reasons and fixes go here, if any.)_
