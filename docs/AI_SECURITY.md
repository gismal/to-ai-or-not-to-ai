# AI security

What could go wrong with To AI or Not to AI, how likely it is, what I've done about it, and what's still open.

I wrote this to practise the way the ISO standards think about risk, on a real project instead of a textbook example. The process comes from **ISO/IEC 23894** (AI risk management, built on ISO 31000): understand the context, find the risks, score them, decide what to do, and be honest about what's left. The controls are mapped to **ISO/IEC 27001:2022 Annex A** for general security and to **ISO/IEC 42001** for the AI-specific parts.

> This is practice, not a certified management system. I've mapped controls as carefully as I can, but check the numbers against the published standards before quoting them anywhere. 42001 is mapped only at the section level.

---

## What we're protecting

To AI or Not to AI is a website, a browser extension and an API that guess whether an image was made by AI. A small model (MobileNetV3-Small) gives one of five verdicts: human made, AI generated, or one of three shades of "honestly not sure". Each comes with a confidence score and, if you want, a heatmap of where it looked. People can vote on whether it got it right.

It runs on free tiers: the API on Render (one small instance that naps when idle), the database on Neon, Redis on Upstash, with Cloudflare in front. On Render's free plan only the web service runs, so there's no background worker in production. Training happens by hand on Kaggle, from a fixed commit of this repo.

The project is finished (December 2026). This register describes its final state.

The things worth protecting:

| Asset | Why it matters |
| --- | --- |
| The model and its thresholds | Tamper with these and every answer is wrong |
| The real API key | It opens the admin routes |
| Prediction logs and votes | They drive drift monitoring, and filenames can contain personal info |
| Uploaded images | People's pictures; they should never be kept |
| Staying online | One free instance is easy to knock over |

Who's affected, and what they need from it (27001 clause 4.2, interested parties):

| Interested party | What they need |
| --- | --- |
| People using the site and the extension | Honest answers, and their pictures not kept |
| The people *in* the pictures | Not to be judged by a guess, and not to end up in a log |
| Anyone a verdict gets used against | To know it's a probability, not proof |
| Me, running it | A service that stays up for free, and no secrets leaking |
| The cloud providers | Use within their free-tier terms |

Not covered here: the security of Render, Neon, Upstash, Kaggle and GitHub themselves. That's their job (27001 control 5.23 is the one about trusting your cloud providers).

---

## How risks are scored

These are my risk acceptance criteria (27001 clause 6.1.2). Each risk gets a likelihood and an impact from 1 to 3. Multiply them to get the level.

| Score | Likelihood | Impact |
| --- | --- | --- |
| **1** | Needs real skill, access or luck | Annoying, nothing lasting |
| **2** | Plausible for someone motivated | Wrong answers or downtime for many people, or personal data exposed |
| **3** | Easy, or already happening | Misleading results with real consequences, or admin access lost |

What the level means:

- **1–2, low:** fine. Write it down and move on.
- **3–4, medium:** fix it if the fix is cheap; otherwise keep an eye on it.
- **6–9, high:** fix it, or accept it out loud with a reason.

What I can do about a risk uses the four options from ISO/IEC 27005:

| In this document | ISO/IEC 27005 term | Meaning |
| --- | --- | --- |
| Reduce | Modification | Add or change a control so the risk gets smaller |
| Accept | Retention | Keep the risk, knowingly, and write down why |
| Avoid | Avoidance | Stop doing the thing that causes it (I did this once: automatic retraining, R3) |
| Share | Sharing | Let someone else carry part of it (the cloud providers, for their own platforms) |

Every risk has an owner. In a one-person project, that's me for all of them, which also means I'm the one who signs off on what's left over (see "Accepting what's left").

---

## The register

| ID | Risk | L | I | Level | What I'm doing | Left over |
| --- | --- | --- | --- | --- | --- | --- |
| R1 | Fooling the model with everyday edits (re-save, resize, blur, crop) | 3 | 2 | **6 High** | Reduce, then accept | Medium |
| R2 | Adversarial pixels crafted against the model | 2 | 2 | 4 | Accept | Medium |
| R3 | Fake votes skewing the drift report | 1 | 1 | 1 | Reduced | Low |
| R4 | API abuse, costs, copying the model | 2 | 1 | 2 | Accept | Low |
| R5 | Huge or malicious uploads taking the server down | 2 | 2 | 4 | Reduce | Low |
| R6 | Personal info in logs, kept forever | 2 | 2 | 4 | Reduce | Low |
| R7 | Leaked secrets or someone getting admin access | 1 | 3 | 3 | Reduce | Low |
| R8 | A CORS policy that's wider than it needs to be | 1 | 1 | 1 | Reduced | Low |
| R9 | A tampered model file or a vulnerable dependency | 1 | 3 | 3 | Reduce | Low |
| R10 | The model going stale as new generators appear | 3 | 2 | **6 High** | Reduce, then accept | Medium |
| R11 | Someone treating a verdict as proof | 2 | 3 | **6 High** | Reduce, then accept | Medium |
| R12 | A small edit borrowing a cached verdict | 1 | 3 | 3 | Accept | Low |

---

## The risks, one by one

### R1. Fooling the model with everyday edits

This is the easy attack. Take an AI image, re-save it, shrink it, blur it a little, and see if the verdict flips. No skill required.

**What's in place.** Every training image gets JPEG-compressed at a random quality, so file format and compression can't give the game away. Each release is tested against JPEG quality 75, half-size resizing and a slight blur, and those scores sit right next to the clean one. For v2.1.1, right when definite: clean 94.8%, JPEG 94.3%, blur 93.1%, half size 92.1%. Each edit costs a little, and shrinking costs the most. And when the model isn't sure, it says so, instead of guessing confidently.

**What's left.** I deliberately didn't train on blur or heavy resizing, because they wipe out the tiny traces that make detection possible in the first place. So they're still the cheapest way to fool it. I'm accepting that, saying so here, and leaving the better fixes for v3.

*Maps to:* 27001 8.29 (security testing before release) · 42001 A.6 (testing across the AI life cycle)

### R2. Adversarial pixels

The sophisticated version of R1: invisible pixel changes calculated specifically to fool this model. The model files are public in this repo, so an attacker has everything they need. The heatmaps even show where the model looks.

**What's in place.** Nothing specific, and that's a choice.

**What's left.** I'd rather the project be transparent (open model, visible heatmaps) than secure through obscurity. Defending against adversarial attacks properly is a research problem, not a weekend fix. Accepted and stated openly.

*Maps to:* 42001 A.6 (robustness) and A.8 (being upfront about limits)

### R3. Fake votes skewing the drift report

Votes are anonymous, so someone could flood them. A flood of "it got it wrong" votes would make the model look broken. A flood of "it got it right" votes would do the opposite and hide real drift.

**What's in place.** The drift check is hard to push around: it needs a minimum number of votes, only looks at recent ones, ignores "I don't know" answers and the model's own "not sure" verdicts, and only counts votes about the model that's live right now. The demo key's votes are rate-limited per visitor.

The most important part: **votes never become training data, and they can't start anything.** Since December, the drift check only reports to me. It used to queue a retraining job, which could never succeed in production anyway (the worker has no GPU and no dataset). Retraining is manual: a Kaggle run, me reading the results, then a pull request. Admin labels need the real key and are stored separately.

**What's left.**

- **Votes aren't tied to real predictions.** Someone could vote about images nobody ever sent. The fix would be a signed prediction ID that can be used for one vote only.
- **Many IPs, many budgets.** The vote limit is per visitor, and a visitor is an IP. Someone with a VPN, proxies or many devices gets many budgets.
- **Repeat votes.** Only the rate limit slows down one person voting on the same image again and again.

None of these are fixed, on purpose: whatever the votes say, the worst outcome is that I read a misleading report. Nothing retrains or changes by itself, and I decide what happens next.

*Maps to:* 27001 8.16 (monitoring) and 8.32 (change management) · 42001 A.6 (life cycle) and A.7 (data)

### R4. API abuse, costs, copying the model

Someone scripting the public demo to death, or querying it to clone the model.

**What's in place.** Two kinds of key: the public demo key only reaches analysis and feedback, while admin routes need the real one (and there are tests proving the demo key gets a 401). The demo allows 20 images a minute per visitor, 10 of them heatmaps, and every route has a global limit. Answers are a label and a rounded confidence, not raw model outputs.

Two holes I found and closed in December:

- **The rate limit anyone could walk around.** The app took the visitor's IP from the first `X-Forwarded-For` entry, which the client writes itself. Every fake IP got a fresh budget: on production, 35 of 35 requests with fake headers got through. Now one function reads Cloudflare's `True-Client-IP`, which the client can't set. Re-tested on production with fake headers of both kinds: 15 of 35 refused, exactly the limit.
- **Batch amplification.** A batch of 10 images counted as one request, so the limit allowed ten times more images than it said. Now every image in a batch counts.

**What's left.** Honestly, not much. Copying the model through the API would be pointless, since it's published right here. And on a free tier, the worst case is a slow afternoon, not a bill. Accepted.

*Maps to:* 27001 5.15 (access control), 8.5 (secure authentication) and 8.6 (capacity management)

### R5. Huge or malicious uploads

Files built to eat all the memory or crash the image decoder. On a single small instance, that means downtime.

**What's in place.**

- **A 10 MB limit.** It used to check only the `Content-Length` header, so an upload that left the header out could be any size and would still be read into memory in full. Now the read itself stops at the limit.
- **A pixel limit, checked before decoding.** A 247 KB file can decode to 309 MB of pixels. The image size is read from the header first, and anything too big is refused with a 400 (it used to crash with a 500).
- **The limit is 4 megapixels, and it's measured, not guessed.** It started at 25 MP, with a comment saying "a phone photo is about 12 MP, so real photos pass easily". Two days before launch I tested that on production with the public demo key. A 4 MP image passed. A **12 MP JPEG of 457 KB killed the server**: no log line, just `Instance restarted`, and about a minute of downtime. Decoding takes about 8 MB per megapixel (~96 MB for 12 MP), and the server only has ~75–110 MB free out of 512, less the longer it runs. So one ordinary photo, sent by anyone, could take the site down. Now the limit is 4 MP: the same photo gets *"Image too large (4000x3000px). Maximum is 4 megapixels: please resize it."* and the server stays up. Real users lose nothing, because the website and the extension already shrink every image to 1,500 px on the longest side before uploading.
- **File type checked from the actual bytes,** not the file name, and only JPEG and PNG are accepted.
- **More checks:** a minimum image size (128 px, the smallest the model was trained on), and filenames cut down to their last part, so `../../etc/x.jpg` can't point anywhere.
- **An honest health check:** `/health` really pings the database and Redis. Only the model and the database can mark the service down; Redis is optional, because the app works without its cache.
- **Shrinking in the browser:** the website and the extension resize anything over 1,500 px before uploading it at all.
- **Uploads are never stored or served back,** so a file that's secretly something else (a JPEG that's also HTML, say) has nowhere to do harm.
- **Image-library bugs** are the classic way a malicious image does damage. Pillow and its decoders are pinned and kept up to date by Dependabot (see R9).

*Maps to:* 27001 8.6 (capacity), 8.26 (application security requirements) and 8.28 (secure coding)

### R6. Personal info in logs

Images are never stored. I checked the code: they're analysed in memory and thrown away. But filenames *are* logged, and people name files things like `ayse_passport.jpg`.

**What's in place.** No image bytes on disk, in the database or in the cache. The cache keeps only the verdict, keyed by a fingerprint of the image, for 24 hours. The privacy page says what's kept, and contact goes through GitHub issues, so no personal email is public. The extension can't see any website until you allow it.

- **Kept for 90 days, then deleted.** Prediction logs and votes older than 90 days are deleted every day. On Render the API runs this itself, because there's no worker there; the deploy log shows it running.
- **What gets copied into the logs is checked.** The `X-Request-ID` header is text the caller chooses, so only short IDs made of letters, digits, `.`, `_` and `-` are kept; anything else gets a fresh ID.

**What's left.** Filenames are still stored as sent, for up to 90 days. Hashing them is the other half of action A4, and it's not planned.

*Maps to:* 27001 5.34 (privacy and personal data), 8.10 (deleting information) and 8.11 (data masking) · 42001 A.7 (data)

### R7. Leaked secrets or admin access

**What's in place.** Secrets live only in environment variables: Render's settings in production, and a git-ignored `.env` locally. The real key was rotated after it got exposed once during development; that's how I learned this one. The demo key is public on purpose and can't open admin routes. The container doesn't run as root.

- **Secret scanning and push protection are on** (action A6), so a key committed by accident gets caught right away.
- **No leftovers.** A dead database URL with an old development password (`pgadmin:12345`) sat in `alembic.ini` long after it left `docker-compose.yml`. Replaced with a placeholder.
- **Errors don't leak internals.** The model's error handler used to send its internal exception text to the client. Now the client gets a plain sentence and only the log gets the details.
- **Connections are checked.** The worker's Redis connection skipped TLS certificate checks. It now checks the certificate and the hostname.

**What's left.** Nothing specific.

*Maps to:* 27001 5.17 (authentication information), 8.2 (privileged access) and 8.5 (secure authentication)

### R8. CORS wider than needed

During development, the allowed origins included `"*"`, meaning any website could call the API from a visitor's browser. Because the API uses a key in a header rather than cookies, that was never a way to act as a logged-in user, so the real risk was tiny. It's now locked to the site itself: the website is served by the API (same origin, no CORS needed), and the extension has its own permission for the API's address, so nothing legitimate needed the wildcard. The example config (`.env.example`) lost its `*` too, and `chrome-extension://*` went with it: CORS doesn't accept wildcards there, and the extension didn't need it.

*Maps to:* 27001 8.9 (configuration management) and 8.26 (application security requirements)

### R9. A tampered model or a vulnerable dependency

**What's in place.** Every dependency is pinned to an exact version, and Dependabot is on: open security alerts went from 197 to 0. Each model records the exact commit that trained it, `metadata.json` holds the sha256 of every model file, and the pretrained starting weights come from PyTorch's official source. The PyTorch checkpoint loads with `weights_only=True`, so a tampered file can't run code when it's loaded.

**What's left.** The API doesn't check the model's checksum when it starts, so a swapped file would go unnoticed (action A2, not planned). Anyone can compare the files by hand: the model card lists the hashes.

*Maps to:* 27001 5.21 (supply chain), 8.8 (handling known vulnerabilities) and 8.32 (change management) · 42001 A.10 (third parties)

### R10. The model going stale

New image generators come out all the time, and a detector only knows what it's been shown. This one is guaranteed to happen; the only question is how fast.

**What's in place.** Two datasets are kept completely out of training (face swaps from video, and faces edited by hand in Photoshop), and the model's score on them is reported separately. That number is the honest preview of how it'll do on fakes it's never seen, and it's bad: about 50% right, while still giving a definite answer 88% of the time. Every answer says which model version gave it, votes feed drift monitoring, and the uncertainty zone catches some of what it doesn't know.

**A control I tried that didn't work.** A familiarity check measures how unlike the training data an image is, and was meant to turn confident verdicts into *Uncertain* for strange images. Measured before switching it on, it flagged only 1.1% of the held-out fakes and didn't improve the result at all. Face swaps and Photoshop edits are real photos with one small part changed, so to the model they look completely familiar. The best fakes aren't made from nothing: they're made from something real, with one small lie hidden inside. So the check runs in shadow mode: it measures and counts every image, but never changes a verdict.

**What's left.** Retraining with newer kinds of fakes, always keeping one out of training as a test (action A8), would be the real fix. The project is finished, so it's a stated limitation instead, in the README, the model card and on the site.

*Maps to:* 42001 A.5 (impact assessment), A.6 (operation and monitoring) and A.8 (being upfront with users)

### R11. A verdict treated as proof

This is the one I care about most, and it isn't technical at all. Someone runs a photo through the site, gets "AI generated, 87% sure", and uses it to accuse a person of faking it. Or the other way around: a real fake gets waved through as "human made".

**What's in place.** That's exactly why there are five verdicts instead of two, a confidence on every answer, and a heatmap that shows what the model looked at. Every verdict says it's a probability, not proof, on the website and in the extension (action A7). A "built for photographs" note sits on the front page, the drop zone and every verdict. The README and model card spell out its limits.

**What's left.** A tool can't control how people use it, but it can be clear about what it is. That's done; the rest is out of my hands.

*Maps to:* 42001 A.5 (impact assessment), A.8 (information for users) and A.9 (responsible use)

### R12. A small edit borrowing a cached verdict

Found while writing up the cache. Verdicts are cached by a *perceptual* hash: a fingerprint of what the image looks like, not its exact bytes. That's on purpose, so a re-saved copy of the same photo gets the same answer. But it means a real photo that's already cached as "human made" could be edited a little, a face swapped or an object painted in, and still get the same fingerprint. The edited copy would get the cached "human made" without the model ever seeing it.

**What's in place.** Nothing specific. It needs a real photo that someone already checked, and an edit small enough to keep the fingerprint. Cached verdicts expire after 24 hours, and the cache key includes the model version.

**What's left.** The fix is cheap: also store an exact hash of the bytes, and treat a mismatch as a cache miss. Not built; accepted and written down here.

*Maps to:* 27001 8.26 (application security requirements) · 42001 A.6 (robustness)

---

## Risk treatment plan

| # | Risk | Action (27001 clause 6.1.3) | Status |
| --- | --- | --- | --- |
| A1 | R5 | Stop reading uploads at the size limit, not just check the header | **Done** |
| A2 | R9 | Check the model's checksum at startup and refuse to run if it doesn't match | Not planned (finished project) |
| A3 | R8 | Replace the CORS wildcard with the real site only | **Done** |
| A4 | R6 | Log shortened or hashed filenames; delete logs and votes older than 90 days | **Half done:** 90-day deletion runs in production; filenames not planned |
| A5 | R3 | Make the drift job notify me instead of attempting training; document how retraining really works | **Done** |
| A6 | R7, R9 | Turn on GitHub secret scanning, push protection and Dependabot | **Done** |
| A7 | R11 | Show "a probability, not proof" with every verdict | **Done** |
| A8 | R10 | Retrain with newer generators each release, keeping one held out | Not planned (finished project) |
| A9 | R12 | Check an exact hash of the bytes before trusting a cache hit | Not planned (finished project) |

Every risk and action here is owned by me. The evidence for each "Done" is in the git history, the tests, and the production logs quoted in this document.

---

## Statement of Applicability (practice version)

A real Statement of Applicability (27001 clause 6.1.3 d) lists all 93 Annex A controls. This one lists only the ones that matter for this project, plus the groups I left out and why.

| Control | What it's about | Applies? | Status | Where |
| --- | --- | --- | --- | --- |
| 5.15 | Access control | Yes | In place | Two kinds of key (R4) |
| 5.17 | Authentication information | Yes | In place | Secrets only in environment variables (R7) |
| 5.21 | ICT supply chain | Yes | In place | Pinned dependencies, Dependabot (R9) |
| 5.23 | Cloud services | Yes | Shared | Render, Neon, Upstash, Cloudflare, Kaggle, GitHub |
| 5.24–5.27 | Incident management | Yes | In place | "Incidents and corrective actions" below |
| 5.30 | ICT readiness for continuity | Yes | Accepted | Free tier, no backup instance; a crash costs about a minute |
| 5.34 | Privacy and personal data | Yes | Partly | 90-day deletion; filenames not masked (R6) |
| 5.37 | Documented operating procedures | Yes | In place | README "Run it yourself", the smoke test |
| 8.2 | Privileged access | Yes | In place | Admin routes need the real key (R7) |
| 8.5 | Secure authentication | Yes | In place | Key in a header, tested 401s (R4) |
| 8.6 | Capacity management | Yes | In place | Rate limits, the 4 MP limit, memory gauge (R4, R5) |
| 8.8 | Technical vulnerabilities | Yes | In place | Security alerts 197 → 0 (R9) |
| 8.9 | Configuration management | Yes | In place | Config in code and environment, CORS locked (R8) |
| 8.10 | Information deletion | Yes | In place | Daily 90-day deletion (R6) |
| 8.11 | Data masking | Yes | Not planned | Filenames stored as sent (R6, A4) |
| 8.15 | Logging | Yes | In place | Structured logs with request IDs (R6) |
| 8.16 | Monitoring activities | Yes | In place | "What I measure" below |
| 8.20 | Network security | Yes | Shared | Cloudflare in front of the API |
| 8.24 | Use of cryptography | Yes | In place | HTTPS everywhere, Redis TLS checks the certificate (R7) |
| 8.25 | Secure development life cycle | Yes | In place | Branches, pull requests, CI on every change |
| 8.26 | Application security requirements | Yes | In place | Upload checks, CORS (R5, R8, R12) |
| 8.28 | Secure coding | Yes | In place | Input checked from the bytes, not the name (R5) |
| 8.29 | Security testing | Yes | In place | Tests, robustness checks, tests on production (R1, R4, R5) |
| 8.31 | Separate environments | Yes | In place | Local Docker stack vs production on Render |
| 8.32 | Change management | Yes | In place | Protected branches, merge commits for releases, smoke test after each deploy |
| 5.1–5.14, 5.16, 5.18–5.20, 5.22, 5.28–5.29, 5.31–5.33, 5.35–5.36 | Organisational controls for a company | No | Excluded | A one-person, non-commercial project with no organisation around it |
| 8.1, 8.3–8.4, 8.7, 8.12–8.14, 8.17–8.19, 8.21–8.23, 8.27, 8.30, 8.33–8.34 | Other technological controls | Not assessed | – | Mostly the cloud providers' side (backups, clocks, network services) or not relevant to a small API. A full SoA would assess each one |
| 6.1–6.8 | People controls | No | Excluded | No employees, contractors or remote workers |
| 7.1–7.14 | Physical controls | No | Excluded | No premises or hardware of my own; everything runs in the cloud |

The AI-specific side follows ISO/IEC 42001 Annex A at section level: A.5 (impact assessment) in R10 and R11, A.6 (life cycle) in R1–R3 and R10, A.7 (data) in R3 and R6, A.8 (information for users) in R2, R10 and R11, A.9 (responsible use) in R11, and A.10 (third parties) in R9.

---

## What I measure

What 27001 clause 9.1 calls monitoring and measurement: what I watch, how, and how often.

| What | How | How often | Who looks |
| --- | --- | --- | --- |
| Is it up? | `/health` checks the model, database and Redis | Every few seconds (Render) and after every deploy (smoke test, 14 checks) | Render, then me |
| Memory | A gauge of the app's own memory, split into what can and can't be reclaimed | On demand, and after every release | Me |
| Security alerts | Dependabot | Continuously | Me (197 → 0) |
| Model performance | The drift report from user votes | On demand, or the worker's schedule locally | Me |
| Familiarity | A counter of familiar and unfamiliar images | Every image | Me |
| Deletion | The log line from the daily 90-day cleanup | Daily | Me, in the Render log |

---

## Incidents and corrective actions

27001 clause 10.2 asks what happened, why, what I did right away, what I changed so it doesn't happen again, and whether that change worked. Annex A 5.24–5.27 asks the same about incidents. Four entries, all from the last weeks before launch:

**1. One photo took the site down** (14 Dec, R5)

- *What happened:* a 12 MP photo, sent through the public demo key during my own test, crashed the server. About a minute of downtime.
- *Root cause:* the 25 MP limit was a guess ("a phone photo is about 12 MP"), never tested against the server's real memory.
- *Correction:* the limit lowered to 4 MP on Render, the same evening.
- *Corrective action:* the new default in the code, with the measurement written next to it.
- *Effectiveness:* re-tested on production. The same photo is refused, the server stays up, and a 4 MP image still works.

**2. The rate limit anyone could walk around** (7 Dec, R4)

- *What happened:* with fake headers, 35 of 35 requests got past a limit of 20.
- *Root cause:* the app trusted a header the client writes.
- *Correction and corrective action:* one function now reads only Cloudflare's header.
- *Effectiveness:* re-tested on production after the release: 15 of 35 refused, exactly the limit.

**3. The 90-day deletion that never ran** (13 Dec, R6)

- *What happened:* the first deploy of the deletion job didn't start it. The tests passed, because they never run the app's startup.
- *Root cause:* one missing line, and no check on the real startup.
- *Correction:* hotfix the same night.
- *Effectiveness:* the deploy log shows the cleanup line on every start (including after the crash in entry 1).

**4. A fix in the wrong place** (14 Dec, R5)

- *What happened:* a memory setting in the Dockerfile sat in the build stage, which never reaches production.
- *Root cause:* in a multi-stage build only the last stage ships. The same mistake happened once before, in September.
- *Correction:* the same setting was already on Render, so production was protected.
- *Corrective action:* moved to the right stage in the cleanup commit.

---

## Accepting what's left

27001 clause 6.1.3 f asks the risk owner to approve the risks that remain after treatment. As the owner of all of them:

- I accept the **medium** residual risks R1 (everyday edits), R2 (adversarial pixels), R10 (the model going stale) and R11 (a verdict treated as proof). Each is written up above with its reason, and each is stated openly to users.
- I accept the **low** residual risks R3–R9 and R12, including the open actions A2, A4 (filenames), A8 and A9.

Göksu İşmal, risk owner, 14 December 2026

---

## Keeping this honest

A risk register that never changes is just a document. This one was revisited whenever a new model shipped or the project took a new kind of input, and once more at the end.

The final review on 14 December worked like a small management review (27001 clause 9.3):

- **Inputs:** the status of every action, what changed since November (new controls, the move to reporting-only drift), the incidents above, and a fresh look for new risks (which found R12 and the 4 MP problem).
- **Decisions:** the project is finished; open actions are marked "not planned"; the residual risks are accepted above.

So this is its final state: nobody is reviewing it on a schedule anymore, and the open items will stay open.

| Date | What changed |
| --- | --- |
| 2026-11-24 | First version |
| 2026-11-29 | Resize mismatch between training and the API fixed (model v2.1.1). Dead database URL removed from `alembic.ini` (R7). Checkpoint loads with `weights_only=True` (R9) |
| 2026-11-30 | `/health` pings Redis for real and treats it as optional; only the model and the database can mark the service down (R5) |
| 2026-12-07 | Rate limits keyed by Cloudflare's `True-Client-IP`; `X-Forwarded-For` was spoofable (R4). Pixel limit of 25 MP, checked before decoding; unreadable images are a 400, not a 500 (R5) |
| 2026-12-08 | Every image in a batch counts against the limit; `/explain` has its own budget of 10 a minute (R4) |
| 2026-12-09 | `X-Request-ID` allow-list (R6). Clients get plain error messages; details go only to the log (R7) |
| 2026-12-11 | Migrations tested on a real Postgres in CI. Open security alerts: 197 → 0 (R9) |
| 2026-12-13 | Worker's Redis TLS checks the certificate and hostname (R7). 90-day deletion runs in production (R6, A4). Drift only reports to a person (R3, A5) |
| 2026-12-14 | Tested the 25 MP limit on production: a 12 MP photo crashed the server through the public demo key. Limit lowered to 4 MP; the same photo is now refused and the server stays up (R5) |
| 2026-12-14 | Final review: R3 rewritten, R10 records the familiarity check, new R12 (cache), open actions marked not planned |
