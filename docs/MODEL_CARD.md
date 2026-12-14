# Model card

What the model behind **To AI or Not to AI** is, how it was trained, how well it works, and where it doesn't.

**Version:** v2.1.1 (29 November 2026) · **Weights trained:** 26 November 2026 · **Status:** finished project, serving as is (free tier: the first request after a quiet spell can take about a minute)

---

## At a glance

This model looks at a photo and says whether it was made by AI or by a camera. It answers with one of five verdicts (human made, AI generated, or three shades of uncertain) and a confidence.

On 8,205 test images it gives a definite answer **95.9%** of the time, and when it does, it's right **96.1%** of the time. The rest of the time it honestly says *Uncertain*.

Its biggest weakness: on kinds of fakes it never saw in training, it's right only about **half the time**, and it usually doesn't know it.

---

## Model details

| | |
| --- | --- |
| Architecture | MobileNetV3-Small, pretrained on ImageNet, last layer replaced with a two-class output. **1.52M parameters**, about 593k of them in the classifier head. I chose a small model on purpose: everything runs on free-tier services, on a shared CPU |
| Considered | EfficientNet-B0: about 4.0M parameters with a two-class head (2.6× larger). The small model already gave good results, and I didn't want to start over for a slight improvement. I preferred to optimise what I had |
| Input | 224 × 224 RGB, resized with **bilinear** (the same function in training and serving), ImageNet normalisation |
| Output | Two raw scores (AI_GENERATED, REAL; classes sorted alphabetically, so AI is index 0) → softmax → P(AI) between 0 and 1 → one of five verdicts (below) |
| Serving format | ONNX (opset 18) on ONNX Runtime 1.32 for verdicts · PyTorch checkpoint for GradCAM heatmaps. The export checks that the ONNX output matches PyTorch |
| Size | ONNX: 0.3 MB graph + 6.1 MB weights · PyTorch checkpoint: 6.2 MB |
| Training | Phase 1: backbone frozen, only the head trains (~593k parameters), 20 epochs, learning rate 0.001 → 90.7% validation accuracy · Phase 2: all 1.52M parameters, 8 epochs, learning rate 0.0001 → 94.7% · batch size 16 · seed 42 · exported from phase 2 |
| Augmentation | JPEG re-compression on every image (probability 1.0, quality 60–95), nothing else. Considered and left out: blur, rotation, colour jitter, random erasing, random crops. I didn't want to risk losing the tiny details that tell real and AI images apart |
| Calibration | None applied. Temperature scaling made the Brier score worse on two earlier models: 0.107 → 0.187 (Aug, 20,000 images) and 0.031 → 0.108 (Sep, 12,600 images, T stuck at its upper limit of 10). Not re-measured for v2.1.x |

### From score to verdict

| P(AI) | Verdict |
| --- | --- |
| 0.75 or higher | `AI_GENERATED` |
| 0.633 to under 0.75 | `UNCERTAIN_LEANING_AI` |
| above 0.517, under 0.633 | `UNCERTAIN_NEUTRAL` |
| above 0.40, up to 0.517 | `UNCERTAIN_LEANING_REAL` |
| 0.40 or lower | `REAL` |

The uncertain zone (0.40–0.75) is split into three equal parts. A score exactly on a line counts as definite.

> *"The fool doth think he is wise, but the wise man knows himself to be a fool."* — As You Like It

I didn't want to force the model to guess. I wanted it to be free to admit when it's undecided, and even to say which way it leans.

---

## Intended use

For anyone on the internet who looks at a photo and wonders whether it's real. Even the best eyes sometimes need an honest second opinion.

It's a second opinion, not a judge: don't use it alone to accuse someone of faking an image, or for legal, journalistic or hiring decisions.

### Out of scope

- It gives a probability, not proof.
- It's built for photographs. It wasn't trained on screenshots (they'd be worth adding), drawings, memes, game graphics or heavily edited images. To this model, "real" means "came out of a camera", so these can easily come back as "AI generated". In a test with my own screenshots, 18 of 20 came back as "AI generated", most at 96–100%, and not one as real.
- Images under 128 px on the shorter side are refused, not guessed. So are images over 4 megapixels, to protect the server's memory (the website and the extension shrink big images first).

---

## Training data

In the beginning I naively thought one dataset would be enough. My first model trained on CIFAKE alone and scored well, then failed on real photos. This mix of eleven sources is what came out of that lesson.

| Source | Kind | AI | Real | What it is |
| --- | --- | ---: | ---: | --- |
| [AIvsHuman](https://www.kaggle.com/datasets/alessandrasala79/ai-vs-human-generated-dataset) | General | 15,000 | 14,900 | Shutterstock photos paired with AI look-alikes (2025 Women in AI Kaggle competition); a third show people. Labels from the dataset's CSV |
| [AIvsReal](https://www.kaggle.com/datasets/tristanzhang32/ai-generated-images-vs-real-images) | General | 14,991 | 14,889 | Stable Diffusion, Midjourney and DALL-E vs photos from Pexels and Unsplash. The real half also contains WikiArt paintings (see Limitations) |
| [Open Images V7](https://www.kaggle.com/datasets/greenrabbitstar/images-of-open-images-v7-and-oxford-pets) | General | – | 200 | Everyday photos (people, animals, vehicles) from Google's Open Images |
| [DFDC](https://www.kaggle.com/datasets/itamargr/dfdc-faces-of-the-train-sample) | Faces | 11,250 | 2,289 | Faces cut from the Deepfake Detection Challenge videos |
| [Deepfake](https://www.kaggle.com/datasets/saurabhbagchi/deepfake-image-detection) | Faces | 543 | 426 | A small deepfake image set |
| [CelebA](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset) | Faces | – | 2,313 | Celebrity faces, cropped and aligned |
| [FFHQ](https://www.kaggle.com/datasets/arnaud58/flickrfaceshq-dataset-ffhq) | Faces | – | 2,313 | High-quality Flickr faces, 512 × 512 PNG |
| [LFW](https://www.kaggle.com/datasets/jessicali9530/lfw-dataset) | Faces | – | 2,313 | News photos of public figures, 250 × 250 JPEG |
| [Selfie2Anime](https://www.kaggle.com/datasets/arnaud58/selfie2anime) | Faces | – | 2,193 | Selfies of women; the anime half left out |
| [FaceForensics++](https://www.kaggle.com/datasets/khan1803115/faceforensic) | Faces | 968 | 922 | **Held out.** YouTube video frames, manipulated with Deepfakes, Face2Face, FaceSwap and NeuralTextures |
| [Real and Fake Face](https://www.kaggle.com/datasets/ciplab/real-and-fake-face-detection) | Faces | 748 | 761 | **Held out.** Face composites made by Photoshop experts, not by a generator |

**Totals:** 87,019 images · 43,500 AI · 43,519 real · 83,620 for training, validation and test · 3,399 held out

**Faces vs general** (held-out sets not counted): 23,640 faces (28%) · 59,980 general (72%). The first version of the list was more than 60% faces, so faces were capped on purpose.

**Old and new, on purpose:** I also balanced older and newer datasets. The mix runs from classic face sets and early deepfakes (LFW, CelebA, FFHQ, FaceForensics++, DFDC) to recent text-to-image generators (Stable Diffusion, Midjourney and DALL-E in AIvsReal, and the 2025 AIvsHuman competition set). A detector trained only on old fakes misses new ones, and one trained only on new fakes forgets the tricks that are still around.

### How the data was prepared

- **Minimum size:** images under 128 px on the shorter side were dropped. That's the smallest size the model was trained on, so the API refuses anything smaller instead of guessing.
- **Split:** 80 / 10 / 10 for training / validation / test, seed 42.
- **Near-duplicates removed:** some datasets are cut from videos, and neighbouring frames are almost identical. Perceptual hashing found these twins and removed them: 178 from validation and 795 from test. Otherwise the test score would measure memory, not skill.

### Left out on purpose

- **CIFAKE:** 32 × 32 images from an old generator (Stable Diffusion 1.4). My first model trained on it scored well and then failed on real photos. Worse, in the September mix only CIFAKE's *real* half was used, stretched from 32 px to 224, while every general AI image was sharp. That's a shortcut waiting to happen: *small and blurry means real*. So it went completely.
- **AI and Human Art Classification:** paintings and illustrations. They would teach the model brushstrokes, not the traces that generators leave in photos.
- **ELSA D3:** it had to stream from Hugging Face, and Kaggle's memory and disk couldn't hold it.
- **ArtiFact:** in the early versions, but its folders are named after its sources and generators, not "real" and "fake". The old loading code would have counted its real photos as AI. When I rebuilt the notebook so that every label comes from a clear rule I can check before training, it didn't make the cut.

### Licences

The code is MIT. The training data is not all free to reuse: CelebA is for non-commercial research only, and FFHQ is CC BY-NC-SA 4.0. So the trained model is shared as a portfolio and research demo, not for commercial use.

### Held out on purpose

FaceForensics++ and Real and Fake Face: 3,399 images, never seen in training. They're two kinds of fake the training data doesn't have: face swaps and re-enactments from video (1,890 images), and composites made by hand in Photoshop (1,509).

They're here to answer the question that matters most for a detector: what happens when it meets a kind of fake it has never seen? That's what it will face in the real world, as new generators keep appearing.

---

## How well it works

### Test set

Two numbers matter here. **Definite** is how often the model gives a clear answer (AI generated or human made) instead of *Uncertain*. **Right when definite** is how often that clear answer is correct.

| Images | Definite | Right when definite | Accuracy overall |
| ---: | ---: | ---: | ---: |
| 8,205 | 95.9% | 96.1% | 94.7% |

### Faces vs general images

| Category | Images | Definite | Right when definite |
| --- | ---: | ---: | ---: |
| Faces | 2,212 | 97.5% | 98.2% |
| General | 5,993 | 95.3% | 95.3% |

Faces are probably easier because they look alike from one image to the next. General images cover everything from food to landscapes, and their "real" side includes some paintings.

### The thresholds I chose vs the ones the numbers recommended

| Thresholds | Definite | Right when definite |
| --- | ---: | ---: |
| Recommended (AI ≥ 0.41, real ≤ 0.39) | 99.7% | 94.9% |
| In production (AI ≥ 0.75, real ≤ 0.40) | 95.9% | 96.1% |

The recommended lines were chosen on the validation set for a target precision of 95%. Both rows are on the same 8,205 test images.

The recommended lines would almost never say "I don't know", but they'd be wrong more often. I kept the wider uncertain zone: I'd rather the model admit doubt on 4% of images than give a confident wrong answer. The full reasoning is in [ENGINEERING-DECISIONS.md](ENGINEERING-DECISIONS.md#keeping-the-uncertain-zone-even-when-the-numbers-said-to-drop-it).

### Robustness

Measured on 2,000 test images, each changed in one way.

| Condition | Definite | Right when definite |
| --- | ---: | ---: |
| Clean | 99.8% | 94.8% |
| JPEG quality 75 | 99.6% | 94.3% |
| Blur (radius 1) | 99.8% | 93.1% |
| Half size | 99.7% | 92.1% |

These mimic what happens to photos online: re-shared and re-compressed on social media, slightly soft, or downscaled. The model loses a little each time, at most about 3 points. Shrinking an image costs the most.

### Fakes it has never seen

| Images | Definite | Right when definite | Accuracy overall |
| ---: | ---: | ---: | ---: |
| 3,399 | 88.2% | 49.6% | 49.8% |

This is the most important number on this page. On kinds of fakes it never saw, the model is right about half the time, which is no better than a coin flip. Worse, it's still definite 88% of the time, so it usually doesn't know it's guessing. If an image might come from a new generator or a hand edit, don't trust the verdict.

Why it struggles here: the model learned what machine-painted images look like. These fakes weren't painted by a machine. They're real photos with one real-looking patch: a swapped face, or eyes and a mouth pasted in from other photos. It's like training a bouncer to spot people in costumes, and then someone shows up in a real suit with a fake moustache.

**The best fakes aren't made from nothing. They're made from something real, with one small lie hidden inside.**

### Measured through the API

| Set | Images | Definite | Right when definite |
| --- | ---: | ---: | ---: |
| Test | 8,205 | 95.9% | 96.2% |
| Held out | 3,399 | 88.4% | 49.4% |

These were measured through the real serving path, after fixing a resize mismatch between training (bilinear) and the API (bicubic). They match the training numbers, which is the point: the model in production sees images the same way it did in training. They were measured at a later commit, which is why they differ slightly from the test row above.

---

## The familiarity check (shadow mode)

**Method:** Mahalanobis distance to the nearest class centre, on the model's 576 pooled features. Fitted on 8,000 training images. An image counts as unfamiliar above a distance of 30.58 (the 95th percentile, chosen on the validation set).

The idea: if an image looks unlike anything in training, turn a confident verdict into *Uncertain*.

| Set | Flagged | Definite (without → with) | Right when definite (without → with) |
| --- | ---: | ---: | ---: |
| Test | 5.6% | 95.9% → 90.6% | 96.2% → 96.5% |
| Held out | 1.1% | 88.4% → 87.4% | 49.4% → 49.4% |

This table is why it's switched off. On the fakes it never saw, exactly where it should help, it flagged only 1.1% of the images, and the result didn't improve at all. On the normal test set it would cost five points of definite answers for a tiny gain. So it runs in **shadow mode**: it measures and logs every image, but never changes a verdict. Why it misses them: a face swap or a Photoshop edit is a real photo with a small part changed, so to the model it looks completely familiar. The check asks "is this the kind of picture I know?", and for these fakes the honest answer is yes. Switching it on would need a check that looks at the tiny details, not the overall picture. The full story is in [ENGINEERING-DECISIONS.md](ENGINEERING-DECISIONS.md#a-familiarity-check-that-ships-switched-off).

---

## Limitations and risks

> *"We know what we are, but know not what we may be."* — Hamlet

- **New kinds of fakes:** about 50% right on fakes it never saw, and usually confident anyway. Generators released after these datasets were made aren't in the training data at all.
- **Paintings labelled as real:** about a quarter of one dataset's "real" images are paintings (WikiArt), so the model has seen some art labelled as real. It's still built for photographs; treat any verdict on a painting or drawing as meaningless.
- **Not for screenshots, drawings, memes or heavily edited images:** they can easily come back as "AI generated".
- **Faces are skewed:** real faces lean on celebrities and public figures (CelebA, LFW), the selfies are all of women, and most fake faces are video deepfakes, not text-to-image portraits.
- **Faces vs general:** about 3 points less reliable on general images than on faces.
- **Public benchmark data:** every source is a public Kaggle dataset, so real-world images may look different from all of them.
- **Small images are refused:** under 128 px, it gives no verdict at all.
- **A cached verdict can be borrowed:** verdicts are cached by what an image looks like, so a lightly edited copy of a photo someone already checked can get the old verdict without the model seeing the edit (AI_SECURITY R12).

### What a wrong answer costs

I tried to keep it as honest as possible: this model gives a guess, not a proof. But a wrong answer can still mislead people, in both directions.

- **An AI image called real:** someone may trust a fake car dealer, a fake hotel, fake news or a scammer landlord.
- **A real photo called AI:** someone may wrongly accuse a seller, a journalist or a person of faking their photo.

That's why there's an uncertain zone, why the verdict always comes with "a probability, not proof", and why it shouldn't be the only thing anyone relies on.

---

## Monitoring after release

- **Every verdict is logged** with the model version that gave it.
- **Users can vote** with ↑ and ↓ on whether the verdict was right.
- **A drift check** (a scheduled job in the worker, or on demand through the admin API) computes the error rate from those votes, on definite answers only, counting from the model's training date. It measures *performance* drift from user votes, not data drift from the images themselves.
- **If the error rate crosses the line, it reports to a person.** Nothing retrains automatically: votes can be faked, and retraining needs a GPU on Kaggle.
- **Logs and votes are deleted after 90 days.**

---

## Reproducing

1. Run `notebooks/train_kaggle.ipynb` on Kaggle with the datasets above attached. The training code itself lives in `scripts/training/`.
2. Use the same seed and versions:

| | |
| --- | --- |
| Seed | 42 |
| Git commit | `915e10c6bc01a5e2a2d1609906fb645775c50d76` |
| PyTorch | 2.10.0 (CUDA 12.8) |
| ONNX Runtime | 1.32.0 |
| Familiarity measured at | `43ac417332cea6a9d84305aad695c263b4441fc1` |

To check that your files are the same as the ones in production, run `sha256sum models/*` and compare:

| File | sha256 |
| --- | --- |
| `best_checkpoint.pt` | `df6eaa63d79c2e48599c333851bd16d907b01c4f5f6e0d40fb0d0948a4df06fa` |
| `model_v1.onnx` | `7ad58bcefe4a073e0aca37ccfc0327f7695527f62b92f8e75d3f27dbca4b1bf5` |
| `model_v1.onnx.data` | `62dc3d6eada0149af43f6765e517d8728faa108fda77dbfc204825b0959d03d7` |
| `familiarity.npz` | `3ec7902b9f986a857f5eaf87a8bd27a48db74160551649f4c1eb7f629e04bf58` |

---

## Changes

| Version | Date | What changed |
| --- | --- | --- |
| v2.1.1 | 29 Nov 2026 | Same weights as v2.1.0. The API now resizes images exactly like training (bilinear instead of bicubic), and the familiarity check was refitted to match. All numbers on this page are for this version. |
| v2.1.0 | 27 Nov 2026 | New weights (trained 26 Nov): two-phase training, JPEG re-compression, 11 sources with two held out, near-duplicates removed. First version with robustness checks, recommended thresholds, sha256 hashes and the familiarity check (shadow mode). |
| v2.0.0 (Sep) | 13 Sep 2026 | A category-balanced mix: faces capped, AIvsHuman in place of ELSA. F1 0.960 on validation. A later review found two labelling problems in it: CIFAKE's blurry real half made up a large share of the general real images, and a folder filter took Selfie2Anime's anime half as real faces. Both are fixed in v2.1. Temperature scaling tested and not applied (Brier 0.031 → 0.108). |
| v2.0.0 (Aug) | 25 Aug 2026 | The first Kaggle model: CIFAKE only (32 × 32 images). F1 0.935 on validation, but it failed on real photos, which is what started the data work above. Temperature scaling made it worse (Brier 0.107 → 0.187). |

The two v2.0.0 models shared one version name; only the training date told them apart. That's why every version since has its own name, its training date and sha256 hashes in `metadata.json`. Their numbers aren't comparable with v2.1.x: no held-out test, and duplicates weren't removed.
