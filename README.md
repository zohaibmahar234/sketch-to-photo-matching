# Project 3 — Match a Police Sketch to a Suspect Photo

Two face encoders (one per modality) are fine-tuned together so a sketch and
its matching photo land near each other in a shared embedding space — then a
witness sketch can be ranked against a whole gallery of candidate photos.

- **Task**: cross-modal retrieval — a sketch in, a ranked list of photos out
- **Model**: two InceptionResnetV1 encoders pretrained on VGGFace2, fine-tuned
  together with contrastive (InfoNCE) loss
- **Metric**: rank-1 and rank-10 accuracy on people not used in training

## 1. Quick correctness check (no download, ~20 seconds, CPU)

```bash
pip install torch numpy
python demo.py
```

This builds 60 synthetic "identities" (a random image + an inverted,
noised version of it standing in for the sketch) and trains a small toy
dual-encoder with the real InfoNCE loss and rank-k evaluation code,
including the "add distractor photos to the gallery" evaluation. It proves
the loss, the embedding search and the metrics are correct. With so few
identities and a tiny toy model, don't read anything into the actual
rank-1 number from this run.

## 2. Full training on the real data (Kaggle/Colab free GPU recommended)

1. Get the **CUHK Face Sketch Database (CUFS)**:
   http://mmlab.ie.cuhk.edu.hk/archive/facesketch.html — 606 faces: 188 CUHK
   students, 123 from the AR database, 295 from XM2VTS. The AR/XM2VTS photos
   have their own separate access terms, so start with the CUHK student
   subset alone.
2. Put raw pairs at `data/cufs_raw/photos/<id>.png` and
   `data/cufs_raw/sketches/<id>.png`, then align everything to 160x160 with
   the eyes in the same place:
   ```bash
   pip install mediapipe opencv-python-headless
   python src/preprocess.py --raw_dir data/cufs_raw --out_dir data/cufs
   ```
3. Fine-tune and evaluate:
   ```bash
   pip install facenet-pytorch pillow
   python src/train.py --data_root data/cufs --epochs 20
   ```
   See `notebooks/train_on_kaggle_or_colab.ipynb` for a ready-to-run version.

## Build steps (what the code does)

1. **Align the faces** — `preprocess.py` detects eye landmarks with MediaPipe
   and warps every photo and sketch to 160x160 with the eyes in a fixed spot.
2. **Split by person** — `dataset.person_split()` holds entire identities out
   for testing, in both modalities.
3. **Fine-tune with InfoNCE** — `model.info_nce()`: in each batch, every
   sketch has to pick its own photo out of all the photos in that batch
   (and vice versa).
4. **Augment the sketches** — `dataset.augment_sketch()` applies small
   rotations, shifts and contrast jitter, since real hand-drawn sketches vary
   far more than photos do.
5. **Evaluate as a search** — `model.rank_k()` ranks every test photo against
   every test sketch; `train.add_distractors()` then adds thousands of extra
   random-identity photo embeddings to the gallery, which is much closer to
   a real mugshot search than a test set with only the true matches in it.

## Results to expect

With only around a hundred test people and no distractors, rank-1 can look
very high purely because the gallery is tiny. Always report the version with
a few thousand distractor photos added to the gallery — that's the more
honest number, and the gap between the two tells you how much of your
apparent accuracy was just a small test set.

## Deploy as a live demo (free, no credit card)

**Streamlit Community Cloud is the recommended option** — Hugging Face now
requires a paid PRO plan to create a Gradio Space, but Streamlit Community
Cloud is still free and deploys straight from this GitHub repo (no separate
clone/push step).

1. Train and commit `dual_encoder.pt` to this repo, next to `streamlit_app.py`
   (Git LFS if it's over ~50MB: `git lfs install && git lfs track "*.pt"`).
2. Go to https://share.streamlit.io, sign in with GitHub (free, no card).
3. Click **"New app"** → pick this repo and branch → set **Main file path**
   to `03_sketch_to_photo_matching/streamlit_app.py` (or just `streamlit_app.py` if you pushed
   this folder as its own repo, which is what the rest of this README
   assumes) → **Deploy**.
4. A public URL appears in a minute or two — share that link instead of the
   GitHub code.

Without `dual_encoder.pt` committed, the app still runs but tells visitors
plainly that it has no trained weights yet.

### Alternative: Hugging Face Spaces (needs a paid PRO plan now)

`app.py` (the Gradio version) is also included if you'd rather use Hugging
Face and already have — or don't mind paying for — a PRO account ($9/mo),
which is required to create a Gradio or Docker Space as of late 2026 (free
accounts are limited to Static Spaces).

`app.py` is a ready-made Gradio app: upload a sketch plus a small gallery of
candidate photos, get them ranked by similarity. To put it online for free:

1. Train and get `dual_encoder.pt` onto your computer, next to this project's
   files.
2. Create a free account at https://huggingface.co (no credit card needed).
3. Click **New Space** → pick a name → SDK: **Gradio** → Hardware: **CPU basic
   (free)**.
4. Add everything from this project folder — `app.py`, `src/`,
   `requirements.txt`, and your trained `dual_encoder.pt` — to the Space (Git
   LFS for `dual_encoder.pt`: `git lfs install && git lfs track "*.pt"`).
5. The Space builds automatically (it downloads the VGGFace2-pretrained
   base weights itself on first run) and gives you a public URL to share.

Without `dual_encoder.pt` uploaded, the Space still runs but tells visitors
plainly that it has no trained weights yet.

## Data license & ethics

CUFS and its photo sources (AR, XM2VTS) have their own access terms per
database — read them before redistributing any of the images themselves;
share your code and results, not the data. Treat a sketch-to-photo ranking
as a lead for a human investigator to look closer at, never as an
identification on its own.
