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

## Data license & ethics

CUFS and its photo sources (AR, XM2VTS) have their own access terms per
database — read them before redistributing any of the images themselves;
share your code and results, not the data. Treat a sketch-to-photo ranking
as a lead for a human investigator to look closer at, never as an
identification on its own.
