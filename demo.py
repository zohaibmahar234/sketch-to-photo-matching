"""
Smoke test: 60 synthetic identities with a tiny toy encoder, trained with the
real InfoNCE loss and evaluated with the real rank-k search code — including
the distractor-gallery evaluation. Proves the training loop, loss and
ranking metrics are wired correctly before you spend time on the real
VGGFace2-pretrained encoders and CUFS data. With so few synthetic identities
and a tiny toy encoder, don't read much into the actual rank-1 number here.
"""
import subprocess
import sys

if __name__ == "__main__":
    subprocess.run([sys.executable, "src/train.py", "--synthetic", "--epochs", "15",
                     "--batch_size", "8", "--n_distractors", "200"], check=True)
