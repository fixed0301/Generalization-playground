# Notes on deep learning — GitHub Pages blog

A static site (HTML, CSS, JavaScript). No build step and no Jekyll. three.js is bundled locally in `assets/`.

```
index.html                      blog home
posts/generalization/index.html  the post
assets/style.css                styles
assets/post.js                  all interactive figures; model math runs in the browser
assets/three.min.js             three.js r149 (MIT), for the 3D surfaces
assets/data-real.js             results of the real-data experiments (handwritten digits)
tools/real_digits.py            trains the digit networks and writes data-real.js (numpy + scikit-learn, ~2 min)
tools/wordcount.py              word count of the post excluding references
.nojekyll
```

## Publish on GitHub Pages

1. On GitHub, create a **public** repository named `<username>.github.io`.
2. In this folder:
   ```bash
   git init
   git add .
   git commit -m "Generalization post"
   git branch -M main
   git remote add origin https://github.com/<username>/<username>.github.io.git
   git push -u origin main
   ```
3. Repository **Settings → Pages**: Source = *Deploy from a branch*, Branch = `main`, folder `/ (root)`. Save.
4. After a minute or two the post is at `https://<username>.github.io/posts/generalization/`.

Local preview: `python3 -m http.server 8000`, then open http://localhost:8000.

## Before submitting

- `python3 tools/wordcount.py` must print OK (limit 1,200 words excluding references; the count includes captions and widget labels).

## The models

| Figure | Model | How it is computed |
|---|---|---|
| Experiments 1, 2, section 5 | Least squares on Fourier features of [0,1), higher frequencies scaled by m^-0.75; target has components the model cannot represent | Live in the browser. Min-norm solution via Cholesky; gradient descent in section 5 solved exactly in the eigenbasis of K = ΦΦᵀ |
| Sections 03 (game, Fig. 3a), 05 and the page background | see the digit row below | `tools/real_digits.py` |
| Fig. 3b (fast and slow shapes) | Same Fourier model, n = 40; shapes are the eigenvectors of K = ΦΦᵀ drawn as curves | Live in the browser |
| Fig. 4a (3D weight space) | Three-weight least squares, minimum-norm solution | Live in the browser |
| Section 05 and the page background | Handwritten digits (scikit-learn `load_digits`, 1,797 images). Two-layer network 64 → p ReLU (random, frozen) → 10, output layer trained with squared loss; 400 training images, 797 test images; label noise = fraction of training labels replaced at random | `tools/real_digits.py`. Trained to convergence (min-norm least squares); the training-time curves use the exact gradient-descent trajectory, which the script checks against 300 explicit gradient-descent steps |
