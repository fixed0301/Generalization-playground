# When More Data, More Training, and Bigger Models Hurt Generalization

Interactive blog post: https://fixed0301.github.io/Generalization-playground/posts/generalization/

A static site (HTML, CSS, JavaScript). All model math runs in the browser; three.js is bundled in `assets/`.

```
index.html                       blog home
posts/generalization/index.html  the post
assets/post.js                   interactive figures
assets/data-real.js              results of the handwritten-digit experiments
tools/real_digits.py             regenerates data-real.js (numpy + scikit-learn)
```

Local preview: `python -m http.server 8000`, then open http://localhost:8000.
