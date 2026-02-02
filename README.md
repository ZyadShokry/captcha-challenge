# An Exploration of CAPTCHA Recognition with Artificial Intelligence

This project demonstrates the generation of text-based CAPTCHAs and the training of a simple CTC-based recognizer. It serves as an introductory exploration of how AI approaches visual text challenges, with the goal of illustrating core concepts behind CAPTCHA generation and recognition using deep learning techniques.

---

## 🔧 Features

- Generate randomized CAPTCHA images with noise, lines and blur using `captcha.utils`.
- Simple CNN + sequence model trained with CTC loss (`CTCModel`) in `__main__.py`.
- On-the-fly dataset generation via `CaptchaDataset` for training and validation.

---

## ⚙️ Requirements

- Python 3.8+
- See `requirements.txt` (torch, torchvision, pillow, numpy)

Install with:

```bash
pip install -r requirements.txt
```

---

## 🚀 Quickstart

Generate and save a small dataset of captchas (example):

```python
from captcha import generate_and_save_captchas
paths, labels = generate_and_save_captchas(count=20, length=5, output_dir="my-captcha-dataset")
print(paths[:3], labels[:3])
```

Train the CTC model using the package entrypoint:

```bash
python -m captcha --epochs 10 --batch-size 64 --lr 0.0005 --time-steps 25 --n-samples 10000 --length 6 --save-path captcha/checkpoints/ --device cuda
```

Notes:
- The training script will select `cuda` if available, otherwise `cpu`.
- Checkpoints are saved to the given `--save-path` with epoch suffixes.

---

## 📚 API Overview

- `captcha.utils`
  - `generate_captcha(text, ...)` → PIL.Image
  - `generate_and_save_captchas(...)` → (paths, labels)
  - `generate_batch(...)` → (numpy images, labels)

- `captcha.__main__`
  - `CTCModel` — CNN + projection to (classes + blank) for CTC
  - `CaptchaDataset` — on-the-fly CAPTCHA dataset (uses `utils`)
  - `train_model(...)`, `train_one_epoch_ctc(...)`, and helper functions

---

## 🧪 Examples & Tips

- Use a small `--n-samples` and `--batch-size` for quick experiments.
- To inspect saved captchas, open `captchas/` or your configured `output_dir`.

---

## More Challenging CAPTCHAs

Check this Google Colab notebook for generating more complex types of CAPTCHAs
[More Advanced CAPTCHA Examples](https://colab.research.google.com/drive/1drDs9bm08R9WANA8xGBTArdU2BFmD1h2?usp=sharing)

## Contributing

Contributions welcome. Open an issue or submit a pull request with a clear description of the change.

---

## License

MIT — see LICENSE (add one if needed)
