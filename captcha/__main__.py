from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


from . import utils


class CharMapper:
    """Maps characters to integer ids and back.

    - char_to_idx: {char -> 0..N-1}
    - idx_to_char: list of chars
    """

    def __init__(self, charset: str = utils.DEFAULT_CHARSET):
        self.chars = list(charset)
        self.char_to_idx = {c: i for i, c in enumerate(self.chars)}
        self.idx_to_char = {i: c for i, c in enumerate(self.chars)}
        self.num_classes = len(self.chars)

    def encode(self, text: str, max_length: int, pad_value: int = -100) -> torch.LongTensor:
        """Encode text to a fixed-length tensor. Pads with pad_value to length max_length."""
        ids = [self.char_to_idx[c] for c in text]
        if len(ids) > max_length:
            ids = ids[:max_length]
        padded = ids + [pad_value] * (max_length - len(ids))
        return torch.LongTensor(padded)

    def decode(self, ids: List[int]) -> str:
        return "".join(self.idx_to_char[i] for i in ids if i in self.idx_to_char)


class CaptchaDataset(Dataset):
    """Dataset that generates captchas on the fly.

    Args:
        length: number of characters per captcha (fixed-length)
        n_samples: number of samples (for __len__);
        transform: torchvision transforms to apply to images
    """

    def __init__(
        self,
        length: int = 5,
        n_samples: int = 10000,
        width: int = 160,
        height: int = 60,
        charset: str = utils.DEFAULT_CHARSET,
        transform: Optional[transforms.Compose] = None,
    ):
        self.length = length
        self.n_samples = n_samples
        self.width = width
        self.height = height
        self.charset = charset
        self.mapper = CharMapper(charset)
        self.transform = transform or transforms.Compose([transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor()])

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        text = utils.random_text(self.length, self.charset)
        img = utils.generate_captcha(text, width=self.width, height=self.height,n_dots=0, n_lines=0)
        # transform expects PIL Image
        img_t = self.transform(img)
        label = self.mapper.encode(text, max_length=self.length)
        return img_t, label


def collate_fn(batch):
    imgs, labels = zip(*batch)
    imgs = torch.stack(imgs, dim=0)
    labels = torch.stack(labels, dim=0)
    return imgs, labels


class CTCModel(nn.Module):
    """Simple CNN -> sequence model for CTC.

    Outputs log-probabilities shaped (T, N, C) for use with nn.CTCLoss.
    The blank index is `num_classes` (i.e., classes + blank).
    """

    def __init__(self, num_classes: int, time_steps: int = 20):
        super().__init__()
        self.num_classes = num_classes
        self.blank = num_classes  # blank index
        self.time_steps = time_steps

        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2),  # H,W -> H/2, W/2

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2),  # H/4, W/4

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True),

            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.1, inplace=True),

            # Reduce height to 1 and width to time_steps
            nn.AdaptiveAvgPool2d((1, time_steps))
        )
        self.proj = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(512, num_classes + 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Returns log-probabilities shaped (T, N, C).

        Args:
            x: (N, 1, H, W)
        Returns:
            log_probs: (T, N, C)
        """
        feats = self.feature_extractor(x)  # (N, 128, 1, T)
        feats = feats.squeeze(2)  # (N, 128, T)
        feats = feats.permute(2, 0, 1)  # (T, N, 128)
        logits = self.proj(feats)  # (T, N, C)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs

    def greedy_decode(self, log_probs: torch.Tensor, mapper: CharMapper) -> List[str]:
        """Greedy decode CTC outputs (remove repeats and blanks).

        Args:
            log_probs: (T, N, C)
            mapper: CharMapper instance
        Returns:
            List[str] length N
        """
        preds = torch.argmax(log_probs, dim=-1)  # (T, N)
        preds = preds.cpu().numpy().T  # (N, T)
        results = []
        for seq in preds:
            last = None
            out_chars = []
            for p in seq:
                if p == self.blank:
                    last = None
                    continue
                if last is None or p != last:
                    out_chars.append(mapper.idx_to_char[p])
                last = p
            results.append("".join(out_chars))
        return results


def train_ctc_step(
    model: CTCModel,
    optimizer: torch.optim.Optimizer,
    imgs: torch.Tensor,
    target_sequences: List[List[int]],
    device: torch.device,
):
    """Single training step computing CTCLoss on the minibatch.

    Args:
        imgs: (N, 1, H, W)
        target_sequences: list of lists of int (target class ids without blank)
    Returns:
        loss.item()
    """
    model.train()
    imgs = imgs.to(device)

    # Prepare targets for CTCLoss: concatenate and provide lengths
    targets = [torch.LongTensor(t).to(device) for t in target_sequences]
    target_lengths = torch.LongTensor([len(t) for t in targets]).to(device)
    if len(targets) == 0 or target_lengths.sum().item() == 0:
        raise ValueError("Empty target sequences provided")
    targets_cat = torch.cat(targets)

    log_probs = model(imgs)  # (T, N, C)
    input_lengths = torch.full((imgs.size(0),), log_probs.size(0), dtype=torch.long).to(device)

    ctc = nn.CTCLoss(blank=model.blank, zero_infinity=True)
    loss = ctc(log_probs, targets_cat, input_lengths, target_lengths)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def train_one_epoch_ctc(
    model: CTCModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
):
    """Train for one epoch over a dataloader producing padded labels.

    Labels are padded with -100; we convert them to variable-length sequences for CTCLoss.
    """
    total_loss = 0.0
    n = 0
    for imgs, labels in dataloader:
        # convert padded labels (with pad -100) to target sequences
        target_seqs = []
        for row in labels.tolist():
            seq = [int(x) for x in row if x >= 0]
            if len(seq) == 0:
                continue
            target_seqs.append(seq)
        if len(target_seqs) == 0:
            continue
        loss = train_ctc_step(model, optimizer, imgs, target_seqs, device)
        total_loss += loss * imgs.size(0)
        n += imgs.size(0)
    return total_loss / n if n > 0 else 0.0


def predict_ctc(model: CTCModel, imgs: torch.Tensor, mapper: CharMapper, device: torch.device) -> List[str]:
    model.eval()
    imgs = imgs.to(device)
    with torch.no_grad():
        log_probs = model(imgs)
        return model.greedy_decode(log_probs, mapper)


def train_model(
    model: CTCModel,
    train_dataset: CaptchaDataset,
    device: torch.device,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-3,
    save_path: Optional[str] = None,
    val_dataset: Optional[CaptchaDataset] = None,
):
    """Train the provided model for a number of epochs using CTCLoss.

    Returns a list of epoch losses.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    dataloader = DataLoader(train_dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=True)

    history = []
    for epoch in range(1, epochs + 1):
        loss = train_one_epoch_ctc(model, dataloader, optimizer, device)
        history.append(loss)

        val_info = ""
        if val_dataset is not None:
            val_dl = DataLoader(val_dataset, batch_size=batch_size, collate_fn=collate_fn)
            imgs, labels = next(iter(val_dl))  # take **only the first batch**
            
            preds = predict_ctc(model, imgs, val_dataset.mapper, device)
            
            def char_level_accuracy(preds: list[str], targets: list[str]) -> float:
                """Compute character-level accuracy between predictions and targets."""
                correct_chars = 0
                total_chars = 0
                for p, t in zip(preds, targets):
                    # Only compare up to the shorter length
                    for pc, tc in zip(p, t):
                        total_chars += 1
                        if pc == tc:
                            correct_chars += 1
                return correct_chars / total_chars if total_chars > 0 else 0.0
            
            # decode labels
            labels_decoded = [
                "".join([val_dataset.mapper.idx_to_char[int(x)] for x in row.tolist() if x >= 0])
                for row in labels
            ]
            
            print('First 5 val. samples:'+ "".join(f"\nPred: {p} → True: {t}" for p, t in zip(preds[:5], labels_decoded[:5])))
            seq_acc = sum(p == t for p, t in zip(preds, labels_decoded)) / len(preds)
            char_acc = char_level_accuracy(preds, labels_decoded)
            
            val_info = f", val_seq_acc={seq_acc:.3f}, val_char_acc={char_acc:.3f}"

        if save_path:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }, f"{save_path}_epoch{epoch}.pt")

        print(f"Epoch {epoch}/{epochs}: loss={loss:.4f}{val_info} (only first val. batch)")

    return history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train CTC CAPTCHA model")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--time-steps", type=int, default=20)
    parser.add_argument("--n-samples", type=int, default=2048)
    parser.add_argument("--length", type=int, default=5)
    parser.add_argument("--save-path", type=str, default=None)
    parser.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    args = parser.parse_args()

    device = torch.device(args.device)
    train_ds = CaptchaDataset(length=args.length, n_samples=args.n_samples)
    val_ds = CaptchaDataset(length=args.length, n_samples=256)
    mapper = train_ds.mapper

    model = CTCModel(num_classes=mapper.num_classes, time_steps=args.time_steps).to(device)
    history = train_model(
        model,
        train_ds,
        device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_path=args.save_path,
        val_dataset=val_ds,
    )
    print("training history:", history)
