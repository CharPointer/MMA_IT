"""PyTorch lenteliniai ir multimodaliniai (su dėmesio telkimu) neuroniniai tinklai."""
import copy
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ml.config import MAX_IMGS_PER_PROPERTY
from ml.metrics import LOG_PRICE_MAX, LOG_PRICE_MIN


class GatedAttentionPool(nn.Module):
    """
    Dėmesio telkimo (gated attention pooling) sluoksnis kintamam nuotraukų skaičiui (0..K).
    Išmoksta skirti didesnį svorį kainai svarbioms nuotraukoms (pvz., vaizdui į jūrą, fasadui, baseinui).
    """

    def __init__(self, embed_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.attn_v = nn.Linear(embed_dim, hidden_dim)
        self.attn_u = nn.Linear(embed_dim, hidden_dim)
        self.attn_w = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        x: (B, K, D) — vaizdų įterpimai
        mask: (B, K) — True ten, kur yra reali nuotrauka, False kur užpildymas
        """
        h = torch.tanh(self.attn_v(x)) * torch.sigmoid(self.attn_u(x))
        scores = self.attn_w(h).squeeze(-1)  # (B, K)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=-1)  # (B, K)
        # Jei objektas neturi nė vienos nuotraukos, nuliname svorius
        has_any = mask.any(dim=-1, keepdim=True).float()
        weights = weights * has_any
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)  # (B, D)
        return pooled


class MultimodalPriceNet(nn.Module):
    """
    Lanksti PyTorch regresijos architektūra:
    - Lentelinė šaka (MLP su LayerNorm, SiLU ir Dropout)
    - Pasirenkama multimodalinė vaizdų šaka (GatedAttentionPool + projekcija)
    """

    def __init__(
        self,
        tab_dim: int,
        hidden_dims: tuple[int, ...] = (256, 128, 64),
        dropout: float = 0.2,
        use_images: bool = False,
        img_embed_dim: int = 512,
        img_proj_dim: int = 32,
    ):
        super().__init__()
        self.use_images = use_images
        self.img_embed_dim = img_embed_dim

        if use_images:
            self.img_pool = GatedAttentionPool(img_embed_dim, hidden_dim=64)
            self.img_proj = nn.Sequential(
                nn.LayerNorm(img_embed_dim),
                nn.Dropout(dropout),
                nn.Linear(img_embed_dim, img_proj_dim),
                nn.LayerNorm(img_proj_dim),
                nn.SiLU(),
            )
            in_dim = tab_dim + img_proj_dim + 1  # +1 už has_images požymį
        else:
            self.img_pool = None
            self.img_proj = None
            in_dim = tab_dim

        layers = []
        prev_dim = in_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.SiLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        x_tab: torch.Tensor,
        x_img: Optional[torch.Tensor] = None,
        img_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.use_images:
            pooled = self.img_pool(x_img, img_mask)
            img_feat = self.img_proj(pooled)
            has_img = img_mask.any(dim=-1, keepdim=True).float()
            img_feat = img_feat * has_img
            fused = torch.cat([x_tab, img_feat, has_img], dim=-1)
        else:
            fused = x_tab
        return self.mlp(fused).squeeze(-1)


class _PropertyDataset(Dataset):
    def __init__(
        self,
        X_tab: np.ndarray,
        y: Optional[np.ndarray] = None,
        img_bags: Optional[list[Optional[np.ndarray]]] = None,
        embed_dim: int = 512,
        max_imgs: int = MAX_IMGS_PER_PROPERTY,
    ):
        self.X_tab = np.asarray(X_tab, dtype=np.float32)
        self.y = None if y is None else np.asarray(y, dtype=np.float32)
        self.img_bags = img_bags
        self.embed_dim = embed_dim
        self.max_imgs = max_imgs

    def __len__(self):
        return len(self.X_tab)

    def __getitem__(self, idx):
        x_tab = torch.from_numpy(self.X_tab[idx])
        items = [x_tab]

        if self.img_bags is not None:
            bag = self.img_bags[idx]
            x_img = np.zeros((self.max_imgs, self.embed_dim), dtype=np.float32)
            mask = np.zeros((self.max_imgs,), dtype=bool)
            if bag is not None and len(bag) > 0:
                k = min(len(bag), self.max_imgs)
                x_img[:k] = bag[:k]
                mask[:k] = True
            items.append(torch.from_numpy(x_img))
            items.append(torch.from_numpy(mask))

        if self.y is not None:
            items.append(torch.tensor(self.y[idx], dtype=torch.float32))

        return tuple(items)


class PyTorchPriceRegressor:
    """Patogus PyTorch tinklo apvalkalas su ankstyvuoju stabdymu ir serializacija."""

    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (256, 128, 64),
        dropout: float = 0.2,
        use_images: bool = False,
        img_proj_dim: int = 32,
        lr: float = 1e-3,
        weight_decay: float = 1e-3,
        batch_size: int = 128,
        epochs: int = 60,
        patience: int = 10,
        max_imgs: int = MAX_IMGS_PER_PROPERTY,
        random_state: int = 0,
        device: Optional[str] = None,
    ):
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = dropout
        self.use_images = use_images
        self.img_proj_dim = img_proj_dim
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.max_imgs = max_imgs
        self.random_state = random_state
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model_: Optional[MultimodalPriceNet] = None
        self.tab_dim_: int = 0
        self.img_embed_dim_: int = 512
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
        self.best_epoch_: int = 0

    def _set_seed(self):
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)

    def fit(
        self,
        X_tab: np.ndarray,
        y_log: np.ndarray,
        img_bags: Optional[list[Optional[np.ndarray]]] = None,
        val_X_tab: Optional[np.ndarray] = None,
        val_y_log: Optional[np.ndarray] = None,
        val_img_bags: Optional[list[Optional[np.ndarray]]] = None,
    ):
        self._set_seed()
        X_tab = np.asarray(X_tab, dtype=np.float32)
        y_log = np.asarray(y_log, dtype=np.float32)

        # Jei validacijos rinkinys nepateiktas (pvz., galutinis mokymas ant visų duomenų),
        # atskiriame 10% vidiniam ankstyvajam stabdymui
        if val_X_tab is None or val_y_log is None:
            rng = np.random.RandomState(self.random_state)
            n = len(X_tab)
            perm = rng.permutation(n)
            n_val = max(1, int(0.1 * n))
            va_i, tr_i = perm[:n_val], perm[n_val:]
            tr_X, tr_y = X_tab[tr_i], y_log[tr_i]
            va_X, va_y = X_tab[va_i], y_log[va_i]
            tr_bags = None if img_bags is None else [img_bags[i] for i in tr_i]
            va_bags = None if img_bags is None else [img_bags[i] for i in va_i]
        else:
            tr_X, tr_y, tr_bags = X_tab, y_log, img_bags
            va_X = np.asarray(val_X_tab, dtype=np.float32)
            va_y = np.asarray(val_y_log, dtype=np.float32)
            va_bags = val_img_bags

        self.tab_dim_ = int(tr_X.shape[1])
        if self.use_images and tr_bags is not None:
            for bag in tr_bags:
                if bag is not None and len(bag) > 0:
                    self.img_embed_dim_ = int(bag.shape[1])
                    break

        # Normalizuojame tikslinį kintamąjį mokymo stabilumui
        self.y_mean_ = float(np.mean(tr_y))
        self.y_std_ = float(np.std(tr_y)) or 1.0
        tr_y_norm = (tr_y - self.y_mean_) / self.y_std_
        va_y_norm = (va_y - self.y_mean_) / self.y_std_

        tr_ds = _PropertyDataset(
            tr_X, tr_y_norm, tr_bags if self.use_images else None,
            embed_dim=self.img_embed_dim_, max_imgs=self.max_imgs,
        )
        va_ds = _PropertyDataset(
            va_X, va_y_norm, va_bags if self.use_images else None,
            embed_dim=self.img_embed_dim_, max_imgs=self.max_imgs,
        )
        tr_loader = DataLoader(tr_ds, batch_size=self.batch_size, shuffle=True)
        va_loader = DataLoader(va_ds, batch_size=max(256, self.batch_size), shuffle=False)

        self.model_ = MultimodalPriceNet(
            tab_dim=self.tab_dim_,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
            use_images=self.use_images,
            img_embed_dim=self.img_embed_dim_,
            img_proj_dim=self.img_proj_dim,
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))
        criterion = nn.HuberLoss(delta=1.0)

        best_val_loss = float("inf")
        best_state = copy.deepcopy(self.model_.state_dict())
        no_improve = 0

        for epoch in range(1, self.epochs + 1):
            self.model_.train()
            for batch in tr_loader:
                optimizer.zero_grad()
                if self.use_images:
                    x_tab, x_img, mask, y_b = batch
                    preds = self.model_(
                        x_tab.to(self.device), x_img.to(self.device), mask.to(self.device)
                    )
                else:
                    x_tab, y_b = batch
                    preds = self.model_(x_tab.to(self.device))
                loss = criterion(preds, y_b.to(self.device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=2.0)
                optimizer.step()
            scheduler.step()

            # Validacijos nuostolis
            self.model_.eval()
            val_losses = []
            with torch.no_grad():
                for batch in va_loader:
                    if self.use_images:
                        x_tab, x_img, mask, y_b = batch
                        preds = self.model_(
                            x_tab.to(self.device), x_img.to(self.device), mask.to(self.device)
                        )
                    else:
                        x_tab, y_b = batch
                        preds = self.model_(x_tab.to(self.device))
                    val_losses.append(
                        criterion(preds, y_b.to(self.device)).item() * len(y_b)
                    )
            val_loss = float(np.sum(val_losses) / len(va_ds))

            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_state = copy.deepcopy(self.model_.state_dict())
                self.best_epoch_ = epoch
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def predict(
        self,
        X_tab: np.ndarray,
        img_bags: Optional[list[Optional[np.ndarray]]] = None,
    ) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Modelis dar neapmokytas.")
        ds = _PropertyDataset(
            np.asarray(X_tab, dtype=np.float32),
            y=None,
            img_bags=img_bags if self.use_images else None,
            embed_dim=self.img_embed_dim_,
            max_imgs=self.max_imgs,
        )
        loader = DataLoader(ds, batch_size=max(256, self.batch_size), shuffle=False)
        preds = []
        self.model_.eval()
        with torch.no_grad():
            for batch in loader:
                if self.use_images:
                    x_tab, x_img, mask = batch
                    out = self.model_(
                        x_tab.to(self.device), x_img.to(self.device), mask.to(self.device)
                    )
                else:
                    (x_tab,) = batch
                    out = self.model_(x_tab.to(self.device))
                preds.append(out.cpu().numpy())

        y_pred_norm = np.concatenate(preds, axis=0)
        y_pred_log = y_pred_norm * self.y_std_ + self.y_mean_
        return np.clip(y_pred_log, LOG_PRICE_MIN, LOG_PRICE_MAX)

    def to_cpu_state(self) -> dict:
        """Paruošia lengvai išsaugomą būseną (be priklausomybės nuo GPU)."""
        return {
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "use_images": self.use_images,
            "img_proj_dim": self.img_proj_dim,
            "max_imgs": self.max_imgs,
            "tab_dim": self.tab_dim_,
            "img_embed_dim": self.img_embed_dim_,
            "y_mean": self.y_mean_,
            "y_std": self.y_std_,
            "state_dict": {k: v.detach().cpu() for k, v in self.model_.state_dict().items()},
        }

    @classmethod
    def from_cpu_state(cls, state: dict, device: Optional[str] = None) -> "PyTorchPriceRegressor":
        obj = cls(
            hidden_dims=tuple(state["hidden_dims"]),
            dropout=state["dropout"],
            use_images=state["use_images"],
            img_proj_dim=state["img_proj_dim"],
            max_imgs=state["max_imgs"],
            device=device or "cpu",
        )
        obj.tab_dim_ = state["tab_dim"]
        obj.img_embed_dim_ = state["img_embed_dim"]
        obj.y_mean_ = state["y_mean"]
        obj.y_std_ = state["y_std"]
        obj.model_ = MultimodalPriceNet(
            tab_dim=obj.tab_dim_,
            hidden_dims=obj.hidden_dims,
            dropout=obj.dropout,
            use_images=obj.use_images,
            img_embed_dim=obj.img_embed_dim_,
            img_proj_dim=obj.img_proj_dim,
        ).to(obj.device)
        obj.model_.load_state_dict(state["state_dict"])
        obj.model_.eval()
        return obj
