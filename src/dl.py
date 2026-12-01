"""Parties IV et V : réseaux de neurones (PyTorch).

Briques combinables (corps x tête) pour les modèles M1–M8 et les variantes d'ablation A1–A7 :
- corps : CNN, CNN multi-échelle, CNN (+ multi-échelle) + Transformer, ResNet50, EfficientNet-B0 ;
- têtes : linéaire (softmax), siamoise (plongement + prototypes), ANFIS (neuro-flou de Takagi-Sugeno).
Entrées : RGB, ou empilement d'espaces de couleur (RGB, HSV avec H en cos/sin, LAB)."""
import copy
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

from .preprocess import augment

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGENET = (np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- entrées
def channels_of(img, spaces=("RGB",)):
    """Image uint8 RGB -> (h, w, C) float32 dans [0, 1] (H codée en cos/sin, ramenée dans [0, 1])."""
    out = []
    for sp in spaces:
        if sp == "RGB":
            out.append(img.astype(np.float32) / 255)
        elif sp == "LAB":
            out.append(cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32) / 255)
        elif sp == "HSV":
            h = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
            ang = h[..., 0] * (np.pi / 90)
            out.append(np.dstack([(np.cos(ang) + 1) / 2, (np.sin(ang) + 1) / 2, h[..., 1] / 255, h[..., 2] / 255]))
    return np.dstack(out)


def n_channels(spaces):
    return sum({"RGB": 3, "LAB": 3, "HSV": 4}[s] for s in spaces)


def input_stats(X, spaces):
    """Moyenne / écart-type par canal sur l'entraînement (RGB seul : statistiques ImageNet)."""
    if tuple(spaces) == ("RGB",):
        return IMAGENET
    A = np.stack([channels_of(x, spaces) for x in X[:: max(1, len(X) // 800)]])
    return A.mean((0, 1, 2)), A.std((0, 1, 2)) + 1e-6


class BeanDataset(Dataset):
    def __init__(self, X, y, groups, spaces=("RGB",), stats=IMAGENET, train=False, seed=0):
        self.X, self.y, self.g = X, np.asarray(y), np.asarray(groups)
        self.spaces, self.mean, self.std, self.train = spaces, stats[0], stats[1], train
        self.seed = seed

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        if self.train:  # graine différente à chaque appel, chaque processus et chaque époque
            img = augment(self.X[i], np.random.default_rng([self.seed, i, int(torch.randint(0, 2 ** 31, (1,)))]))
        else:
            img = self.X[i]
        a = (channels_of(img, self.spaces) - self.mean) / self.std
        return torch.from_numpy(a.transpose(2, 0, 1).copy()).float(), int(self.y[i]), int(self.g[i])


# ---------------------------------------------------------------- corps
def conv_bn(cin, cout, k=3, d=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=d * (k // 2), dilation=d, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.f = nn.Sequential(conv_bn(cin, cout), conv_bn(cout, cout), nn.MaxPool2d(2))

    def forward(self, x):
        return self.f(x)


class MultiScaleBlock(nn.Module):
    """Branches 3x3 (textures fines), 5x5 (structures intermédiaires), 3x3 dilatée d=3 (champ 7x7, structures
    globales), concaténées puis fusionnées par une convolution 1x1."""
    def __init__(self, cin, cout):
        super().__init__()
        c = cout // 2
        self.b3, self.b5, self.b7 = conv_bn(cin, c, 3), conv_bn(cin, c, 5), conv_bn(cin, c, 3, d=3)
        self.fuse = nn.Sequential(conv_bn(3 * c, cout, 1), conv_bn(cout, cout), nn.MaxPool2d(2))

    def forward(self, x):
        return self.fuse(torch.cat([self.b3(x), self.b5(x), self.b7(x)], 1))


def conv_maps(in_ch, multiscale=False):
    """60x60 -> 7x7x128."""
    B = MultiScaleBlock if multiscale else ConvBlock
    return nn.Sequential(B(in_ch, 32), B(32, 64), B(64, 128))


class PooledBody(nn.Module):
    def __init__(self, maps, dim=128):
        super().__init__()
        self.maps, self.dim = maps, dim

    def forward(self, x):
        return self.maps(x).mean((2, 3))


class TransformerBody(nn.Module):
    """Cartes CNN 7x7 -> 49 jetons (une région chacun) + jeton [CLS] -> Transformer Encoder -> [CLS]."""
    def __init__(self, maps, dim=128, depth=2, heads=4, n_tokens=49):
        super().__init__()
        self.maps, self.dim = maps, dim
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n_tokens + 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.attn = None

    def forward(self, x):
        t = self.maps(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos
        return self.norm(self.encoder(t)[:, 0])


class PretrainedBody(nn.Module):
    """ResNet50 / EfficientNet-B0 (ImageNet), images agrandies à 128 px."""
    def __init__(self, name, pretrained=True, size=128):
        super().__init__()
        import torchvision.models as tvm
        if name == "resnet50":
            m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            self.dim, m.fc = m.fc.in_features, nn.Identity()
        else:
            m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
            self.dim, m.classifier = m.classifier[1].in_features, nn.Identity()
        self.net, self.size = m, size

    def forward(self, x):
        return self.net(F.interpolate(x, size=self.size, mode="bilinear", align_corners=False))


# ---------------------------------------------------------------- têtes
class ANFIS(nn.Module):
    """ANFIS de Takagi-Sugeno du premier ordre (Jang, 1993), sous forme différentiable.
    Couche 1 : fonctions d'appartenance gaussiennes ; 2 : force de chaque règle (produit) ;
    3 : normalisation ; 4 : conséquents linéaires ; 5 : somme pondérée -> scores des catégories."""
    def __init__(self, d_in, n_rules=12, n_out=3):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(n_rules, d_in))
        self.log_sigma = nn.Parameter(torch.zeros(n_rules, d_in))
        self.conseq = nn.Linear(d_in, n_rules * n_out)
        self.n_rules, self.n_out = n_rules, n_out

    def firing(self, x):
        z = (x[:, None, :] - self.centers) / self.log_sigma.exp()
        return torch.softmax(-0.5 * (z ** 2).sum(-1), 1)

    def forward(self, x):
        w = self.firing(x)
        f = self.conseq(x).view(-1, self.n_rules, self.n_out)
        return (w[..., None] * f).sum(1)


class Net(nn.Module):
    """corps -> tête. head : 'linear' | 'anfis' | 'siamese'."""
    def __init__(self, body, head="linear", n_classes=3, emb=64, anfis_dim=8, n_rules=12, drop=0.3):
        super().__init__()
        self.body, self.kind, self.drop = body, head, nn.Dropout(drop)
        if head == "linear":
            self.head = nn.Linear(body.dim, n_classes)
        elif head == "anfis":
            self.reduce = nn.Sequential(nn.Linear(body.dim, anfis_dim), nn.BatchNorm1d(anfis_dim))
            self.head = ANFIS(anfis_dim, n_rules, n_classes)
        elif head == "siamese":
            self.head = nn.Linear(body.dim, emb)
            self.register_buffer("prototypes", torch.zeros(n_classes, emb))
        else:
            raise ValueError(head)

    def features(self, x):
        return self.body(x)

    def embed(self, x):
        return F.normalize(self.head(self.body(x)), dim=1)

    def forward(self, x):
        if self.kind == "siamese":
            return 10 * self.embed(x) @ F.normalize(self.prototypes, dim=1).T
        h = self.drop(self.body(x))
        return self.head(self.reduce(h) if self.kind == "anfis" else h)


BODIES = {
    "cnn": lambda c, p: PooledBody(conv_maps(c)),
    "multiscale": lambda c, p: PooledBody(conv_maps(c, multiscale=True)),
    "cnn_transformer": lambda c, p: TransformerBody(conv_maps(c)),
    "multiscale_transformer": lambda c, p: TransformerBody(conv_maps(c, multiscale=True)),
    "resnet50": lambda c, p: PretrainedBody("resnet50", p),
    "efficientnet": lambda c, p: PretrainedBody("efficientnet", p),
}

ARCHITECTURES = {  # Partie IV
    "M1": ("CNN classique", "cnn", "linear"),
    "M2": ("ResNet50", "resnet50", "linear"),
    "M3": ("EfficientNet-B0", "efficientnet", "linear"),
    "M4": ("CNN multi-échelle", "multiscale", "linear"),
    "M5": ("CNN + Transformer", "cnn_transformer", "linear"),
    "M6": ("CNN siamois", "cnn", "siamese"),
    "M7": ("CNN-Transformer siamois", "cnn_transformer", "siamese"),
    "M8": ("CNN-Transformer-ANFIS", "multiscale_transformer", "anfis"),
}


def build(body, head, spaces=("RGB",), pretrained=True):
    return Net(BODIES[body](n_channels(spaces), pretrained), head)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- pertes
def pair_loss(z, y, g, margin=1.0):
    """Perte contrastive (Hadsell et al., 2006) sur toutes les paires du lot, branches à poids partagés.
    Paires positives : même catégorie mais fèves différentes (deux clichés d'une même fève ne doivent pas
    apprendre l'identité de la fève). Positives et négatives pèsent autant."""
    d = torch.cdist(z, z)
    tri = torch.ones_like(d, dtype=torch.bool).triu(1)
    same, other_bean = y[:, None] == y[None, :], g[:, None] != g[None, :]
    pos, neg = same & other_bean & tri, ~same & tri
    lp = (d[pos] ** 2).mean() if pos.any() else d.sum() * 0
    ln = (F.relu(margin - d[neg]) ** 2).mean() if neg.any() else d.sum() * 0
    return lp + ln


# ---------------------------------------------------------------- entraînement
@torch.no_grad()
def predict(model, loader, what="proba"):
    model.eval()
    out = []
    for x, _, _ in loader:
        x = x.to(DEVICE, non_blocking=True)
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            o = {"proba": lambda: torch.softmax(model(x).float(), 1), "features": lambda: model.features(x),
                 "embed": lambda: model.embed(x)}[what]()
        out.append(o.float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def set_prototypes(model, loader, y):
    Z = torch.from_numpy(predict(model, loader, "embed"))
    y = torch.as_tensor(np.asarray(y))
    model.prototypes.copy_(torch.stack([Z[y == k].mean(0) for k in range(len(model.prototypes))]).to(DEVICE))


def train_model(model, train_ds, val_ds, epochs=40, patience=8, lr=1e-3, batch=64, class_weights=None,
                seed=42, workers=2, verbose=True):
    """AdamW + cosinus, arrêt précoce sur le macro-F1 de validation. Renvoie le meilleur modèle et l'historique."""
    set_seed(seed)
    model = model.to(DEVICE)
    gen = torch.Generator().manual_seed(seed)
    tl = DataLoader(train_ds, batch, shuffle=True, num_workers=workers, generator=gen, drop_last=True,
                    pin_memory=DEVICE.type == "cuda", persistent_workers=workers > 0)
    plain = copy.copy(train_ds)
    plain.train = False
    pl = DataLoader(plain, 256, num_workers=workers)
    vl = DataLoader(val_ds, 256, num_workers=workers)
    pretrained = isinstance(model.body, PretrainedBody)
    groups = [{"params": model.body.parameters(), "lr": lr / 10 if pretrained else lr},
              {"params": [p for n, p in model.named_parameters() if not n.startswith("body.")], "lr": lr}]
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
    cw = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32, device=DEVICE)
    hist, best, best_f1, wait, t0 = [], None, -1, 0, time.time()
    for ep in range(epochs):
        model.train()
        tot, n = 0.0, 0
        for x, y, g in tl:
            x, y, g = x.to(DEVICE, non_blocking=True), y.to(DEVICE), g.to(DEVICE)
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                if model.kind == "siamese":
                    loss = pair_loss(model.embed(x).float(), y, g)
                else:
                    loss = F.cross_entropy(model(x).float(), y, weight=cw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot, n = tot + loss.item() * len(y), n + len(y)
        sched.step()
        if model.kind == "siamese":
            set_prototypes(model, pl, train_ds.y)
        f1 = f1_score(val_ds.y, predict(model, vl).argmax(1), average="macro")
        hist.append({"epoch": ep + 1, "perte": tot / n, "f1_val": f1})
        if f1 > best_f1:
            best_f1, best, wait = f1, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        if verbose:
            print(f"  époque {ep + 1:2d}  perte {tot / n:.3f}  macro-F1 val {f1:.3f}", end="\r")
        if wait >= patience:
            break
    model.load_state_dict(best)
    return model, hist, time.time() - t0


@torch.no_grad()
def inference_time(model, loader, repeats=2):
    """Millisecondes par image (lots de 256, après un passage de chauffe)."""
    predict(model, loader)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(repeats):
        predict(model, loader)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return 1000 * (time.time() - t0) / (repeats * len(loader.dataset))


# ---------------------------------------------------------------- comparaison statistique
def mcnemar(y, pred_a, pred_b):
    """Test exact de McNemar : les deux modèles se trompent-ils sur les mêmes images ? -> (b, c, p)."""
    from scipy.stats import binomtest
    ok_a, ok_b = pred_a == y, pred_b == y
    b, c = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    return b, c, (binomtest(b, b + c).pvalue if b + c else 1.0)


def bootstrap_diff(y, pred_a, pred_b, groups, n=2000, seed=0):
    """Écart de macro-F1 (a - b) et intervalle à 95 %, en tirant des fèves (et non des images) avec remise."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    beans = np.unique(groups)
    idx = {b: np.flatnonzero(groups == b) for b in beans}
    d = []
    for _ in range(n):
        s = np.concatenate([idx[b] for b in rng.choice(beans, len(beans))])
        d.append(f1_score(y[s], pred_a[s], average="macro") - f1_score(y[s], pred_b[s], average="macro"))
    d = np.array(d)
    return f1_score(y, pred_a, average="macro") - f1_score(y, pred_b, average="macro"), *np.percentile(d, [2.5, 97.5])


# ---------------------------------------------------------------- Partie V : ablation
ABLATIONS = {  # variante : (nom, corps, tête, espaces de couleur, modèle identique de la Partie IV)
    "A1": ("CNN seul", "cnn", "linear", ("RGB",), "M1"),
    "A2": ("CNN + espaces de couleur", "cnn", "linear", ("RGB", "HSV", "LAB"), None),
    "A3": ("CNN multi-échelle + fusion", "multiscale", "linear", ("RGB",), "M4"),
    "A4": ("CNN + siamois", "cnn", "siamese", ("RGB",), "M6"),
    "A5": ("CNN + ANFIS", "cnn", "anfis", ("RGB",), None),
    "A6": ("CNN + Transformer + siamois", "cnn_transformer", "siamese", ("RGB",), "M7"),
    "A7": ("CNN-Transformer-ANFIS (complet)", "multiscale_transformer", "anfis", ("RGB",), "M8"),
}


@torch.no_grad()
def anfis_firing(model, loader):
    """Force normalisée de chaque règle floue pour chaque image -> (n, règles)."""
    model.eval()
    out = []
    for x, _, _ in loader:
        x = x.to(DEVICE)
        out.append(model.head.firing(model.reduce(model.body(x))).float().cpu())
    return torch.cat(out).numpy()
