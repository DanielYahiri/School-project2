"""Partie VII : interprétabilité (Grad-CAM pour les réseaux, noms lisibles des caractéristiques pour SHAP)."""
import numpy as np
import torch
import torch.nn.functional as F

from .dl import DEVICE


def gradcam(model, layer, x, target=None):
    """Grad-CAM (Selvaraju et al., 2017) : importance de chaque région pour la catégorie visée.
    Renvoie des cartes (n, H, W) dans [0, 1], à la taille de l'image d'entrée, et les probabilités."""
    store = {}

    def fwd(_, __, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    h = layer.register_forward_hook(fwd)
    model.eval()
    x = x.to(DEVICE)
    with torch.enable_grad():
        out = model(x)
        t = out.argmax(1) if target is None else torch.as_tensor(target, device=DEVICE).view(-1)
        model.zero_grad(set_to_none=True)
        out.gather(1, t.view(-1, 1)).sum().backward()
    h.remove()
    w = store["g"].mean((2, 3), keepdim=True)
    cam = F.relu((w * store["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam / cam.flatten(1).max(1)[0].clamp_min(1e-8)[:, None, None]
    return cam.detach().cpu().numpy(), torch.softmax(out.detach().float(), 1).cpu().numpy()


FAMILLES = {"stats": "", "hist": "histogramme", "glcm": "GLCM", "lbp": "LBP", "gabor": "Gabor", "hog": "HOG"}
NOMS = {"moyenne": "moyenne", "variance": "variance", "ecart_type": "écart-type", "min": "minimum", "max": "maximum",
        "asymetrie": "asymétrie", "aplatissement": "aplatissement"}


def readable(col):
    """'b*|stats|moyenne' -> 'b* · moyenne' ; 'H|glcm|contraste_d1' -> 'H · GLCM contraste_d1'."""
    canal, fam, nom = col.split("|")
    if fam == "stats":
        return f"{canal} · {NOMS.get(nom, nom)}"
    if fam == "hist":
        return f"{canal} · histogramme, classe {int(nom[1:]) + 1}/16"
    return f"{canal} · {FAMILLES[fam]} {nom}"
