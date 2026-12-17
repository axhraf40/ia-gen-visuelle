"""Architectures : GAN U-Net, PatchGAN, VQ-VAE et PixelCNN gated conditionnel."""
import random
import numpy as np
import torch

import torch.nn as nn
import torch.nn.functional as F

def vers_tenseur(x_uint8):
    """(N,H,W,3) uint8 -> (N,3,H,W) float dans [-1, 1]."""
    return torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float().div(127.5).sub(1)

def vers_uint8(t):
    return ((t.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()

def augmenter(x):
    """Symétries du carré (rotations de 90° et miroir) : les zelliges les respectent."""
    k = random.randint(0, 3)
    x = torch.rot90(x, k, dims=(2, 3))
    return torch.flip(x, dims=(3,)) if random.random() < 0.5 else x

class Bloc(nn.Module):
    def __init__(self, cin, cout, descente=True, norm=True, dropout=False):
        super().__init__()
        conv = nn.Conv2d(cin, cout, 4, 2, 1) if descente else nn.ConvTranspose2d(cin, cout, 4, 2, 1)
        couches = [conv]
        if norm:
            couches.append(nn.InstanceNorm2d(cout, affine=True))
        couches.append(nn.LeakyReLU(0.2) if descente else nn.ReLU())
        self.dropout = nn.Dropout(0.5) if dropout else None
        self.f = nn.Sequential(*couches)

    def forward(self, x, garder_dropout=False):
        y = self.f(x)
        if self.dropout is not None:
            y = F.dropout(y, 0.5, training=self.training or garder_dropout)
        return y

class GenerateurUNet(nn.Module):
    def __init__(self, c=64):
        super().__init__()
        self.d1 = Bloc(4, c, norm=False)       # 64
        self.d2 = Bloc(c, 2 * c)               # 32
        self.d3 = Bloc(2 * c, 4 * c)           # 16
        self.d4 = Bloc(4 * c, 8 * c)           # 8
        self.d5 = Bloc(8 * c, 8 * c)           # 4
        self.u1 = Bloc(8 * c, 8 * c, False, dropout=True)        # 8
        self.u2 = Bloc(16 * c, 4 * c, False, dropout=True)       # 16
        self.u3 = Bloc(8 * c, 2 * c, False)                      # 32
        self.u4 = Bloc(4 * c, c, False)                          # 64
        self.sortie = nn.Sequential(nn.ConvTranspose2d(2 * c, 3, 4, 2, 1), nn.Tanh())

    def forward(self, x_abime, masque, garder_dropout=False):
        e1 = self.d1(torch.cat([x_abime, masque], 1))
        e2 = self.d2(e1); e3 = self.d3(e2); e4 = self.d4(e3); e5 = self.d5(e4)
        y = self.u1(e5, garder_dropout)
        y = self.u2(torch.cat([y, e4], 1), garder_dropout)
        y = self.u3(torch.cat([y, e3], 1))
        y = self.u4(torch.cat([y, e2], 1))
        return self.sortie(torch.cat([y, e1], 1))

class DiscriminateurPatch(nn.Module):
    def __init__(self, c=64):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(4, c, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(c, 2 * c, 4, 2, 1), nn.InstanceNorm2d(2 * c, affine=True), nn.LeakyReLU(0.2),
            nn.Conv2d(2 * c, 4 * c, 4, 2, 1), nn.InstanceNorm2d(4 * c, affine=True), nn.LeakyReLU(0.2),
            nn.Conv2d(4 * c, 1, 3, 1, 1))

    def forward(self, x, masque):
        return self.f(torch.cat([x, masque], 1))

class ResBloc(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.ReLU(), nn.Conv2d(c, c, 3, 1, 1), nn.ReLU(), nn.Conv2d(c, c, 1))

    def forward(self, x):
        return x + self.f(x)

class QuantifieurEMA(nn.Module):
    def __init__(self, k, d, decroissance=0.99, eps=1e-5):
        super().__init__()
        self.k, self.d, self.decroissance, self.eps = k, d, decroissance, eps
        emb = torch.randn(k, d)
        self.register_buffer("dico", emb)
        self.register_buffer("taille_amas", torch.zeros(k))
        self.register_buffer("somme_emb", emb.clone())
        self.register_buffer("initialise", torch.tensor(False))

    def forward(self, z):                       # z : (B, D, H, W)
        B, D, H, W = z.shape
        plat = z.permute(0, 2, 3, 1).reshape(-1, D)
        if self.training and not bool(self.initialise):
            # Initialisation sur les données : chaque code part d'un vecteur réel de l'encodeur
            choix = plat[torch.randint(0, plat.shape[0], (self.k,), device=plat.device)].detach()
            self.dico.copy_(choix); self.somme_emb.copy_(choix)
            self.taille_amas.fill_(1.0); self.initialise.fill_(True)
        dist = plat.pow(2).sum(1, keepdim=True) - 2 * plat @ self.dico.t() + self.dico.pow(2).sum(1)
        idx = dist.argmin(1)
        q = self.dico[idx].view(B, H, W, D).permute(0, 3, 1, 2).clone()
        if self.training:
            with torch.no_grad():   # mise à jour EMA hors du graphe de gradient
                plat_d = plat.detach()
                onehot = F.one_hot(idx, self.k).type(plat_d.dtype)
                self.taille_amas.mul_(self.decroissance).add_(onehot.sum(0), alpha=1 - self.decroissance)
                self.somme_emb.mul_(self.decroissance).add_(onehot.t() @ plat_d, alpha=1 - self.decroissance)
                n = self.taille_amas.sum()
                taille = (self.taille_amas + self.eps) / (n + self.k * self.eps) * n
                self.dico.copy_(self.somme_emb / taille.unsqueeze(1))
                # Codes morts (presque jamais choisis) : on les replace sur des vecteurs du lot courant
                morts = self.taille_amas < 0.5
                if morts.any():
                    nouveaux = plat_d[torch.randint(0, plat_d.shape[0], (int(morts.sum()),), device=plat_d.device)]
                    self.dico[morts] = nouveaux; self.somme_emb[morts] = nouveaux; self.taille_amas[morts] = 1.0
        perte_engagement = F.mse_loss(z, q.detach())
        q = z + (q - z).detach()                # estimateur « straight-through »
        proba = torch.bincount(idx, minlength=self.k).float() / idx.numel()
        perplexite = torch.exp(-(proba * (proba + 1e-10).log()).sum())
        return q, perte_engagement, idx.view(B, H, W), perplexite

    def decoder_indices(self, idx):
        return self.dico[idx].permute(0, 3, 1, 2)

class VQVAE(nn.Module):
    def __init__(self, k=512, d=64, c=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3, c // 2, 4, 2, 1), nn.ReLU(), nn.Conv2d(c // 2, c, 4, 2, 1),
                                 nn.ReLU(), nn.Conv2d(c, c, 3, 1, 1), ResBloc(c), ResBloc(c), nn.ReLU(),
                                 nn.Conv2d(c, d, 1))
        self.vq = QuantifieurEMA(k, d)
        self.dec = nn.Sequential(nn.Conv2d(d, c, 3, 1, 1), ResBloc(c), ResBloc(c), nn.ReLU(),
                                 nn.ConvTranspose2d(c, c // 2, 4, 2, 1), nn.ReLU(),
                                 nn.ConvTranspose2d(c // 2, 3, 4, 2, 1), nn.Tanh())

    def forward(self, x):
        q, perte_eng, idx, perp = self.vq(self.enc(x))
        return self.dec(q), perte_eng, idx, perp

    @torch.no_grad()
    def encoder_indices(self, x):
        return self.vq(self.enc(x))[2]

    @torch.no_grad()
    def decoder_indices(self, idx):
        return self.dec(self.vq.decoder_indices(idx))

class CoucheGatedMasquee(nn.Module):
    """Couche du PixelCNN gated (van den Oord et al., 2016) : pile verticale + pile horizontale."""
    def __init__(self, type_masque, dim, noyau, dim_cond, residuel=True):
        super().__init__()
        self.type_masque, self.residuel = type_masque, residuel
        self.vert = nn.Conv2d(dim, 2 * dim, (noyau // 2 + 1, noyau), 1, (noyau // 2, noyau // 2))
        self.vert_vers_horiz = nn.Conv2d(2 * dim, 2 * dim, 1)
        self.horiz = nn.Conv2d(dim, 2 * dim, (1, noyau // 2 + 1), 1, (0, noyau // 2))
        self.horiz_res = nn.Conv2d(dim, dim, 1)
        self.cond = nn.Conv2d(dim_cond, 2 * dim, 1)

    def rendre_causale(self):
        self.vert.weight.data[:, :, -1].zero_()      # la ligne courante est cachée
        self.horiz.weight.data[:, :, :, -1].zero_()  # le pixel courant est caché

    @staticmethod
    def porte(x):
        a, b = x.chunk(2, 1)
        return torch.tanh(a) * torch.sigmoid(b)

    def forward(self, x_v, x_h, h):
        if self.type_masque == "A":
            self.rendre_causale()
        H, W = x_v.shape[-2:]
        c = self.cond(h)
        h_vert = self.vert(x_v)[:, :, :H, :]
        sortie_v = self.porte(h_vert + c)
        h_horiz = self.horiz(x_h)[:, :, :, :W]
        sortie = self.porte(self.vert_vers_horiz(h_vert) + h_horiz + c)
        sortie_h = self.horiz_res(sortie)
        return sortie_v, (sortie_h + x_h) if self.residuel else sortie_h

class PixelCNNConditionnel(nn.Module):
    """Prédit les codes manquants ; conditionné par la grille des codes visibles (code k = inconnu)."""
    def __init__(self, k=512, dim=128, couches=12, dim_cond=128):
        super().__init__()
        self.k = k
        self.emb = nn.Embedding(k, dim)
        self.emb_cond = nn.Embedding(k + 1, dim_cond)
        self.reseau_cond = nn.Sequential(*[nn.Sequential(nn.Conv2d(dim_cond, dim_cond, 3, 1, d, dilation=d),
                                                         nn.ReLU()) for d in (1, 2, 4, 8, 1)])
        self.couches = nn.ModuleList(
            [CoucheGatedMasquee("A" if i == 0 else "B", dim, 7 if i == 0 else 3, dim_cond, residuel=(i > 0))
             for i in range(couches)])
        self.sortie = nn.Sequential(nn.Conv2d(dim, 256, 1), nn.ReLU(), nn.Conv2d(256, k, 1))

    def conditionnement(self, codes_visibles):
        return self.reseau_cond(self.emb_cond(codes_visibles).permute(0, 3, 1, 2))

    def forward(self, codes, h, position=None):
        x = self.emb(codes).permute(0, 3, 1, 2)
        x_v, x_h = x, x
        for couche in self.couches:
            x_v, x_h = couche(x_v, x_h, h)
        if position is not None:          # échantillonnage : seule la case (r, c) est utile
            r, c = position
            x_h = x_h[:, :, r:r + 1, c:c + 1]
        return self.sortie(x_h)
