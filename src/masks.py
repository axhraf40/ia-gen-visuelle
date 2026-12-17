"""Génération des masques carrés, irréguliers et centraux."""
import math
import numpy as np
import cv2

import cv2

def masque_carre(T, ratio, rng):
    c = int(round(T * math.sqrt(ratio)))
    x, y = rng.integers(0, T - c + 1, size=2)
    m = np.zeros((T, T), np.float32)
    m[y:y + c, x:x + c] = 1
    return m

def masque_central(T, ratio, rng=None):
    c = int(round(T * math.sqrt(ratio)))
    d = (T - c) // 2
    m = np.zeros((T, T), np.float32)
    m[d:d + c, d:d + c] = 1
    return m

def masque_irregulier(T, ratio, rng):
    m = np.zeros((T, T), np.uint8)
    while m.mean() < ratio:
        x, y = rng.integers(0, T, size=2)
        for _ in range(rng.integers(3, 8)):
            angle = rng.uniform(0, 2 * np.pi)
            longueur = rng.integers(T // 10, T // 4)
            x2 = int(np.clip(x + longueur * np.cos(angle), 0, T - 1))
            y2 = int(np.clip(y + longueur * np.sin(angle), 0, T - 1))
            cv2.line(m, (int(x), int(y)), (x2, y2), 1, int(rng.integers(T // 16, T // 8)))
            x, y = x2, y2
    return m.astype(np.float32)

GENERATEURS = {"carre": masque_carre, "irregulier": masque_irregulier, "central": masque_central}

def masque_aleatoire(T, rng, types=("carre", "irregulier", "central"), ratios=(0.1, 0.2, 0.4)):
    """Masque d'entraînement : forme et taille tirées au hasard (taille continue entre 5 et 45 %)."""
    t = types[rng.integers(len(types))]
    r = float(rng.uniform(0.05, 0.45))
    m = GENERATEURS[t](T, r, rng)
    if t == "central":  # on décale un peu le carré central pour varier l'entraînement
        m = np.roll(m, rng.integers(-T // 8, T // 8 + 1, size=2), axis=(0, 1))
    return m
