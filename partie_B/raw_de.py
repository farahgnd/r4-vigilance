"""Recalcul des caractéristiques DE (entropie différentielle) à partir de Raw_Data, SANS lissage.

Article §2.3.4 : passe-bande 1-75 Hz, 200 Hz, fenêtres de 8 s sans recouvrement (STFT),
DE par bande : 5 bandes (delta..gamma) et 25 bandes de 2 Hz (1-50 Hz).
Sous hypothèse gaussienne, DE = 1/2 log(2 pi e sigma^2) ; sigma^2 de la bande = puissance spectrale de la bande.
Résultat mis en cache dans results/raw_de/<exp>.npz : de2hz (17,885,25), de5 (17,885,5).
"""
import os

import numpy as np
import scipy.io as sio
from scipy.signal import butter, sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("SEED_VIG_DIR", os.path.join(HERE, "..", "SEED-VIG"))   # dossier des données, modifiable
CACHE = os.path.join(HERE, "results", "raw_de")
FS, WIN = 200, 1600
BANDS5 = [(1, 4), (4, 8), (8, 14), (14, 31), (31, 50)]
BANDS2 = [(f, f + 2) for f in range(1, 51, 2)]

#recalcuer la DE sans lissage pour la comparaison
def compute(exp):
    path = os.path.join(CACHE, exp.replace(".mat", ".npz"))
    if os.path.exists(path):
        z = np.load(path)
        return z["de2hz"], z["de5"]
    x = sio.loadmat(os.path.join(DATA, "Raw_Data", exp))["EEG"][0, 0]["data"]   # (N, 17)
    x = sosfiltfilt(butter(4, [1, 75], btype="band", fs=FS, output="sos"), x, axis=0)
    n = x.shape[0] // WIN
    seg = x[: n * WIN].reshape(n, WIN, -1)                                      # (885, 1600, 17)
    seg = seg * np.hanning(WIN)[None, :, None]
    P = np.abs(np.fft.rfft(seg, axis=1)) ** 2 / (WIN * FS)                      # (885, F, 17)
    f = np.fft.rfftfreq(WIN, 1 / FS)

    def de(bands):
        out = np.stack([P[:, (f >= lo) & (f < hi)].mean(1) for lo, hi in bands], axis=-1)  # (885,17,B)
        return (0.5 * np.log(2 * np.pi * np.e * out)).transpose(1, 0, 2)                     # (17,885,B)

    d2, d5 = de(BANDS2), de(BANDS5)
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(path, de2hz=d2, de5=d5)
    return d2, d5


if __name__ == "__main__":
    import glob
    from joblib import Parallel, delayed
    exps = sorted(os.path.basename(p) for p in glob.glob(os.path.join(DATA, "perclos_labels", "*.mat")))
    Parallel(n_jobs=8, verbose=5)(delayed(compute)(e) for e in exps)
