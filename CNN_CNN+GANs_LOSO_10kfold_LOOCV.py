# Approch
import os
import re
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.io import loadmat
from scipy.signal import butter, filtfilt, welch, hilbert

from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    roc_auc_score, roc_curve
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# CONFIG GERAL
# ============================================================

DATA_DIR = r"C:\Users\britm\OneDrive\Documentos\EEG_IA\EEG\EEG DATASET 2026"
CHANNEL_NAMES_MAT = os.path.join(DATA_DIR, "channelNames.mat")

FS = 200
N_CH = 20
N_SAMPLES = 1600

BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta":  (13, 30),
    "gamma": (30, 50)
}
BAND_LIST = list(BANDS.keys())

# Protocolos pedidos por você:
K_CNN = 28
K_GAN_102 = 102
K_GAN_499 = 499

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


seed_all(SEED)

# ============================================================
# 1) UTIL: LER ARQUIVOS E LABELS
# ============================================================

def list_subject_files(data_dir: str) -> List[str]:
    # pega NS_###.mat, AD1_###.mat, AD2_###.mat
    pats = (r"^NS_\d+\.mat$", r"^AD1_\d+\.mat$", r"^AD2_\d+\.mat$")
    files = []
    for fn in os.listdir(data_dir):
        if any(re.match(p, fn) for p in pats):
            files.append(os.path.join(data_dir, fn))
    files.sort()
    return files


def parse_group_and_id(filepath: str) -> Tuple[str, str]:
    fn = os.path.basename(filepath)
    # ex: AD1_005.mat -> group=AD1, id=005
    m = re.match(r"^(NS|AD1|AD2)_(\d+)\.mat$", fn)
    if not m:
        raise ValueError(f"Nome fora do padrão: {fn}")
    return m.group(1), m.group(2)


def load_channel_names(path_mat: str) -> List[str]:
    if not os.path.exists(path_mat):
        # fallback padrão 10-20 (ordem típica)
        return ['F7','T3','T5','Fp1','F3','C3','P3','O1',
                'F8','T4','T6','Fp2','F4','C4','P4','O2',
                'Fz','Cz','Pz','Oz']

    mat = loadmat(path_mat)
    # geralmente vem como cell array -> array de objetos
    # tenta achar a key mais provável:
    key = None
    for k in mat.keys():
        if "channel" in k.lower() and "name" in k.lower():
            key = k
            break
    if key is None:
        # pega a primeira que parece lista
        for k in mat.keys():
            if k.startswith("__"):
                continue
            key = k
            break

    arr = mat[key] #aqui
    print("channelNames.mat key:", key, "shape:", np.array(arr).shape, "dtype:", np.array(arr).dtype)
    names = []
    # arr pode vir (1,20) com dtype object
    arr = np.array(arr).squeeze()
    for x in arr:
        # muitos .mat guardam strings como: char arrays, cells, bytes, etc.
        if isinstance(x, np.ndarray):
            xs = x.squeeze()

            # caso 0-D: vira escalar (não iterável)
            if xs.ndim == 0:
                s = str(xs.item())

            # caso char array numérico (códigos ASCII)
            elif xs.dtype.kind in ("u", "i"):  # unsigned/int
                s = "".join(chr(int(c)) for c in xs.flatten())

            # caso já seja string/objeto dentro do array
            else:
                s = str(xs)

            s = s.replace(" ", "")
            names.append(s)

        else:
            names.append(str(x).strip())
    # limpa
    names = [n.replace("'", "").replace("[", "").replace("]", "").replace(" ", "") for n in names]
    return names[:N_CH]


CHAN_NAMES = load_channel_names(CHANNEL_NAMES_MAT)

def load_subject_data(filepath: str) -> np.ndarray:
    mat = loadmat(filepath)
    if "subj_data" not in mat:
        # tenta achar variável 3D
        for k in mat.keys():
            if k.startswith("__"):
                continue
            v = mat[k]
            if isinstance(v, np.ndarray) and v.ndim == 3:
                return v
        raise KeyError(f"Não encontrei 'subj_data' em {filepath}. Keys={list(mat.keys())}")

    x = mat["subj_data"]
    if x.shape[0] != N_CH or x.shape[1] != N_SAMPLES:
        raise ValueError(f"Shape inesperado em {filepath}: {x.shape}, esperado (20,1600,N)")
    return x.astype(np.float32)


# ============================================================
# 2) FEATURE EXTRACTION
#    - saída por época: (C*B, T) = (100, 1600)
#    - PSD usado para escolher/ordenar épocas quando N varia
# ============================================================

def bandpass_filter(sig: np.ndarray, fs: int, f_lo: float, f_hi: float, order: int = 4) -> np.ndarray:
    nyq = fs / 2.0
    lo = max(f_lo / nyq, 1e-6)
    hi = min(f_hi / nyq, 0.999999)
    b, a = butter(order, [lo, hi], btype="band")
    return filtfilt(b, a, sig, axis=-1)


def epoch_feature_timeband(epoch_2d: np.ndarray, fs: int) -> np.ndarray:
    """
    epoch_2d: (20,1600)
    retorna: (20*5,1600)
    Estratégia:
      - filtra cada banda
      - pega envelope via Hilbert (amplitude instantânea)
      - normaliza por canal/banda
    """
    feats = []
    for ch in range(epoch_2d.shape[0]):
        x = epoch_2d[ch]
        for bname in BAND_LIST:
            f_lo, f_hi = BANDS[bname]
            xf = bandpass_filter(x, fs, f_lo, f_hi)
            env = np.abs(hilbert(xf))  # mantém 1600 pontos
            # z-score leve pra ajudar CNN
            env = (env - env.mean()) / (env.std() + 1e-8)
            feats.append(env.astype(np.float32))
    return np.stack(feats, axis=0)  # (100,1600)


def epoch_psd_score(epoch_2d: np.ndarray, fs: int) -> float:
    """
    score simples por época pra 'rankear' épocas quando N varia.
    Aqui eu uso Welch e somo potência em alpha+beta (pode ajustar).
    """
    score = 0.0
    for ch in range(epoch_2d.shape[0]):
        f, pxx = welch(epoch_2d[ch], fs=fs, nperseg=256, noverlap=128)
        # integra alpha+beta
        def band_power(flo, fhi):
            idx = np.logical_and(f >= flo, f <= fhi)
            return float(np.trapz(pxx[idx], f[idx])) if idx.any() else 0.0

        score += band_power(8, 13) + band_power(13, 30)
    return score


def pick_k_epochs(subj_3d: np.ndarray, k: int, fs: int, mode: str = "psd_top") -> np.ndarray:
    """
    subj_3d: (20,1600,N)
    devolve (20,1600,k) com seleção:
      - psd_top: pega as k épocas com maior score (Welch)
      - random: sorteio reprodutível
      - first: primeiras k
    Se N < k: faz oversample com reposição.
    """
    N = subj_3d.shape[-1]
    if N == k:
        return subj_3d

    if N > k:
        if mode == "first":
            idx = np.arange(k)
        elif mode == "random":
            rng = np.random.default_rng(SEED)
            idx = rng.choice(N, size=k, replace=False)
        else:
            scores = np.array([epoch_psd_score(subj_3d[:, :, i], fs) for i in range(N)])
            idx = np.argsort(scores)[::-1][:k]
        return subj_3d[:, :, idx]

    # N < k -> oversample (com reposição)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(N, size=k, replace=True)
    return subj_3d[:, :, idx]


def build_epoch_dataset(
    files: List[str],
    pos_groups: List[str],
    neg_groups: List[str],
    k_epochs: int,
    fs: int,
    select_mode: str = "psd_top",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    dataset por época:
      X: (Ntotal_epochs, 1, 100, 1600)
      y: (Ntotal_epochs,)
      groups: (Ntotal_epochs,) -> subject_id (para LOSO)
    """
    X_list, y_list, g_list = [], [], []
    subj_names = []

    for fp in files:
        grp, sid = parse_group_and_id(fp)
        if grp not in (pos_groups + neg_groups):
            continue

        subj_names.append(f"{grp}_{sid}")
        subj = load_subject_data(fp)  # (20,1600,N)
        subj = pick_k_epochs(subj, k_epochs, fs, mode=select_mode)  # (20,1600,k)

        label = 1 if grp in pos_groups else 0

        for e in range(subj.shape[-1]):
            epoch = subj[:, :, e]  # (20,1600)
            feat = epoch_feature_timeband(epoch, fs)  # (100,1600)
            X_list.append(feat[None, :, :])  # (1,100,1600) canal-imagem = 1
            y_list.append(label)
            g_list.append(f"{grp}_{sid}")

    X = np.stack(X_list, axis=0).astype(np.float32)  # (N,1,100,1600)
    y = np.array(y_list, dtype=np.int64)
    groups = np.array(g_list)
    return X, y, groups, subj_names


# ============================================================
# 3) MODELOS: CNN e GAN (simples e robusto)
# ============================================================

class EEG_CNN(nn.Module):
    """
    CNN 2D:
      entrada: (B,1,100,1600)
    """
    def __init__(self, dropout: float = 0.2):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(5, 31), stride=(1, 2), padding=(2, 15)),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=(5, 31), stride=(2, 2), padding=(2, 15)),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(3, 15), stride=(2, 2), padding=(1, 7)),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
        )

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.gap(x).squeeze(-1).squeeze(-1)
        logits = self.fc(x)
        return logits


# --- GAN em "feature-space" (mais estável): gera vetores compactos e reconstrói com decoder simples
# Para manter script prático, eu faço:
#   1) compressão do epoch-feature (100x1600) -> embedding (dim=256) via encoder (pequeno)
#   2) GAN gera embeddings sintéticos
#   3) classificador usa embedding (MLP) OU reconstrói? (aqui: classifica no embedding)
#
# Isso atende "GAN dentro do fold" e evita DCGAN instável em 100x1600.

class Encoder(nn.Module):
    def __init__(self, emb_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, (5, 31), stride=(1, 2), padding=(2, 15)),
            nn.LeakyReLU(),
            nn.Conv2d(16, 32, (5, 31), stride=(2, 2), padding=(2, 15)),
            nn.LeakyReLU(),
            nn.Conv2d(32, 64, (3, 15), stride=(2, 2), padding=(1, 7)),
            nn.LeakyReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(64, emb_dim)

    def forward(self, x):
        z = self.net(x).squeeze(-1).squeeze(-1)
        return self.fc(z)


class EmbClassifier(nn.Module):
    def __init__(self, emb_dim=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2)
        )

    def forward(self, z):
        return self.net(z)


class MLP_Generator(nn.Module):
    def __init__(self, z_dim=128, emb_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, emb_dim),
        )

    def forward(self, z):
        return self.net(z)


class MLP_Discriminator(nn.Module):
    def __init__(self, emb_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x)


def train_cnn_epochlevel(Xtr, ytr, Xva, yva, lr=3e-4, wd=3e-3, epochs=15, batch=32):
    model = EEG_CNN(dropout=0.25).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    crit = nn.CrossEntropyLoss()

    tr_ds = TensorDataset(torch.tensor(Xtr), torch.tensor(ytr))
    va_ds = TensorDataset(torch.tensor(Xva), torch.tensor(yva))
    tr_dl = DataLoader(tr_ds, batch_size=batch, shuffle=True, drop_last=False)
    va_dl = DataLoader(va_ds, batch_size=batch, shuffle=False)

    best = {"f1": -1, "state": None}

    for ep in range(1, epochs + 1):
        print(f"   Epoch {ep}/{epochs}")
        model.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()

        # valida
        model.eval()
        ys, ps, pr = [], [], []
        with torch.no_grad():
            for xb, yb in va_dl:
                xb = xb.to(DEVICE)
                logits = model(xb)
                prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                pred = np.argmax(logits.cpu().numpy(), axis=1)
                ys.append(yb.numpy())
                ps.append(pred)
                pr.append(prob)
        y_true = np.concatenate(ys)
        y_pred = np.concatenate(ps)
        y_prob = np.concatenate(pr)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        if f1 > best["f1"]:
            best["f1"] = f1
            best["state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return model


def gan_augment_embeddings_per_class(
    encoder: Encoder,
    Xtr: np.ndarray, ytr: np.ndarray,
    target_per_class: int,
    z_dim: int = 128,
    gan_steps: int = 1200,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Treina um GAN por classe no embedding do encoder e gera até atingir target_per_class.
    Retorna embeddings sintéticos + labels correspondentes.
    """
    encoder.eval()
    with torch.no_grad():
        Z = encoder(torch.tensor(Xtr).to(DEVICE)).cpu().numpy()  # (N,emb)

    emb_dim = Z.shape[1]
    gen = MLP_Generator(z_dim=z_dim, emb_dim=emb_dim).to(DEVICE)
    dis = MLP_Discriminator(emb_dim=emb_dim).to(DEVICE)
    optG = torch.optim.Adam(gen.parameters(), lr=2e-4, betas=(0.5, 0.9))
    optD = torch.optim.Adam(dis.parameters(), lr=2e-4, betas=(0.5, 0.9))

    syn_embs, syn_labels = [], []

    for cls in [0, 1]:
        Zc = Z[ytr == cls]
        n_real = len(Zc)
        if n_real == 0:
            continue

        need = max(0, target_per_class - n_real)
        if need == 0:
            continue

        Zc_t = torch.tensor(Zc, dtype=torch.float32).to(DEVICE)

        # treino GAN só com essa classe (discrimina real vs fake)
        for step in range(gan_steps):
            # ----- D -----
            dis.train()
            gen.train()
            idx = torch.randint(0, n_real, (min(batch_size, n_real),), device=DEVICE)
            real = Zc_t[idx]
            z = torch.randn(real.shape[0], z_dim, device=DEVICE)
            fake = gen(z).detach()

            d_real = dis(real).mean()
            d_fake = dis(fake).mean()
            # hinge loss (mais estável)
            lossD = F.relu(1.0 - d_real) + F.relu(1.0 + d_fake)

            optD.zero_grad()
            lossD.backward()
            optD.step()

            # ----- G -----
            z = torch.randn(min(batch_size, n_real), z_dim, device=DEVICE)
            fake = gen(z)
            d_fake2 = dis(fake).mean()
            lossG = -d_fake2

            optG.zero_grad()
            lossG.backward()
            optG.step()

        # gera o necessário
        gen.eval()
        with torch.no_grad():
            out = []
            while len(out) < need:
                z = torch.randn(256, z_dim, device=DEVICE)
                fake = gen(z).cpu().numpy()
                out.append(fake)
            out = np.concatenate(out, axis=0)[:need]
        syn_embs.append(out)
        syn_labels.append(np.full((need,), cls, dtype=np.int64))

    if len(syn_embs) == 0:
        return np.zeros((0, Z.shape[1]), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    syn_embs = np.concatenate(syn_embs, axis=0).astype(np.float32)
    syn_labels = np.concatenate(syn_labels, axis=0)
    return syn_embs, syn_labels


def train_cnn_plus_gan(
    Xtr, ytr, Xva, yva,
    target_balance: str = "max",   # "max" -> balanceia para a classe maior
    emb_dim: int = 256,
    epochs_cls: int = 20,
):
    """
    CNN+GANs:
      1) Treina encoder (como parte de um classificador no embedding)
      2) Dentro do fold: GAN por classe (embedding) para balancear
      3) Treina classificador no embedding com real + sintético
    """
    encoder = Encoder(emb_dim=emb_dim).to(DEVICE)
    clf = EmbClassifier(emb_dim=emb_dim, dropout=0.25).to(DEVICE)

    opt = torch.optim.Adam(list(encoder.parameters()) + list(clf.parameters()), lr=3e-4, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss()

    tr_ds = TensorDataset(torch.tensor(Xtr), torch.tensor(ytr))
    va_ds = TensorDataset(torch.tensor(Xva), torch.tensor(yva))
    tr_dl = DataLoader(tr_ds, batch_size=48, shuffle=True, drop_last=False)
    va_dl = DataLoader(va_ds, batch_size=64, shuffle=False)

    # 1) pré-treino encoder+clf só com real
    best = {"f1": -1, "enc": None, "clf": None}
    for ep in range(1, 9):
        encoder.train(); clf.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            z = encoder(xb)
            logits = clf(z)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()

        # valida
        encoder.eval(); clf.eval()
        ys, ps, pr = [], [], []
        with torch.no_grad():
            for xb, yb in va_dl:
                xb = xb.to(DEVICE)
                z = encoder(xb)
                logits = clf(z)
                prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                pred = np.argmax(logits.cpu().numpy(), axis=1)
                ys.append(yb.numpy()); ps.append(pred); pr.append(prob)
        y_true = np.concatenate(ys)
        y_pred = np.concatenate(ps)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best["f1"]:
            best["f1"] = f1
            best["enc"] = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
            best["clf"] = {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}

    if best["enc"] is not None:
        encoder.load_state_dict(best["enc"])
        clf.load_state_dict(best["clf"])

    # 2) GAN augmentation no embedding (por classe)
    # define alvo por classe
    n0 = int((ytr == 0).sum())
    n1 = int((ytr == 1).sum())
    if target_balance == "max":
        target = max(n0, n1)
    else:
        target = int((n0 + n1) / 2)

    syn_emb, syn_y = gan_augment_embeddings_per_class(
        encoder=encoder,
        Xtr=Xtr, ytr=ytr,
        target_per_class=target,
        gan_steps=1000
    )

    # 3) Treina classificador final em embedding com real + sintético
    encoder.eval()
    with torch.no_grad():
        emb_real = encoder(torch.tensor(Xtr).to(DEVICE)).cpu().numpy().astype(np.float32)

    emb_all = emb_real
    y_all = ytr
    if len(syn_y) > 0:
        emb_all = np.concatenate([emb_real, syn_emb], axis=0)
        y_all = np.concatenate([ytr, syn_y], axis=0)

    # classificador final
    final = EmbClassifier(emb_dim=emb_dim, dropout=0.25).to(DEVICE)
    optF = torch.optim.Adam(final.parameters(), lr=3e-4, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss()

    ds = TensorDataset(torch.tensor(emb_all), torch.tensor(y_all))
    dl = DataLoader(ds, batch_size=64, shuffle=True)

    va_ds2 = TensorDataset(torch.tensor(Xva), torch.tensor(yva))
    va_dl2 = DataLoader(va_ds2, batch_size=64, shuffle=False)

    best2 = {"f1": -1, "state": None}
    for ep in range(1, epochs_cls + 1):
        final.train()
        for zb, yb in dl:
            zb, yb = zb.to(DEVICE), yb.to(DEVICE)
            optF.zero_grad()
            logits = final(zb)
            loss = crit(logits, yb)
            loss.backward()
            optF.step()

        # valida em embedding (encoder fixo)
        encoder.eval(); final.eval()
        ys, ps, pr = [], [], []
        with torch.no_grad():
            for xb, yb in va_dl2:
                xb = xb.to(DEVICE)
                z = encoder(xb)
                logits = final(z)
                prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                pred = np.argmax(logits.cpu().numpy(), axis=1)
                ys.append(yb.numpy()); ps.append(pred); pr.append(prob)
        y_true = np.concatenate(ys)
        y_pred = np.concatenate(ps)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best2["f1"]:
            best2["f1"] = f1
            best2["state"] = {k: v.detach().cpu().clone() for k, v in final.state_dict().items()}

    if best2["state"] is not None:
        final.load_state_dict(best2["state"])

    return encoder, final


# ============================================================
# 4) MÉTRICAS + PLOTS (CM% publicável, boxplot, etc.)
# ============================================================

def compute_metrics(y_true, y_pred, y_prob) -> Dict[str, float]:
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    # sensibilidade = recall da classe 1
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sens = tp / (tp + fn + 1e-12)
    spec = tn / (tn + fp + 1e-12)
    # auc (se possível)
    auc = np.nan
    try:
        if len(np.unique(y_true)) == 2:
            auc = roc_auc_score(y_true, y_prob)
    except Exception:
        pass
    return {"acc": acc, "f1": f1, "sens": sens, "spec": spec, "auc": auc}


def plot_confusion_percent(cm: np.ndarray, labels: List[str], title: str, out_png: str):
    cm = cm.astype(np.float64)
    cm_perc = cm / (cm.sum(axis=1, keepdims=True) + 1e-12) * 100.0

    plt.figure(figsize=(5.2, 4.4))
    plt.imshow(cm_perc, cmap="Blues")
    plt.title(title)
    plt.xticks([0, 1], labels)
    plt.yticks([0, 1], labels)
    plt.xlabel("Predito")
    plt.ylabel("Real")

    for i in range(2):
        for j in range(2):
            plt.text(j, i, f"{cm_perc[i, j]:.1f}%", ha="center", va="center")

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


def boxplot_metrics(df: pd.DataFrame, metric: str, title: str, out_png: str):
    plt.figure(figsize=(6.5, 4.2))
    df.boxplot(column=metric, by="model", grid=False)
    plt.title(title)
    plt.suptitle("")
    plt.ylabel(metric)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


def plot_model_comparison(summary_df: pd.DataFrame, out_png: str):
    """
    summary_df: linhas com (task, cv, model, metric_mean)
    """
    plt.figure(figsize=(8.5, 4.6))
    # agrega por modelo
    agg = summary_df.groupby(["model"])["acc_mean"].mean().reset_index()
    plt.bar(agg["model"], agg["acc_mean"])
    plt.ylabel("Acurácia média")
    plt.title("Comparação geral: CNN vs CNN+GANs (acc média)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


# ============================================================
# 5) SALIÊNCIA POR CANAL + “CÉREBRO”
# ============================================================

def channel_importance_saliency_cnn(model: EEG_CNN, X: np.ndarray, n_batches: int = 6) -> np.ndarray:
    """
    Faz uma saliência simples (gradiente do logit classe 1 wrt input),
    e agrega por canal original (20) somando as 5 bandas.
    Retorna vetor (20,) de importância relativa.
    """
    model.eval()
    imp = np.zeros((N_CH,), dtype=np.float64)

    dl = DataLoader(TensorDataset(torch.tensor(X)), batch_size=16, shuffle=True)
    count = 0
    for (xb,) in dl:
        xb = xb.to(DEVICE)
        xb.requires_grad_(True)
        logits = model(xb)
        score = logits[:, 1].mean()
        model.zero_grad()
        score.backward()

        grad = xb.grad.detach().abs().cpu().numpy()  # (B,1,100,1600)
        grad = grad[:, 0]  # (B,100,1600)

        # soma em tempo -> (B,100)
        g = grad.sum(axis=-1)

        # mapa 100 = 20*5 (ordem: ch0 band0..4, ch1 band0..4,...)
        g = g.reshape(g.shape[0], N_CH, len(BAND_LIST)).sum(axis=-1)  # (B,20)
        imp += g.mean(axis=0)

        count += 1
        if count >= n_batches:
            break

    imp = imp / (imp.max() + 1e-12)
    return imp.astype(np.float32)


def plot_head_topography_simple(chan_names: List[str], values: np.ndarray, title: str, out_png: str):
    """
    “Cérebro” simples: usa posições aproximadas 10-20 (2D).
    Se você instalar MNE, dá pra fazer topomap perfeito.
    """
    # coordenadas 2D aproximadas (só pra figura publicável rápida)
    pos = {
        "Fp1": (-0.3, 0.9), "Fp2": (0.3, 0.9),
        "F7": (-0.8, 0.5),  "F8": (0.8, 0.5),
        "F3": (-0.3, 0.55), "F4": (0.3, 0.55),
        "Fz": (0.0, 0.6),
        "T3": (-0.95, 0.0), "T4": (0.95, 0.0),
        "C3": (-0.35, 0.1), "C4": (0.35, 0.1),
        "Cz": (0.0, 0.15),
        "T5": (-0.8, -0.4), "T6": (0.8, -0.4),
        "P3": (-0.3, -0.25), "P4": (0.3, -0.25),
        "Pz": (0.0, -0.3),
        "O1": (-0.3, -0.75), "O2": (0.3, -0.75),
        "Oz": (0.0, -0.8),
    }

    xs, ys, cs = [], [], []
    for i, ch in enumerate(chan_names):
        if ch in pos:
            xs.append(pos[ch][0]); ys.append(pos[ch][1]); cs.append(values[i])

    plt.figure(figsize=(5.2, 5.2))
    # “cabeça”
    circle = plt.Circle((0, 0), 1.0, fill=False)
    plt.gca().add_patch(circle)

    sc = plt.scatter(xs, ys, c=cs, s=220, cmap="viridis", edgecolors="k")
    for x, y, name in zip(xs, ys, [c for c in chan_names if c in pos]):
        plt.text(x, y, name, ha="center", va="center", fontsize=8, color="white")
    plt.colorbar(sc, fraction=0.046, pad=0.04)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


# ============================================================
# 6) EXPERIMENTOS (LOSO / 10fold / LOOCV)
# ============================================================

@dataclass
class TaskConfig:
    name: str
    pos_groups: List[str]
    neg_groups: List[str]


TASKS = [
    TaskConfig("AD1_vs_NS", ["AD1"], ["NS"]),
    TaskConfig("AD2_vs_NS", ["AD2"], ["NS"]),
    TaskConfig("AD1_vs_AD2", ["AD1"], ["AD2"]),
    TaskConfig("AD_all_vs_NS", ["AD1", "AD2"], ["NS"]),
]


def run_cv_epochlevel(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray,
    task_name: str,
    cv_name: str,
    splitter,
    model_kind: str,   # "CNN" ou "CNN+GAN"
    out_dir: str,
) -> Tuple[pd.DataFrame, Dict[str, float], np.ndarray]:
    """
    Treina e avalia por fold.
    Retorna:
      df_folds: métricas por fold
      summary: médias
      cm_total: matriz confusão total (somada)
    """
    rows = []
    y_all_true, y_all_pred, y_all_prob = [], [], []
    cm_total = np.zeros((2, 2), dtype=np.int64)

    fold_idx = 0
    for tr_idx, te_idx in splitter.split(X, y, groups):
        fold_idx += 1
        print(f"\nTask: {task_name} | CV: {cv_name} | Model: {model_kind} | Fold: {fold_idx}")
        Xtr, ytr, gtr = X[tr_idx], y[tr_idx], groups[tr_idx]
        Xte, yte, gte = X[te_idx], y[te_idx], groups[te_idx]

        # cria um pequeno val split dentro do treino (por sujeito) só pra early/best
        # pega 10% dos sujeitos do treino
        uniq = np.unique(gtr)
        rng = np.random.default_rng(SEED + fold_idx)
        rng.shuffle(uniq)
        n_val = max(1, int(0.10 * len(uniq)))
        val_subj = set(uniq[:n_val])

        va_mask = np.array([g in val_subj for g in gtr])
        Xva, yva = Xtr[va_mask], ytr[va_mask]
        Xtr2, ytr2 = Xtr[~va_mask], ytr[~va_mask]

        # ---- TREINO ----
        if model_kind == "CNN":
            model = train_cnn_epochlevel(Xtr2, ytr2, Xva, yva, epochs=28)
            model.eval()
            with torch.no_grad():
                logits = model(torch.tensor(Xte).to(DEVICE))
                prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                pred = np.argmax(logits.cpu().numpy(), axis=1)

        else:
            enc, clf = train_cnn_plus_gan(Xtr2, ytr2, Xva, yva, emb_dim=256, epochs_cls=18)
            enc.eval(); clf.eval()
            with torch.no_grad():
                z = enc(torch.tensor(Xte).to(DEVICE))
                logits = clf(z)
                prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                pred = np.argmax(logits.cpu().numpy(), axis=1)

        met = compute_metrics(yte, pred, prob)
        print("ACC:", round(met["acc"], 4),
              "F1:", round(met["f1"], 4),
              "SENS:", round(met["sens"], 4),
              "SPEC:", round(met["spec"], 4))
        rows.append({
            "task": task_name, "cv": cv_name, "model": model_kind, "fold": fold_idx,
            **met
        })

        cm = confusion_matrix(yte, pred, labels=[0, 1])
        cm_total += cm

        y_all_true.append(yte)
        y_all_pred.append(pred)
        y_all_prob.append(prob)

    df = pd.DataFrame(rows)

    # métricas globais (concatenando tudo)
    yT = np.concatenate(y_all_true)
    yP = np.concatenate(y_all_pred)
    yR = np.concatenate(y_all_prob)
    glob = compute_metrics(yT, yP, yR)

    summary = {
        "task": task_name, "cv": cv_name, "model": model_kind,
        "acc_mean": float(df["acc"].mean()),
        "f1_mean": float(df["f1"].mean()),
        "sens_mean": float(df["sens"].mean()),
        "spec_mean": float(df["spec"].mean()),
        "auc_mean": float(df["auc"].mean(skipna=True)),
        "acc_global": float(glob["acc"]),
        "f1_global": float(glob["f1"]),
        "sens_global": float(glob["sens"]),
        "spec_global": float(glob["spec"]),
        "auc_global": float(glob["auc"]) if not np.isnan(glob["auc"]) else np.nan,
    }

    # CM% “publicável”
    cm_png = os.path.join(out_dir, f"CMperc_{task_name}_{cv_name}_{model_kind}.png")
    plot_confusion_percent(cm_total, labels=["0", "1"], title=f"{task_name} | {cv_name} | {model_kind}", out_png=cm_png)

    return df, summary, cm_total


def run_all():
    os.makedirs("outputs", exist_ok=True)

    files = list_subject_files(DATA_DIR)
    if len(files) == 0:
        raise RuntimeError(f"Nenhum .mat encontrado em {DATA_DIR}. Verifique o caminho.")

    all_fold_rows = []
    summary_rows = []

    # --------------------------
    #  A) CNN puro (K=28)
    # --------------------------
    for task in TASKS:
        X, y, groups, _ = build_epoch_dataset(
            files=files,
            pos_groups=task.pos_groups,
            neg_groups=task.neg_groups,
            k_epochs=K_CNN,
            fs=FS,
            select_mode="random",
        )

        # LOSO
        logo = LeaveOneGroupOut()
        df_f, summ, cm = run_cv_epochlevel(
            X, y, groups,
            task_name=task.name,
            cv_name="LOSO",
            splitter=logo,
            model_kind="CNN",
            out_dir="outputs"
        )
        all_fold_rows.append(df_f); summary_rows.append(summ)

        # 10-fold (por sujeito)
        gkf = GroupKFold(n_splits=10)
        df_f, summ, cm = run_cv_epochlevel(
            X, y, groups,
            task_name=task.name,
            cv_name="10fold",
            splitter=gkf,
            model_kind="CNN",
            out_dir="outputs"
        )
        all_fold_rows.append(df_f); summary_rows.append(summ)

        # LOOCV (report separado; na prática é o mesmo que LOSO por sujeito)
        df_f, summ, cm = run_cv_epochlevel(
            X, y, groups,
            task_name=task.name,
            cv_name="LOOCV",
            splitter=logo,
            model_kind="CNN",
            out_dir="outputs"
        )
        all_fold_rows.append(df_f); summary_rows.append(summ)

        # Saliência por canal + “cérebro” (usa o modelo do último fold LOSO? aqui faço um rápido:
        # treina em tudo e plota importância)
        model = train_cnn_epochlevel(X, y, X[:64], y[:64], epochs=102)
        imp = channel_importance_saliency_cnn(model, X, n_batches=6)
        plot_head_topography_simple(
            CHAN_NAMES, imp,
            title=f"Importância por canal (saliência) - {task.name} (CNN)",
            out_png=os.path.join("outputs", f"Topography_{task.name}_CNN.png")
        )

    # --------------------------
    #  B) CNN + GANs (K=102 e K=499)
    # --------------------------
    for k_epochs, tag in [(K_GAN_102, "GAN102"), (K_GAN_499, "GAN499")]:
        for task in TASKS:
            X, y, groups, _ = build_epoch_dataset(
                files=files,
                pos_groups=task.pos_groups,
                neg_groups=task.neg_groups,
                k_epochs=k_epochs,
                fs=FS,
                select_mode="psd_top",
            )

            logo = LeaveOneGroupOut()
            df_f, summ, cm = run_cv_epochlevel(
                X, y, groups,
                task_name=task.name,
                cv_name=f"LOSO_{tag}",
                splitter=logo,
                model_kind="CNN+GAN",
                out_dir="outputs"
            )
            all_fold_rows.append(df_f); summary_rows.append(summ)

            gkf = GroupKFold(n_splits=10)
            df_f, summ, cm = run_cv_epochlevel(
                X, y, groups,
                task_name=task.name,
                cv_name=f"10fold_{tag}",
                splitter=gkf,
                model_kind="CNN+GAN",
                out_dir="outputs"
            )
            all_fold_rows.append(df_f); summary_rows.append(summ)

            df_f, summ, cm = run_cv_epochlevel(
                X, y, groups,
                task_name=task.name,
                cv_name=f"LOOCV_{tag}",
                splitter=logo,
                model_kind="CNN+GAN",
                out_dir="outputs"
            )
            all_fold_rows.append(df_f); summary_rows.append(summ)

    # --------------------------
    #  C) EXPORTA EXCEL + PLOTS GERAIS
    # --------------------------
    df_all = pd.concat(all_fold_rows, ignore_index=True)
    df_sum = pd.DataFrame(summary_rows)

    out_xlsx = os.path.join("outputs", "Resultados_CNN_vs_CNN_GANs.xlsx")
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df_all.to_excel(writer, sheet_name="folds", index=False)
        df_sum.to_excel(writer, sheet_name="summary", index=False)

    # boxplot (acc e f1) para “publicação”
    # (agrega tudo, mas você pode filtrar por task/cv)
    boxplot_metrics(df_all, "acc", "Boxplot ACC (todos)", os.path.join("outputs", "Boxplot_ACC.png"))
    boxplot_metrics(df_all, "f1", "Boxplot F1 (todos)", os.path.join("outputs", "Boxplot_F1.png"))

    # comparação CNN vs CNN+GAN
    plot_model_comparison(df_sum, os.path.join("outputs", "Comparacao_CNN_vs_CNN_GAN.png"))

    print(r"\n Finalizado!")
    print(f" Excel: {out_xlsx}")
    print(" Figuras em: ./outputs/")


if __name__ == "__main__":
    run_all()