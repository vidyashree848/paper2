#!/usr/bin/env python3
"""
Paper 2: federated intrusion detection with robust aggregation and label-flipping poisoning.
Runs on a normal Windows/Linux laptop (CPU only). Needs: numpy pandas scikit-learn torch.
No Flower, no liboqs required. If liboqs-python is installed (e.g. in WSL2) and you pass --sign,
every update is also signed with ML-DSA-44 and verified, and the time is recorded.

QUICK TEST (synthetic data, ~2-5 minutes):
    python fl_experiment.py

REAL DATA (CSV file of one dataset, e.g. Edge-IIoTset or CICIoMT2024):
    python fl_experiment.py --csv "C:\\data\\edge_iiot.csv" --label Attack_type --drop Attack_label
    python fl_experiment.py --csv "C:\\data\\edge_iiot.csv" --label Attack_type --drop Attack_label --full

IMPORTANT: results on --synthetic data only test that the pipeline works. Never put them in the paper.
Crypto does not change learning, so accuracy here is the same for B0/B1/B2/PQ; the crypto cost is
reported as bytes (from the standards) and, with --sign, as measured time.
"""
import argparse, hashlib, itertools, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

# ---- sizes fixed by the standards (bytes) ----
SIG_BYTES = {"none": 0, "ecdsa_p256": 64, "ml_dsa_44": 2420}
KEM_BYTES = {"none": (0, 0), "x25519": (32, 32), "hybrid_x25519mlkem768": (1216, 1120), "ml_kem_768": (1184, 1088)}

p = argparse.ArgumentParser()
p.add_argument("--csv", default=None, help="path to one dataset CSV; omit for synthetic test data")
p.add_argument("--label", default="Attack_type", help="label column name in the CSV")
p.add_argument("--drop", nargs="*", default=[], help="other label-like columns to drop (e.g. Attack_label)")
p.add_argument("--max_rows", type=int, default=120000, help="subsample to this many rows (8 GB RAM friendly)")
p.add_argument("--clients", type=int, default=10)
p.add_argument("--rounds", type=int, default=30)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--lr", type=float, default=0.02)
p.add_argument("--mu", type=float, default=0.01, help="FedProx proximal weight")
p.add_argument("--hidden", default="128,64", help="hidden layer sizes, e.g. 256,128")
p.add_argument("--momentum", type=float, default=0.9)
p.add_argument("--prep", choices=["quantile", "standard"], default="quantile", help="feature scaling; quantile handles heavy-tailed network features")
p.add_argument("--rules", nargs="*", default=["fedavg", "fedprox", "multikrum", "trimmed_mean"], help="also available: krum")
p.add_argument("--only_centralized", action="store_true", help="run only the centralized check (about 15 s) and stop")
p.add_argument("--centralized", action="store_true", help="also train one centralized model as an upper bound")
p.add_argument("--alphas", nargs="*", type=float, default=None, help="override Dirichlet alphas, e.g. --alphas 1.0")
p.add_argument("--fracs", nargs="*", type=float, default=None, help="override poisoned fractions, e.g. --fracs 0 0.1 0.2 0.3")
p.add_argument("--seeds", nargs="*", type=int, default=None, help="override seeds, e.g. --seeds 1 2 3")
p.add_argument("--full", action="store_true", help="full grid: alpha 1.0 and 0.1, attack 0/10/20/30%%, 3 seeds, 30 rounds")
p.add_argument("--sign", action="store_true", help="also sign+verify updates with ML-DSA-44 (needs liboqs-python)")
p.add_argument("--out", default="fl_results.csv")
args = p.parse_args()

torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))

if args.full:
    ALPHAS, FRACS, SEEDS, RULES = [1.0, 0.1], [0.0, 0.1, 0.2, 0.3], [1, 2, 3], args.rules
    args.rounds = max(args.rounds, 40)
else:
    ALPHAS, FRACS, SEEDS, RULES = [0.1], [0.0, 0.2], [1, 2], args.rules
if args.alphas is not None: ALPHAS = args.alphas
if args.fracs is not None: FRACS = args.fracs
if args.seeds is not None: SEEDS = args.seeds

# ------------------------------------------------------------------ data
def load_data():
    if args.csv is None:
        from sklearn.datasets import make_classification
        print("[data] No --csv given: using SYNTHETIC data (pipeline test only, not for the paper)")
        X, y = make_classification(n_samples=40000, n_features=40, n_informative=25, n_classes=6,
                                   n_clusters_per_class=2, class_sep=1.2, random_state=0)
        return X.astype(np.float32), y.astype(np.int64), [f"c{i}" for i in range(6)]
    print(f"[data] Reading {args.csv} (sampling up to {args.max_rows} rows)")
    chunks, total = [], 0
    for ch in pd.read_csv(args.csv, chunksize=200000, low_memory=False, skipinitialspace=True):
        ch.columns = [c.strip() for c in ch.columns]
        total += len(ch)
        chunks.append(ch.sample(frac=min(1.0, 3.0 * args.max_rows / max(total, 1)), random_state=0) if total > args.max_rows else ch)
        if sum(len(c) for c in chunks) > 4 * args.max_rows:
            break
    df = pd.concat(chunks, ignore_index=True)
    if len(df) > args.max_rows:
        # keep all rows of rare classes, subsample frequent ones
        parts = []
        per = max(args.max_rows // df[args.label].nunique(), 1)
        for _, g in df.groupby(args.label):
            parts.append(g if len(g) <= per else g.sample(per, random_state=0))
        df = pd.concat(parts, ignore_index=True)
    labels = df[args.label].astype(str)
    classes = sorted(labels.unique())
    y = labels.map({c: i for i, c in enumerate(classes)}).values.astype(np.int64)
    feats = df.drop(columns=[c for c in [args.label] + args.drop if c in df.columns])
    feats = prepare_features(feats)
    feats = feats.loc[:, feats.std() > 0]  # drop constant columns
    print(f"[data] rows={len(feats)} features={feats.shape[1]} classes={len(classes)}")
    print("[data] class counts:", dict(pd.Series(labels).value_counts()))
    return feats.values.astype(np.float32), y, classes


LEAKY = ("ip.", "ipv4", "time", "payload", "uri", "file_data", "qry.name", "referer", "mqtt.msg", "topic")

def prepare_features(f):
    """Keep numeric columns; recover numbers stored as text (e.g. ports); one-hot small categorical columns;
    drop identifiers (IP addresses, timestamps, payloads, URIs) that would let a model memorize the attacker."""
    keep, onehot, dropped = [], [], []
    for c in f.columns:
        col = f[c]
        if pd.api.types.is_numeric_dtype(col):
            keep.append(c); continue
        low = c.lower()
        if any(t in low for t in LEAKY):
            dropped.append(c); continue
        num = pd.to_numeric(col, errors="coerce")
        if num.notna().mean() > 0.9:
            f[c] = num; keep.append(c)
        elif col.nunique() <= 30:
            onehot.append(c)
        else:
            dropped.append(c)
    out = f[keep].replace([np.inf, -np.inf], np.nan)
    if onehot:
        out = pd.concat([out, pd.get_dummies(f[onehot].astype(str), dtype=np.float32)], axis=1)
    print(f"[data] text columns recovered as numeric/one-hot: {[c for c in f.columns if c not in keep and c not in dropped]}")
    print(f"[data] dropped identifier-like text columns: {dropped}")
    return out.fillna(0.0)

def dirichlet_split(y, n_clients, alpha, rng):
    idx = [[] for _ in range(n_clients)]
    for c in np.unique(y):
        ids = np.where(y == c)[0]; rng.shuffle(ids)
        props = rng.dirichlet([alpha] * n_clients)
        cuts = (np.cumsum(props) * len(ids)).astype(int)[:-1]
        for k, part in enumerate(np.split(ids, cuts)):
            idx[k] += part.tolist()
    return [np.array(i) for i in idx]

# ------------------------------------------------------------------ model
def make_model(d_in, n_cls):
    sizes = [d_in] + [int(h) for h in args.hidden.split(",")] + [n_cls]
    layers = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    return nn.Sequential(*layers)

def get_vec(m): return torch.nn.utils.parameters_to_vector(m.parameters()).detach().clone()
def set_vec(m, v): torch.nn.utils.vector_to_parameters(v.clone(), m.parameters())

def local_train(global_vec, X, y, d_in, n_cls, rule, g):
    m = make_model(d_in, n_cls); set_vec(m, global_vec)
    opt = torch.optim.SGD(m.parameters(), lr=args.lr, momentum=args.momentum)
    lossf = nn.CrossEntropyLoss()
    n = len(X)
    for _ in range(args.epochs):
        perm = torch.randperm(n, generator=g)
        for s in range(0, n, args.batch):
            b = perm[s:s + args.batch]
            opt.zero_grad()
            loss = lossf(m(X[b]), y[b])
            if rule == "fedprox":
                loss = loss + 0.5 * args.mu * ((get_vec_grad(m) - global_vec) ** 2).sum()
            loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
    return get_vec(m) - global_vec  # update delta

def get_vec_grad(m):  # parameter vector WITH autograd for the proximal term
    return torch.cat([q.reshape(-1) for q in m.parameters()])

# ------------------------------------------------------------------ aggregation
def aggregate(rule, deltas, weights, n_bad):
    D = torch.stack(deltas); K = D.shape[0]
    if rule in ("fedavg", "fedprox"):
        w = torch.tensor(weights, dtype=torch.float32); w = w / w.sum()
        return (D * w[:, None]).sum(0)
    if rule in ("krum", "multikrum"):
        f = n_bad
        k = max(K - f - 2, 1)
        dist = torch.cdist(D, D) ** 2
        scores = torch.stack([torch.sort(dist[i])[0][1:k + 1].sum() for i in range(K)])
        if rule == "krum":
            return D[int(torch.argmin(scores))]
        m = max(K - f, 1)  # Multi-Krum: average the m best-scoring updates
        keep = torch.argsort(scores)[:m]
        return D[keep].mean(0)
    if rule == "trimmed_mean":
        t = min(max(n_bad, 1), (K - 1) // 2)
        S, _ = torch.sort(D, dim=0)
        return S[t:K - t].mean(0)
    raise ValueError(rule)

# ------------------------------------------------------------------ one run
def run_once(Xtr, ytr, Xte, yte, n_cls, rule, alpha, frac, seed, sign_ctx):
    rng = np.random.default_rng(seed); g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    parts = dirichlet_split(ytr, args.clients, alpha, rng)
    n_bad = int(round(frac * args.clients))
    bad = set(rng.choice(args.clients, n_bad, replace=False).tolist()) if n_bad else set()
    d_in = Xtr.shape[1]
    model = make_model(d_in, n_cls); gvec = get_vec(model)
    client_data = []
    for k in range(args.clients):
        ids = parts[k]
        if len(ids) == 0:
            client_data.append(None); continue
        Xk, yk = Xtr[ids], ytr[ids].clone()
        if k in bad:
            yk = (yk + 1) % n_cls  # label-flipping attack
        client_data.append((Xk, yk))
    active = [k for k in range(args.clients) if client_data[k] is not None]
    sign_ms = verify_ms = 0.0
    for r in range(args.rounds):
        deltas, weights = [], []
        for k in active:
            Xk, yk = client_data[k]
            d = local_train(gvec, Xk, yk, d_in, n_cls, rule, g)
            if sign_ctx is not None:  # optional ML-DSA-44 sign + verify of H(update)
                h = hashlib.sha256(d.numpy().tobytes() + r.to_bytes(4, "big") + k.to_bytes(4, "big")).digest()
                t0 = time.perf_counter(); sg = sign_ctx["signer"].sign(h); sign_ms += (time.perf_counter() - t0) * 1000
                t0 = time.perf_counter(); ok = sign_ctx["verifier"].verify(h, sg, sign_ctx["pk"]); verify_ms += (time.perf_counter() - t0) * 1000
                assert ok
            deltas.append(d); weights.append(len(Xk))
        gvec = gvec + aggregate(rule, deltas, weights, min(n_bad, len(deltas) // 2 - 1) if rule != "fedavg" else 0)
    set_vec(model, gvec)
    with torch.no_grad():
        pred = model(Xte).argmax(1).numpy()
    acc = float((pred == yte.numpy()).mean()); f1 = float(f1_score(yte.numpy(), pred, average="macro"))
    n_params = sum(q.numel() for q in model.parameters())
    return acc, f1, n_params, sign_ms, verify_ms

# ------------------------------------------------------------------ main
def main():
    X, y, classes = load_data()
    n_cls = len(classes) if args.csv else int(y.max()) + 1
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    if args.prep == "quantile":
        from sklearn.preprocessing import QuantileTransformer
        qt = QuantileTransformer(n_quantiles=min(1000, len(Xtr)), output_distribution="normal", subsample=100000, random_state=0)
        Xtr, Xte = qt.fit_transform(Xtr), qt.transform(Xte)
        # columns that are mostly one repeated value land at the extreme quantile; re-center them
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr, Xte = np.clip((Xtr - mu) / sd, -5, 5).astype(np.float32), np.clip((Xte - mu) / sd, -5, 5).astype(np.float32)
    else:
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr, Xte = np.clip((Xtr - mu) / sd, -5, 5), np.clip((Xte - mu) / sd, -5, 5)
    print(f"[prep] train min={Xtr.min():.2f} max={Xtr.max():.2f} mean={Xtr.mean():.3f} NaN={int(np.isnan(Xtr).sum())} Inf={int(np.isinf(Xtr).sum())}")
    Xtr, Xte = torch.tensor(Xtr), torch.tensor(Xte)
    ytr, yte = torch.tensor(ytr), torch.tensor(yte)

    if args.centralized or args.only_centralized:
        torch.manual_seed(0)
        cm = make_model(Xtr.shape[1], n_cls); co = torch.optim.SGD(cm.parameters(), lr=args.lr, momentum=args.momentum)
        lf = nn.CrossEntropyLoss(); t0 = time.time()
        for ep in range(40):
            pm = torch.randperm(len(Xtr))
            for s_ in range(0, len(Xtr), 256):
                b_ = pm[s_:s_ + 256]; co.zero_grad(); ls_ = lf(cm(Xtr[b_]), ytr[b_]); ls_.backward()
                nn.utils.clip_grad_norm_(cm.parameters(), 5.0); co.step()
            if ep % 10 == 0 or ep == 39:
                print(f"   centralized epoch {ep:2d} last-batch loss={ls_.item():.4f}")
        with torch.no_grad():
            pr = cm(Xte).argmax(1).numpy()
        print(f"[centralized upper bound] acc={(pr == yte.numpy()).mean():.4f} macro-F1={f1_score(yte.numpy(), pr, average='macro'):.4f} ({time.time() - t0:.0f}s)")
        from sklearn.metrics import classification_report
        names = classes if args.csv else [str(i) for i in range(n_cls)]
        print(classification_report(yte.numpy(), pr, labels=list(range(n_cls)), target_names=[str(n) for n in names], digits=3, zero_division=0))

    if args.only_centralized:
        return
    sign_ctx = None
    if args.sign:
        try:
            import oqs
            name = "ML-DSA-44" if "ML-DSA-44" in oqs.get_enabled_sig_mechanisms() else "Dilithium2"
            signer, verifier = oqs.Signature(name), oqs.Signature(name)
            sign_ctx = {"signer": signer, "verifier": verifier, "pk": signer.generate_keypair()}
            print(f"[crypto] signing every update with {name}")
        except Exception as e:
            print("[crypto] --sign requested but liboqs-python not usable:", e, "-> continuing without signing")

    rows = []
    grid = list(itertools.product(ALPHAS, FRACS, RULES, SEEDS))
    t_start = time.time()
    for i, (alpha, frac, rule, seed) in enumerate(grid, 1):
        acc, f1, n_params, sms, vms = run_once(Xtr, ytr, Xte, yte, n_cls, rule, alpha, frac, seed, sign_ctx)
        upd = n_params * 4
        rows.append(dict(rule=rule, alpha=alpha, attack_frac=frac, seed=seed, acc=acc, macro_f1=f1,
                         n_params=n_params, update_bytes=upd,
                         sig_pct_ecdsa=100 * 64 / upd, sig_pct_mldsa44=100 * 2420 / upd,
                         sign_ms_total=sms, verify_ms_total=vms, rounds=args.rounds, clients=args.clients))
        print(f"[{i}/{len(grid)}] {rule:13s} alpha={alpha} attack={frac:.0%} seed={seed}  acc={acc:.4f} F1={f1:.4f}"
              f"  ({time.time() - t_start:.0f}s)")
    df = pd.DataFrame(rows); df.to_csv(args.out, index=False)

    print("\n=== SUMMARY: macro-F1 mean +- std over seeds ===")
    g = df.groupby(["alpha", "attack_frac", "rule"])["macro_f1"].agg(["mean", "std"]).round(4)
    print(g.to_string())
    n_params, upd = int(df.n_params.iloc[0]), int(df.update_bytes.iloc[0])
    print("\n=== BYTES (analytic, from the standards) ===")
    print(f"model parameters = {n_params}, update = {upd} bytes (float32)")
    for name, sb in SIG_BYTES.items():
        print(f"  signature {name:11s}: {sb:5d} B per update = {100 * sb / upd:.3f}% of the update")
    for name, (c, s) in KEM_BYTES.items():
        print(f"  key exchange {name:22s}: client->server {c:5d} B, server->client {s:5d} B (once per session)")
    if sign_ctx is not None:
        tot = len(df) * args.rounds * len(range(args.clients))
        print(f"\nmeasured ML-DSA-44 over all runs: sign {df.sign_ms_total.sum():.0f} ms, verify {df.verify_ms_total.sum():.0f} ms")
    print(f"\nSaved {args.out}. Copy this whole output and send it to Claude.")

if __name__ == "__main__":
    main()
