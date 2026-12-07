# %% imports
"""Спільні функції лабораторної 2: дані, навчання та інференс."""
from pathlib import Path
from copy import deepcopy
import json
import random
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from torch.utils.tensorboard import SummaryWriter

SEED = 42
RAW_FEATURES = ["season", "yr", "mnth", "hr", "holiday", "weekday",
                "workingday", "weathersit", "temp", "hum", "windspeed"]

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

# %% features
def make_features(frame):
    """Формули та категорії задані предметною областю, а не статистиками test."""
    d = frame.loc[:, RAW_FEATURES].copy()
    for col in RAW_FEATURES:
        d[col] = pd.to_numeric(d[col], errors="raise")
    if not np.isfinite(d.to_numpy(dtype=float)).all():
        raise ValueError("Вхід містить пропуски або нескінченні значення.")
    domains = {"season": range(1, 5), "yr": range(2), "mnth": range(1, 13),
               "hr": range(24), "holiday": range(2), "weekday": range(7),
               "workingday": range(2), "weathersit": range(1, 5)}
    for col, domain in domains.items():
        if not d[col].isin(domain).all():
            raise ValueError(f"Некоректна категорія {col}: {list(domain)}")
    for col in ["temp", "hum", "windspeed"]:
        if not d[col].between(0, 1).all():
            raise ValueError(f"{col} має бути в межах [0, 1].")
    x = d[["yr", "holiday", "workingday", "temp", "hum", "windspeed"]].astype(float)
    for col, period, offset in [("mnth", 12, 1), ("weekday", 7, 0)]:
        angle = 2 * np.pi * (d[col] - offset) / period
        x[f"{col}_sin"] = np.sin(angle)
        x[f"{col}_cos"] = np.cos(angle)
    # Окремі години відтворюють кілька піків попиту, а не штучну пряму 0..23.
    for col, categories in [("hr", range(24)), ("season", range(1, 5)),
                            ("weathersit", range(1, 5))]:
        for category in list(categories)[1:]:
            x[f"{col}_{category}"] = (d[col] == category).astype(float)
    return x

def prepare_tensors(train_df, val_df):
    scaler = StandardScaler()
    train_features = make_features(train_df)
    x_train = scaler.fit_transform(train_features).astype("float32")
    x_val = scaler.transform(make_features(val_df)).astype("float32")
    y_mean = float(train_df.cnt.mean())
    y_std = float(train_df.cnt.std(ddof=0))
    y_train = ((train_df.cnt.to_numpy() - y_mean) / y_std).astype("float32")
    y_val = ((val_df.cnt.to_numpy() - y_mean) / y_std).astype("float32")
    preprocessing = {
        "feature_names": list(train_features.columns), "raw_features": RAW_FEATURES,
        "x_mean": torch.tensor(scaler.mean_, dtype=torch.float32),
        "x_scale": torch.tensor(scaler.scale_, dtype=torch.float32),
        "y_mean": y_mean, "y_std": y_std,
    }
    tensors = tuple(torch.tensor(a) for a in (x_train, y_train[:, None], x_val, y_val[:, None]))
    return tensors, preprocessing, scaler

# %% model
def build_model(n_features, hidden=(), activation="ReLU"):
    layers = []
    previous = n_features
    for width in hidden:
        layers.extend([nn.Linear(previous, width), getattr(nn, activation)()])
        previous = width
    layers.append(nn.Linear(previous, 1))
    return nn.Sequential(*layers)

def metrics(y, prediction):
    mse = float(mean_squared_error(y, prediction))
    return {"MSE": mse, "RMSE": mse ** 0.5,
            "MAE": float(mean_absolute_error(y, prediction)),
            "R2": float(r2_score(y, prediction))}

def train_variant(config, tensors, preprocessing, root):
    """Вибір checkpoint лише за val; test не передається у функцію навчання."""
    set_seed()
    root = Path(root)
    name = config["name"]
    model = build_model(len(preprocessing["feature_names"]), config["hidden"], config["activation"])
    optimizer_class = {"Adam": torch.optim.Adam, "SGD": torch.optim.SGD}[config["optimizer"]]
    optimizer = optimizer_class(model.parameters(), lr=config["lr"])
    loss_fn = nn.MSELoss()
    x_train, y_train, x_val, y_val = tensors
    generator = torch.Generator().manual_seed(SEED)
    # Кожен запуск має свою папку; попередні логи при Run All зберігаються.
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1000000:06d}"
    run_dir = root / "runs" / name / stamp
    writer = SummaryWriter(str(run_dir))
    history = []
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    start = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator)
        for batch in order.split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_mse = loss_fn(model(x_train), y_train).item() * preprocessing["y_std"] ** 2
            val_mse = loss_fn(model(x_val), y_val).item() * preprocessing["y_std"] ** 2
        if not np.isfinite([train_mse, val_mse]).all():
            writer.close()
            raise RuntimeError(f"Навчання {name} розбіглося на епосі {epoch}.")
        history.append({"epoch": epoch, "train_MSE": train_mse, "val_MSE": val_mse})
        writer.add_scalar("MSE/train", train_mse, epoch)
        writer.add_scalar("MSE/val", val_mse, epoch)
        writer.add_scalar("RMSE/val", val_mse ** 0.5, epoch)
        if val_mse < best_loss:
            best_loss, best_epoch = val_mse, epoch
            best_state = deepcopy(model.state_dict())
    writer.add_text("configuration", json.dumps(config, ensure_ascii=False))
    writer.close()
    model.load_state_dict(best_state)
    model.eval()
    checkpoint = {"state_dict": best_state, "config": config, "preprocessing": preprocessing,
                  "best_epoch": best_epoch, "val_MSE": best_loss, "seed": SEED,
                  "target": "cnt", "dataset": "t22000t/bike-sharing-tabular"}
    (root / "models").mkdir(exist_ok=True, parents=True)
    torch.save(checkpoint, root / "models" / f"{name}.pt")
    history_df = pd.DataFrame(history)
    (root / "histories").mkdir(exist_ok=True)
    history_df.to_csv(root / "histories" / f"{name}.csv", index=False)
    result = {**config, "best_epoch": best_epoch, "val_MSE": best_loss,
              "parameters": sum(p.numel() for p in model.parameters()),
              "seconds": time.perf_counter() - start}
    print(f"{name}: val RMSE={best_loss ** .5:.3f}; checkpoint={best_epoch}/{config['epochs']}; "
          f"параметрів={result['parameters']}; {result['seconds']:.1f} с", flush=True)
    return model, history_df, result

# %% inference
def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = build_model(len(checkpoint["preprocessing"]["feature_names"]), config["hidden"], config["activation"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint

def predict_frame(model, preprocessing, raw):
    x = make_features(raw).loc[:, preprocessing["feature_names"]].to_numpy(dtype="float32")
    x_tensor = (torch.from_numpy(x) - preprocessing["x_mean"]) / preprocessing["x_scale"]
    with torch.no_grad():
        prediction = model(x_tensor).numpy().ravel()
    # Усі метрики обчислюємо за сирими прогнозами, без прихованого clipping.
    return prediction * preprocessing["y_std"] + preprocessing["y_mean"]
