"""Five-state grouped training from frozen masks, folds and controls."""

from pathlib import Path
import argparse, datetime, hashlib, json, math, sys, time, zipfile, shutil
import torch
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lpbf_networks import build_model


def _reload(path, map_location):
    # The trainer reads only checkpoints it created in a fresh working directory.
    import inspect

    kwargs = (
        {"weights_only": False}
        if "weights_only" in inspect.signature(torch.load).parameters
        else {}
    )
    return torch.load(path, map_location=map_location, **kwargs)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def save(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2), encoding="utf8")


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def hbytes(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_torch(p, v):
    p = Path(p)
    torch.save(v, p.with_suffix(".tmp"))
    p.with_suffix(".tmp").replace(p)


def group_split(rows, groups, y, seed):
    # Uses development groups only. Reject empty-class partitions, not low scores.
    for i, (a, b) in enumerate(
        GroupShuffleSplit(n_splits=200, test_size=0.2, random_state=seed).split(
            rows, groups=groups[rows]
        )
    ):
        a, b = rows[a], rows[b]
        if set(y[a]) == set(y[rows]) == set(y[b]):
            return a, b, i
    raise ValueError("cannot_form_class_complete_group_split")


def standard(values, rows):
    m = values[rows].mean(0)
    s = np.maximum(values[rows].std(0), 1e-6)
    return ((values - m) / s).astype("float32"), m, s


def balanced_order(rows, y, groups, rng):
    classes = np.unique(y[rows])
    lookup = {
        c: {
            g: rows[(y[rows] == c) & (groups[rows] == g)]
            for g in np.unique(groups[rows][y[rows] == c])
        }
        for c in classes
    }
    out = []
    for _ in rows:
        c = int(rng.choice(classes))
        g = rng.choice(list(lookup[c]))
        out.append(int(rng.choice(lookup[c][g])))
    return np.array(out, dtype=int)


def predict(model, kind, images, controls, extra, rows, bs, device):
    model.eval()
    out = []
    with torch.inference_mode():
        for pos in range(0, len(rows), bs):
            ids = rows[pos : pos + bs]
            x = torch.tensor(np.asarray(images[ids]), device=device, dtype=torch.float32) * 2 - 1
            c = torch.tensor(controls[ids], device=device)
            e = torch.tensor(extra[ids], device=device)
            y = (
                model(x, c)
                if kind == "physics"
                else model(x, c, physics_pred=e)["ratio_bin_logits"]
            )
            out.append(y.float().cpu().numpy())
    return np.concatenate(out)


def fit(root, arm, seed, name, kind, train, val, pred, rawextra, device):
    p = read(root / "PROTOCOL.json")
    a = np.load(root / "arrays.npz")
    images = np.load(root / "images.npy", mmap_mode="r")
    g = a["groups"]
    assert (
        not set(g[train]) & set(g[val])
        and not set(g[train]) & set(g[pred])
        and not set(g[val]) & set(g[pred])
    )
    folder = root / arm / str(seed) / name
    folder.mkdir(parents=True, exist_ok=True)
    signature = hbytes(
        dict(
            protocol=sha(root / "PROTOCOL.json"),
            data=sha(root / "arrays.npz"),
            arm=arm,
            seed=seed,
            name=name,
            train=train.tolist(),
            val=val.tolist(),
            pred=pred.tolist(),
        )
    )
    if (folder / "DONE.json").exists():
        d = read(folder / "DONE.json")
        assert d["signature"] == signature and sha(folder / "best.pt") == d["best_sha256"]
        return np.load(folder / "predictions.npz")["prediction"]
    controls, cm, cs = standard(a["controls"], train)
    target, tm, ts = standard(a["reference" if arm == "reference" else "agent"], train)
    extra, em, es = standard(rawextra, train)
    y = a["y"]
    counts = np.bincount(y[train], minlength=5)
    assert min(counts) > 0
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    model = build_model(p["compiled"], kind).to(device)
    opt = torch.optim.AdamW(
        [v for v in model.parameters() if v.requires_grad],
        lr=p["learning_rate"],
        weight_decay=p["weight_decay"],
    )
    maxep = p["physics_max_epochs" if kind == "physics" else "task_max_epochs"]
    min_ep = p["min_physics_epochs" if kind == "physics" else "min_task_epochs"]
    bs = p["batch_size"]
    best = float("inf") if kind == "physics" else -1.0
    bad = 0
    start = 0
    history = []
    bestepoch = None
    meta = dict(
        signature=signature,
        kind=kind,
        arm=arm,
        seed=seed,
        control_mean=cm.tolist(),
        control_std=cs.tolist(),
        target_mean=tm.tolist(),
        target_std=ts.tolist(),
        extra_mean=em.tolist(),
        extra_std=es.tolist(),
        train_groups=sorted(set(g[train])),
        selection_groups=sorted(set(g[val])),
        prediction_groups=sorted(set(g[pred])),
        selection_uses_evaluation=False,
    )
    if (folder / "last.pt").exists():
        ck = _reload(folder / "last.pt", map_location=device)
        assert ck["signature"] == signature
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start = ck["epoch"]
        best = ck["best"]
        bad = ck["bad"]
        history = ck["history"]
        bestepoch = ck["bestepoch"]
    weights = torch.tensor(
        counts.astype(float) ** (-p["agent_plan"]["class_weight_power"]),
        device=device,
        dtype=torch.float32,
    )
    weights /= weights.mean()
    for epoch in range(start, maxep):
        if bad >= p["patience"] and epoch >= min_ep:
            break
        began = time.monotonic()
        torch.manual_seed(seed + epoch)
        torch.cuda.manual_seed_all(seed + epoch)
        rng = np.random.default_rng(seed + epoch)
        order = (
            balanced_order(train, y, g, rng)
            if arm == "reference" and kind == "task"
            else rng.permutation(train)
        )
        lr = p["learning_rate"] * (
            0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * epoch / max(1, maxep - 1)))
        )
        for group in opt.param_groups:
            group["lr"] = lr
        total = 0.0
        model.train()
        for off in range(0, len(order), bs):
            ids = order[off : off + bs]
            x = torch.tensor(np.asarray(images[ids]), device=device, dtype=torch.float32) * 2 - 1
            c = torch.tensor(controls[ids], device=device)
            opt.zero_grad(set_to_none=True)
            if kind == "physics":
                z = model(x, c)
                truth = torch.tensor(target[ids], device=device)
                loss = (
                    torch.nn.functional.mse_loss(z, truth)
                    if arm == "reference"
                    else torch.nn.functional.smooth_l1_loss(z, truth, beta=p["agent_plan"]["beta"])
                )
            else:
                z = model(x, c, physics_pred=torch.tensor(extra[ids], device=device))[
                    "ratio_bin_logits"
                ]
                loss = torch.nn.functional.cross_entropy(
                    z,
                    torch.tensor(y[ids], device=device),
                    weight=None if arm == "reference" else weights,
                )
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [v for v in model.parameters() if v.requires_grad], 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(ids)
        v = predict(model, kind, images, controls, extra, val, bs, device)
        score = (
            float(((v - target[val]) ** 2).mean())
            if kind == "physics"
            else float(
                f1_score(
                    y[val], v.argmax(1), labels=list(range(5)), average="macro", zero_division=0
                )
            )
        )
        improved = score < best - 1e-6 if kind == "physics" else score > best + 1e-6
        if improved:
            best = score
            bad = 0
            bestepoch = epoch + 1
            atomic_torch(
                folder / "best.pt", dict(model=model.state_dict(), metadata=meta, epoch=bestepoch)
            )
        else:
            bad += 1
        record = dict(
            epoch=epoch + 1,
            train_loss=total / len(train),
            selection_score=score,
            selection_metric="normalized_MSE" if kind == "physics" else "macro_F1",
            best_epoch=bestepoch,
            lr=lr,
            seconds=time.monotonic() - began,
            updates=math.ceil(len(train) / bs),
        )
        history.append(record)
        save(folder / "history.json", history)
        atomic_torch(
            folder / "last.pt",
            dict(
                signature=signature,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                epoch=epoch + 1,
                best=best,
                bad=bad,
                history=history,
                bestepoch=bestepoch,
            ),
        )
        save(root / "progress.json", dict(arm=arm, seed=seed, job=name, **record, updated=stamp()))
        print(json.dumps(dict(arm=arm, seed=seed, job=name, **record)), flush=True)
    ck = _reload(folder / "best.pt", map_location=device)
    model.load_state_dict(ck["model"])
    result = predict(model, kind, images, controls, extra, pred, bs, device)
    if kind == "physics":
        result = result * ts + tm
    else:
        result = torch.softmax(torch.tensor(result), 1).numpy()
    assert np.isfinite(result).all()
    np.savez(folder / "predictions.npz", rows=pred, prediction=result)
    save(
        folder / "DONE.json",
        dict(
            signature=signature,
            best_sha256=sha(folder / "best.pt"),
            metadata=meta,
            best_epoch=bestepoch,
            epochs=len(history),
            epoch_cap_reached=len(history) == maxep,
            total_updates=sum(x["updates"] for x in history),
            train_seconds=sum(x["seconds"] for x in history),
            prediction_sha256=sha(folder / "predictions.npz"),
        ),
    )
    del model, opt
    images._mmap.close()
    a.close()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return result


def metric(y, prob):
    c = confusion_matrix(y, prob.argmax(1), labels=list(range(5)))
    k = 3
    tp = int(c[k, k])
    fp = int(c[:, k].sum() - tp)
    fn = int(c[k].sum() - tp)
    return dict(
        n=len(y),
        accuracy=float(accuracy_score(y, prob.argmax(1))),
        macro_f1=float(
            f1_score(y, prob.argmax(1), labels=list(range(5)), average="macro", zero_division=0)
        ),
        keyhole=dict(
            TP=tp,
            FP=fp,
            FN=fn,
            recall=tp / (tp + fn) if tp + fn else None,
            precision=tp / (tp + fp) if tp + fp else None,
            AP=float(average_precision_score(y == k, prob[:, k])) if np.any(y == k) else None,
        ),
        confusion_matrix=c.tolist(),
    )


def independent_use(root, arm, seed, idx, device):
    p = read(root / "PROTOCOL.json")
    a = np.load(root / "arrays.npz")
    image = np.load(root / "images.npy", mmap_mode="r")[idx : idx + 1]
    phyarm = "agent" if arm == "agent_no_intermediate" else arm
    checkpoints = [
        root / phyarm / str(seed) / "physics_outer/best.pt",
        root / arm / str(seed) / "task/best.pt",
    ]
    raw = None
    for kind, path in zip(("physics", "task"), checkpoints):
        ck = _reload(path, map_location=device)
        md = ck["metadata"]
        model = build_model(p["compiled"], kind).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        c = (a["controls"][idx : idx + 1] - md["control_mean"]) / md["control_std"]
        with torch.inference_mode():
            x = torch.tensor(np.asarray(image), device=device, dtype=torch.float32) * 2 - 1
            ct = torch.tensor(c, device=device, dtype=torch.float32)
            if kind == "physics":
                raw = model(x, ct).cpu().numpy() * md["target_std"] + md["target_mean"]
            else:
                if arm == "agent_no_intermediate":
                    raw = np.zeros((1, 5))
                extra = (raw - md["extra_mean"]) / md["extra_std"]
                out = (
                    model(
                        x, ct, physics_pred=torch.tensor(extra, device=device, dtype=torch.float32)
                    )["ratio_bin_logits"]
                    .softmax(1)
                    .cpu()
                    .numpy()
                )
        del model
    return out


def worker(root, arm, seed, device):
    p = read(root / "PROTOCOL.json")
    a = np.load(root / "arrays.npz")
    core = a["core"]
    val = a["validation"]
    ev = a["evaluation"]
    extra = np.zeros_like(a["agent"])
    groups = a["groups"]
    if arm == "agent":
        for fold, (t, r) in enumerate(
            GroupKFold(p["inner_folds"]).split(core, groups=groups[core])
        ):
            train, sel, _ = group_split(core[t], groups, a["y"], p["split_seed"] + fold + 1)
            extra[core[r]] = fit(
                root,
                arm,
                seed,
                "physics_inner" + str(fold),
                "physics",
                train,
                sel,
                core[r],
                np.zeros_like(extra),
                device,
            )
        # Validation is used only for selection, never supervised fitting. Its own
        # predictions are recomputed using the selected outer checkpoint below.
        extra[ev] = fit(
            root, arm, seed, "physics_outer", "physics", core, val, ev, np.zeros_like(extra), device
        )
        ck = _reload(root / arm / str(seed) / "physics_outer/best.pt", map_location=device)
        md = ck["metadata"]
        model = build_model(p["compiled"], "physics").to(device)
        model.load_state_dict(ck["model"])
        ctrl = ((a["controls"] - md["control_mean"]) / md["control_std"]).astype("float32")
        images = np.load(root / "images.npy", mmap_mode="r")
        extra[val] = (
            predict(
                model, "physics", images, ctrl, np.zeros_like(extra), val, p["batch_size"], device
            )
            * md["target_std"]
            + md["target_mean"]
        )
        del model
        images._mmap.close()
        assert np.isfinite(extra[np.r_[core, val, ev]]).all()
    prob = fit(root, arm, seed, "task", "task", core, val, ev, extra, device)
    check = independent_use(root, arm, seed, int(ev[0]), device)
    delta = float(np.max(np.abs(check - prob[:1])))
    assert delta < 1e-5
    result = dict(
        status="complete",
        arm=arm,
        seed=seed,
        all=metric(a["y"][ev], prob),
        by_source={},
        independent_use_max_delta=delta,
        evaluation_used_for_selection=False,
        training_at_inference=False,
        predicted_intermediates=arm != "agent_no_intermediate",
    )
    for source in np.unique(a["sources"][ev]):
        keep = a["sources"][ev] == source
        result["by_source"][str(source)] = metric(a["y"][ev][keep], prob[keep])
    save(root / arm / str(seed) / "RESULT.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Forward pass through both networks")
    args = parser.parse_args()
    if args.smoke:
        for kind in ("physics", "task"):
            model = build_model(None, kind).to(args.device).eval()
            with torch.no_grad():
                x = torch.zeros(1, 1, 256, 256, device=args.device)
                c = torch.zeros(1, 4, device=args.device)
                y = (
                    model(x, c)
                    if kind == "physics"
                    else model(x, c, physics_pred=x.new_zeros(1, 5))["ratio_bin_logits"]
                )
                assert tuple(y.shape) == (1, 5) and torch.isfinite(y).all()
        print("Both LPBF networks OK")
        sys.exit(0)
    root = args.work.resolve()
    root.mkdir(parents=True, exist_ok=False)
    for archive, member in [("D9_LPBF.zip", "LPBF/arrays.npz"), ("LPBF_masks.npz", "images.npy")]:
        with zipfile.ZipFile(args.data / archive) as z, z.open(member) as source, (root / Path(member).name).open("wb") as out:
            shutil.copyfileobj(source, out)
    p = read(Path(__file__).with_name("protocol.json"))
    save(root / "PROTOCOL.json", p)
    for seed in p["seeds"]:
        for arm in ("agent", "agent_no_intermediate"):
            worker(root, arm, seed, args.device)
