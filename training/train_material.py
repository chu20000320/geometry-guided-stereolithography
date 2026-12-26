"""Four material objectives from frozen blind features. No pretrained model downloads."""

from pathlib import Path
import argparse, io, math, sys, zipfile
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from curing.training_data import read_block
from training.material import Inverse, surrogate, physical_loss


def _reload(path, map_location):
    # The trainer reads only checkpoints it created in a fresh working directory.
    import inspect

    kwargs = (
        {"weights_only": False}
        if "weights_only" in inspect.signature(torch.load).parameters
        else {}
    )
    return torch.load(path, map_location=map_location, **kwargs)


def setup(data, device, smoke):
    with zipfile.ZipFile(data / "D4_material.zip") as z:
        t = np.load(io.BytesIO(z.read("F4/tables.npz")))
    n = 1500 if smoke else 92001
    pack = lambda a: torch.as_tensor(a, device=device)
    fold = t["fold"][:n]
    tr, val, test = [pack(np.flatnonzero(fold == i)) for i in range(3)]
    g = pack(t["group"][:n]).long()
    geo, q, proxy_q, shape = [pack(t[k][:n]) for k in ("obs", "q_std", "proxy_q", "shape")]
    mu, sd = [pack(t[k])[g] for k in ("mu", "sd")]
    y = pack(t["train_y"][:n]).float()
    mean, scale = y[tr].mean(0), y[tr].std(0)
    cond = F.one_hot(g, 16).float()
    bits, rows, teacher = [], [], []
    with zipfile.ZipFile(data / "Training_features.zip") as z:
        for k in range(3 if smoke else 180):
            b, i, f = read_block(z, k)
            bits.append(b)
            rows.append(i)
            teacher.append(f[:, :, :128].copy())
        if not smoke:
            bits.append(np.load(io.BytesIO(z.read("training/strict/bits.npy"))))
    np.testing.assert_array_equal(np.concatenate(rows), tr.cpu().numpy())
    bits = pack(np.concatenate(bits))
    assert len(bits) == n
    lookup = pack(np.unpackbits(np.arange(256, dtype="u1")[:, None], axis=1))

    def inputs(i):
        mask = lookup[bits[i].long()].reshape(-1, 200, 300).float()
        return mask, geo[i], cond[i], q[i], None

    torch.manual_seed(146)
    net = surrogate().to(device)
    fused = (
        {"fused": True}
        if device.startswith("cuda") and int(torch.__version__.split(".")[0]) >= 2
        else {}
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, **fused)
    epochs = 2 if smoke else 60
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    for _ in range(epochs):
        for i in tr[torch.randperm(len(tr), device=device)].split(1024):
            out = net(torch.cat([((y[i] - mu[i]) / sd[i]).clamp(-5, 5), cond[i]], 1))
            loss = F.smooth_l1_loss(out, torch.cat([proxy_q[i], shape[i]], 1), beta=0.15)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
    net.requires_grad_(False).eval()

    def cycle(pred, i):
        return physical_loss(net, pred, cond[i], mu[i], sd[i], proxy_q[i], shape[i])

    teacher = pack(np.concatenate(teacher))
    index = torch.full((n,), -1, device=device, dtype=torch.long)
    index[tr] = torch.arange(len(tr), device=device)

    def target(seed):
        features = teacher[:, [42, 137, 719].index(seed)].contiguous()
        labels = g[tr]
        z = torch.empty_like(features)
        for j in range(16):
            select = labels == j
            w = features[select]
            if len(w):
                z[select] = ((w - w.mean(0)) / w.std(0, unbiased=False).clamp_min(0.02)).clamp(
                    -6, 6
                )
        return z

    return inputs, cycle, target, index, tr, val, test, mean, scale, y, fused


def train(data, work, device, smoke):
    inputs, cycle, target, index, tr, val, test, mean, scale, y, fused = setup(data, device, smoke)
    amp = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    truth = (y - mean) / scale
    anchor = mean.new_tensor([0.012567086, 0.111391947])
    for seed in [42] if smoke else [42, 137, 719]:
        z = target(seed)
        for arm in "ABOP":
            use_forward = arm in "BP"
            distill = arm in "OP"
            torch.manual_seed(seed)
            model = Inverse("B" if use_forward else "A").to(
                device=device, memory_format=torch.channels_last
            )
            params = [dict(params=model.parameters())]
            hidden = []
            if distill:
                proj = torch.nn.Linear(128, 128).to(device)
                params.append(dict(params=proj.parameters()))

                def save_input(layer, x):
                    if model.training:
                        hidden.append(x[0])

                model.out.register_forward_pre_hook(save_input)
            opt = torch.optim.AdamW(params, lr=0.0015, weight_decay=0.0005, **fused)
            sch = torch.optim.lr_scheduler.OneCycleLR(
                opt,
                0.0015,
                total_steps=math.ceil(len(tr) / 256) * 30,
                pct_start=0.12,
                div_factor=10,
                final_div_factor=20,
            )

            def forward(i):
                if not amp:
                    return model(*inputs(i))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return model(*inputs(i))

            @torch.no_grad()
            def predict(rows):
                model.eval()
                return torch.cat([forward(i) * scale + mean for i in rows.split(256)])

            best = float("inf")
            for epoch in range(1, 2 if smoke else 31):
                model.train()
                torch.manual_seed(seed * 1000 + epoch)
                order = tr[np.random.default_rng(seed * 1000 + epoch).permutation(len(tr))]
                for j, i in enumerate(order.split(256)):
                    opt.zero_grad(set_to_none=True)
                    out = forward(i)
                    loss = (out - truth[i]).square().mean()
                    if use_forward:
                        loss = loss + 0.15 * cycle(out * scale + mean, i)
                    if distill:
                        assert (index[i] >= 0).all()
                        loss = (
                            loss + 0.15 * (proj(hidden.pop().float()) - z[index[i]]).square().mean()
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    if distill:
                        torch.nn.utils.clip_grad_norm_(proj.parameters(), 2.0)
                    opt.step()
                    sch.step()
                    if smoke and j == 2:
                        break
                score = ((predict(val) - y[val]).abs().mean(0) / anchor).mean().item()
                assert math.isfinite(score)
                print(arm, seed, epoch, score, flush=True)
                if score < best:
                    best = score
                    if not smoke:
                        path = work / f"{arm}_{seed}.pt"
                        torch.save(model.state_dict(), path)
            if not smoke:
                model.load_state_dict(_reload(path, map_location=device))
                np.save(work / f"{arm}_{seed}.npy", predict(test).cpu().numpy())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(3)
    args.work.mkdir(parents=True, exist_ok=False)
    train(args.data, args.work, args.device, args.smoke)
