import numpy as np
import torch


def fgsm_evade(model, X, eps, mask, lo, hi, device="cpu", batch_size=4096):
    model.eval()
    mask_t = torch.as_tensor(mask, dtype=torch.float32, device=device)
    lo_t = torch.as_tensor(lo, dtype=torch.float32, device=device)
    hi_t = torch.as_tensor(hi, dtype=torch.float32, device=device)
    out = []
    for i in range(0, len(X), batch_size):
        x = torch.from_numpy(X[i:i + batch_size]).to(device).requires_grad_(True)
        model.score(x).sum().backward()
        step = -eps * x.grad.sign() * mask_t
        x_adv = torch.max(torch.min(x.detach() + step, hi_t), lo_t)
        out.append(x_adv.cpu().numpy())
    return np.concatenate(out)


def controllable_mask(feature_names, controllable):
    """1.0 for features the attacker can control, else 0.0.

    `controllable` is a list of substrings, e.g. ["IAT", "Packet Length"].
    Check the printed list against your dataset's real column names.
    """
    mask = np.array([any(c.lower() in n.lower() for c in controllable)
                     for n in feature_names], dtype=np.float32)
    return mask
