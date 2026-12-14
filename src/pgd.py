import numpy as np
import torch


def pgd_evade(model, X, eps, mask, lo, hi, steps=20, alpha=None,
              device="cpu", batch_size=4096):
    model.eval()
    alpha = alpha if alpha is not None else 2.5 * eps / steps
    mask_t = torch.as_tensor(mask, dtype=torch.float32, device=device)
    lo_t = torch.as_tensor(lo, dtype=torch.float32, device=device)
    hi_t = torch.as_tensor(hi, dtype=torch.float32, device=device)
    out = []
    for i in range(0, len(X), batch_size):
        x0 = torch.from_numpy(X[i:i + batch_size]).to(device)
        x = x0.clone()
        best_x = x0.clone()
        with torch.no_grad():
            best_s = model.score(x0)
        for _ in range(steps):
            x = x.detach().requires_grad_(True)
            model.score(x).sum().backward()
            with torch.no_grad():
                x = x - alpha * x.grad.sign() * mask_t
                x = torch.min(torch.max(x, x0 - eps), x0 + eps)  # stay within eps of original
                x = torch.min(torch.max(x, lo_t), hi_t)          # stay in observed range
                s_new = model.score(x)
                better = s_new < best_s
                best_x[better] = x[better]
                best_s = torch.where(better, s_new, best_s)
        out.append(best_x.cpu().numpy())
    return np.concatenate(out)
