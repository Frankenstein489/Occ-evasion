
import numpy as np
import torch
from torch import nn


class Autoencoder(nn.Module):
    def __init__(self, n_features, hidden=(64, 32), bottleneck=8):
        super().__init__()
        enc, d = [], n_features
        for h in hidden:
            enc += [nn.Linear(d, h), nn.ReLU()]
            d = h
        enc += [nn.Linear(d, bottleneck)]
        dec, d = [], bottleneck
        for h in reversed(hidden):
            dec += [nn.Linear(d, h), nn.ReLU()]
            d = h
        dec += [nn.Linear(d, n_features)]
        self.encoder, self.decoder = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def score(self, x):
        """Differentiable anomaly score, shape (batch,)."""
        return ((self(x) - x) ** 2).mean(dim=1)


def train_autoencoder(X_train, X_val, epochs=30, batch_size=256, lr=1e-3,
                      seed=0, device="cpu", verbose=True):
    """Train on benign data; keep the weights with the best validation loss."""
    torch.manual_seed(seed)
    model = Autoencoder(X_train.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.from_numpy(X_train).to(device)
    Xv = torch.from_numpy(X_val).to(device)
    best, best_state = float("inf"), None
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), device=device)
        for i in range(0, len(Xt), batch_size):
            batch = Xt[perm[i:i + batch_size]]
            loss = model.score(batch).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = model.score(Xv).mean().item()
        if val < best:
            best = val
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if verbose and (epoch + 1) % 5 == 0:
            print(f"epoch {epoch + 1:3d}  val recon MSE {val:.4f}")
    model.load_state_dict(best_state)
    return model.eval()


@torch.no_grad()
def anomaly_scores(model, X, device="cpu", batch_size=4096):
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        out.append(model.score(xb).cpu().numpy())
    return np.concatenate(out)
