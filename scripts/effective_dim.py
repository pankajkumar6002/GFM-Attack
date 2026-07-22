"""Participation ratio (effective dimension) of the clean alignment representations,
supporting the detection-table claim that detectability tracks intrinsic, not ambient, dim.
PR = (sum lambda)^2 / sum lambda^2 of the clean-representation covariance."""
import torch
def pr(X):
    X = X.double(); X = X - X.mean(0, keepdim=True)
    C = (X.T @ X) / max(1, X.shape[0]-1)
    l = torch.linalg.eigvalsh(C).clamp(min=0); s = l.sum()
    return float((s*s)/((l*l).sum())), X.shape[1]
if __name__ == "__main__":
    for f,k,n in [('scratch/scratch_graphany_cora.pt','dist','GraphAny'),
                  ('scratch/scratch_gft_cora.pt','z','GFT'),
                  ('scratch/scratch_zerog_cora.pt','node_test','ZeroG')]:
        d=torch.load(f,map_location='cpu',weights_only=False); X=d[k]
        if X.dim()>2: X=X.reshape(X.shape[0],-1)
        p,dim=pr(X.float()); print(f"{n}: ambient={dim} eff_dim(PR)={p:.1f}")
