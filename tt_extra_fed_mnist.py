
import argparse
import math
import os
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

import matplotlib.pyplot as plt
import networkx as nx


# -----------------------------
# Small MLP VAE for MNIST
# -----------------------------
class VAE(nn.Module):
    def __init__(self, latent_dim=20):
        super().__init__()
        self.fc1 = nn.Linear(28*28, 400)
        self.fc21 = nn.Linear(400, latent_dim)  # mu
        self.fc22 = nn.Linear(400, latent_dim)  # logvar
        self.fc3 = nn.Linear(latent_dim, 400)
        self.fc4 = nn.Linear(400, 28*28)

    def encode(self, x):
        h1 = F.relu(self.fc1(x))
        return self.fc21(h1), self.fc22(h1)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h3 = F.relu(self.fc3(z))
        return torch.sigmoid(self.fc4(h3))

    def forward(self, x):
        mu, logvar = self.encode(x.view(-1, 28*28))
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

def vae_loss(recon_x, x, mu, logvar):
    BCE = F.binary_cross_entropy(recon_x, x.view(-1, 28*28), reduction='sum')
    # KLD between N(mu, var) and N(0,1)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return (BCE + KLD) / x.size(0)  # per-sample loss


# -----------------------------
# Graph and Mixing Utilities
# -----------------------------
def laplacian_weight_from_adj(adj):
    """W = I - alpha * L, L = D - A, alpha = 1 / max_degree"""
    n = adj.shape[0]
    deg = np.sum(adj, axis=1)
    D = np.diag(deg)
    L = D - adj
    alpha = 1.0 / (np.max(deg) + 1e-8)
    W = np.eye(n) - alpha * L
    return W

def make_topology(n, kind="ring", seed=0):
    rng = np.random.RandomState(seed)
    if kind == "ring":
        G = nx.cycle_graph(n)
    elif kind == "grid":
        # choose grid dims close to square
        a = int(math.sqrt(n))
        b = a
        while a*b < n:
            b += 1
        G = nx.grid_2d_graph(a, b)
        # relabel to 0..n-1 and if extra nodes, remove last few
        G = nx.convert_node_labels_to_integers(G)
        nodes = list(G.nodes())
        if len(nodes) > n:
            G.remove_nodes_from(nodes[n:])
    elif kind == "random":
        p = min(0.3, 3.0 / (n-1))  # keep it reasonably sparse
        G = nx.erdos_renyi_graph(n, p, seed=seed)
        # ensure connectivity
        while not nx.is_connected(G):
            G = nx.erdos_renyi_graph(n, p, seed=rng.randint(0, 10**9))
    elif kind == "clustered":
        # 3 clusters if possible
        groups = 3 if n >= 9 else 2
        k = n // groups
        rem = n - k*groups
        sizes = [k]*groups
        for i in range(rem):
            sizes[i] += 1
        p_in = 0.8
        p_out = 0.05
        G = nx.stochastic_block_model(sizes, p_in*np.eye(groups)+(p_out*(np.ones((groups,groups))-np.eye(groups))), seed=seed)
        # ensure connectivity
        if not nx.is_connected(G):
            # connect components by adding some edges
            comps = list(nx.connected_components(G))
            for i in range(len(comps)-1):
                u = list(comps[i])[0]
                v = list(comps[i+1])[0]
                G.add_edge(u, v)
    elif kind == "fully":
        G = nx.complete_graph(n)
    else:
        raise ValueError(f"Unknown topology kind: {kind}")
    adj = nx.to_numpy_array(G, dtype=float)
    # add self-loops for convenience
    np.fill_diagonal(adj, 0.0)
    return adj

def build_W_and_Wtilde(adj, rho):
    n = adj.shape[0]
    W = laplacian_weight_from_adj(adj)
    Wtilde = (np.eye(n) + (1.0/rho + 1.0) * W) / (1.0/rho + 2.0)
    return W, Wtilde


# -----------------------------
# Data partition
# -----------------------------
def iid_partition(dataset, num_clients, seed=0):
    n = len(dataset)
    lengths = [n // num_clients] * num_clients
    for i in range(n % num_clients):
        lengths[i] += 1
    splits = random_split(dataset, lengths, generator=torch.Generator().manual_seed(seed))
    return [Subset(dataset, idx.indices) for idx in splits]


# -----------------------------
# TT-EXTRA Federated Training (single-process simulation)
# -----------------------------
def run_tt_extra_on_topology(device, train_sets, test_loader, topology_kind, args):
    num_clients = len(train_sets)
    # Build adjacency and mixing
    adj = make_topology(num_clients, topology_kind, seed=args.seed)
    W, Wtilde = build_W_and_Wtilde(adj, rho=args.rho)

    # Beta selection (conservative)
    eigvals = np.linalg.eigvals(Wtilde - W)
    lam_max = float(np.max(np.real(eigvals)))
    beta = args.beta_scale * ((args.rho + 1.0) * lam_max + 1.0)

    # Create clients' models and dataloaders
    models = [VAE(latent_dim=args.latent_dim).to(device) for _ in range(num_clients)]
    opt_placeholders = [torch.optim.SGD(model.parameters(), lr=1.0) for model in models]  # lr unused; manual step
    loaders = [iter(DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)) for ds in train_sets]

    # Initialize x and y
    with torch.no_grad():
        xs = [parameters_to_vector(m.parameters()).detach().clone() for m in models]
    p = xs[0].numel()
    ys = [torch.zeros_like(xs[0]) for _ in range(num_clients)]

    # y^0 init requires one exchange of x^0
    with torch.no_grad():
        for i in range(num_clients):
            acc = torch.zeros_like(xs[0])
            for j in range(num_clients):
                if i == j: 
                    acc += (Wtilde[i, j] - W[i, j]) * xs[j]
                elif adj[i, j] > 0 or True:  # use full W entries (zeros handled automatically)
                    acc += (Wtilde[i, j] - W[i, j]) * xs[j]
            ys[i] = args.rho * acc

    # Training records
    log = {"round": [], "topology": [], "loss": [], "consensus": []}

    for r in range(args.rounds):
        grads = []
        losses = []
        # 1) Local gradient on each client
        for i in range(num_clients):
            try:
                batch = next(loaders[i])
            except StopIteration:
                loaders[i] = iter(DataLoader(train_sets[i], batch_size=args.batch_size, shuffle=True, drop_last=True))
                batch = next(loaders[i])

            data, _ = batch
            data = data.to(device)

            models[i].zero_grad(set_to_none=True)
            recon, mu, logvar = models[i](data)
            loss = vae_loss(recon, data, mu, logvar)
            loss.backward()

            g = []
            for p_ in models[i].parameters():
                if p_.grad is None:
                    g.append(torch.zeros_like(p_.data).view(-1))
                else:
                    g.append(p_.grad.detach().view(-1))
            g = torch.cat(g)
            grads.append(g)
            losses.append(loss.item())

        # 2) First exchange: need sum_j Wtilde_ij x_j^r
        x_matrix = torch.stack(xs, dim=0)  # (n, p)
        Wtilde_torch = torch.tensor(Wtilde, dtype=x_matrix.dtype, device=device)
        W_torch = torch.tensor(W, dtype=x_matrix.dtype, device=device)

        Wx = torch.matmul(Wtilde_torch, x_matrix)  # (n, p)

        # 3) Compute x^{r+1} for all clients
        xs_next = []
        with torch.no_grad():
            for i in range(num_clients):
                theta = xs[i]
                g_i = grads[i]
                # x_{i}^{r+1} = (1 - rho/beta) x_i^r  - (1/beta) g_i + (rho/beta)*(Wtilde x)_i  - (1/beta) y_i^r
                theta_next = (1.0 - args.rho / beta) * theta - (1.0 / beta) * g_i + (args.rho / beta) * Wx[i] - (1.0 / beta) * ys[i]
                xs_next.append(theta_next)

        # 4) Second exchange: update y
        x_next_matrix = torch.stack(xs_next, dim=0)
        deltaW = torch.tensor(Wtilde - W, dtype=x_next_matrix.dtype, device=device)
        deltaWx = torch.matmul(deltaW, x_next_matrix)  # (n, p)

        with torch.no_grad():
            for i in range(num_clients):
                ys[i] = ys[i] + args.rho * deltaWx[i]
                xs[i] = xs_next[i]
                # write back params to model
                vector_to_parameters(xs[i], models[i].parameters())

        # 5) Log global stats
        with torch.no_grad():
            mean_loss = float(np.mean(losses))
            x_stack = torch.stack(xs, dim=0)
            x_bar = torch.mean(x_stack, dim=0, keepdim=True)
            consensus_err = torch.mean(torch.sum((x_stack - x_bar)**2, dim=1)).sqrt().item()

        log["round"].append(r)
        log["topology"].append(topology_kind)
        log["loss"].append(mean_loss)
        log["consensus"].append(consensus_err)

        if (r+1) % max(1, args.rounds//10) == 0:
            print(f"[{topology_kind}] Round {r+1}/{args.rounds} | loss={mean_loss:.4f} | consensus={consensus_err:.4f}")

    return log


def plot_logs(logs, out_png):
    plt.figure(figsize=(8,5))
    # group by topology
    by_topo = defaultdict(lambda: {"round": [], "loss": []})
    for r, t, l in zip(logs["round"], logs["topology"], logs["loss"]):
        by_topo[t]["round"].append(r)
        by_topo[t]["loss"].append(l)
    for topo, d in by_topo.items():
        plt.plot(d["round"], d["loss"], label=topo)
    plt.xlabel("Round")
    plt.ylabel("Train loss (avg over clients)")
    plt.title("TT-EXTRA on MNIST VAE: Topology Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    print(f"Saved plot to {out_png}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clients", type=int, default=12, help="number of clients")
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--latent_dim", type=int, default=16)
    parser.add_argument("--rho", type=float, default=2.0)  # dual stepsize
    parser.add_argument("--beta_scale", type=float, default=10.0)  # beta = scale * ((rho+1)*lam_max + 1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--out_png", type=str, default="tt_extra_topology.png")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--topos", type=str, nargs="+", default=["ring","grid","random","clustered","fully"])
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)

    # Data
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(args.data_root, train=True, download=True, transform=transform)
    test_dataset  = datasets.MNIST(args.data_root, train=False, download=True, transform=transform)

    # Partition training set IID across clients
    train_subsets = iid_partition(train_dataset, args.clients, seed=args.seed)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

    # Run for each topology
    all_logs = {"round": [], "topology": [], "loss": [], "consensus": []}
    for topo in args.topos:
        print(f"\n=== Running topology: {topo} ===")
        log = run_tt_extra_on_topology(device, train_subsets, test_loader, topo, args)
        for k in all_logs.keys():
            all_logs[k].extend(log[k])

    # Plot
    plot_logs(all_logs, args.out_png)


if __name__ == "__main__":
    main()
