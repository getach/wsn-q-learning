"""Paired first-node-death experiments. Energy in joules, distance in metres."""
import argparse
import csv
from pathlib import Path
import numpy as np

RADIUS = 35
RX = 50e-9
AMP = 100e-12
BITS = 4000
HELLO = 64
POP = 12


def network(n, seed):
    xy = np.vstack((np.random.default_rng(seed).uniform(-150, 150, (n, 2)), [0, 0]))
    d2 = ((xy[:, None] - xy) ** 2).sum(axis=2)
    links = (d2 <= RADIUS**2) & (d2 > 0)
    level = np.full(n+1, -1)
    level[n] = 0
    while (level < 0).any():
        fringe = links[level == level.max()].any(axis=0) & (level < 0)
        if not fringe.any():
            raise ValueError("Disconnected deployment. Increase radius or node count.")
        level[fringe] = level.max()+1
    # Prefer short radial bands to give relays more ways around bottlenecks.
    bands = np.ceil(np.sqrt(d2[:, n])/20).astype(int)
    if (links[:-1] & (bands[None,:] < bands[:-1,None])).any(axis=1).all():
        level = bands
    layers = [np.flatnonzero(level == k) for k in range(level.max(), 0, -1)]
    choices = [np.flatnonzero(row & (level < level[i]))
               for i, row in enumerate(links[:-1])]
    count = np.array(list(map(len, choices)))
    parents = np.full((n, count.max()), n)
    for i, options in enumerate(choices):
        parents[i, :len(options)] = options
    tx = BITS*(RX + AMP*d2[np.arange(n), parents.T].T)
    overhead = HELLO*(RX + AMP*RADIUS**2 + RX*links[:n, :n].sum(axis=1))
    return parents, count, tx, layers, overhead


def cost(net, actions):
    """Evaluate multiple complete routing trees, forwarding every report separately."""
    parents, count, tx, layers, overhead = net
    batch, n = actions.shape
    j = np.arange(n)
    dest = parents[j, actions]
    flow = np.ones((batch, n+1), dtype=int)
    flow[:, n] = 0
    for layer in layers:
        np.add.at(flow, (np.arange(batch)[:, None], dest[:, layer]), flow[:, layer])
    assert (flow[:, n] == n).all()
    sent = flow[:, :n]
    return overhead + sent*tx[j, actions] + (sent-1)*BITS*RX


def genetic(net, estimate, previous, rng):
    """One gene per node. Keep elites and warm-start the next gathering round."""
    count = net[1]
    pool = rng.integers(count, size=(POP, len(count)))
    if previous is not None:
        pool[0] = previous
    for generation in range(5):
        drain = cost(net, pool)
        ratios = drain / estimate
        fitness = ratios.max(axis=1) + ratios.mean(axis=1)
        elite = pool[fitness.argsort()[:4]]
        if generation == 4:
            return elite[0]
        a, b = elite[rng.integers(4, size=(2, POP-4))]
        kids = np.where(rng.random(a.shape) < .5, a, b)
        kids = np.where(rng.random(a.shape) < .08, rng.integers(count, size=a.shape), kids)
        pool = np.vstack((elite, kids))


def simulate(net, method, seed, battery, folder):
    rng = np.random.default_rng(seed+10000)
    parents, count, tx, _, _ = net
    n = len(count)
    idx = np.arange(n)
    energy = np.full(n, float(battery))
    q = np.where(np.arange(count.max()) < count[:, None], -tx/.001, -np.inf)
    action = None
    history = []
    while energy.min() > 0:
        # Neighbours exchange 8-bit battery readings in round-start beacons.
        label = np.ceil(255*energy/battery).clip(1, 255)
        estimate = battery*label/255
        if method == "GA":
            action = genetic(net, estimate, action, rng)
        else:
            advertised = np.r_[label/255, 1.]
            greedy = (q + 8*advertised[parents]).argmax(axis=1)
            action = np.where(rng.random(n) < .05, rng.integers(count), greedy)
        drain = cost(net, action[None])[0]
        energy = np.maximum(0, energy-drain)
        if method == "Q":
            hop = parents[idx, action]
            future = np.r_[q.max(axis=1), 0.][hop]
            relay_load = np.r_[drain, 0.][hop]
            reward = -(tx[idx, action] + .25*relay_load)/.001
            target = reward + .85*future*(energy.min() > 0)
            q[idx, action] += .25*(target-q[idx, action])
        history.append(energy.copy())
    path = folder / f"{method}_{seed}.npz"
    np.savez_compressed(path, residual_J=np.array(history, dtype=np.float32))
    return len(history)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=1000)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--battery", type=float, default=2.)
    parser.add_argument("--minutes", type=float, default=30.)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if min(args.nodes, args.seeds, args.battery, args.minutes) <= 0:
        parser.error("Inputs must be positive")
    args.out.mkdir(exist_ok=True, parents=True)
    gains = []
    with (args.out/"summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed","nodes","battery_J","minutes","Q_rounds","GA_rounds","Q_days","GA_days","gain_days"])
        for seed in range(args.start, args.start+args.seeds):
            net = network(args.nodes, seed)
            q, ga = [simulate(net, m, seed, args.battery, args.out) for m in ("Q","GA")]
            days = args.minutes/1440
            gains.append((q-ga)*days)
            writer.writerow([seed,args.nodes,args.battery,args.minutes,q,ga,q*days,ga*days,gains[-1]])
            print(seed, q, ga, round(gains[-1], 3), flush=True)
    print(f"Mean gain {np.mean(gains):.3f} days. Target met: {np.mean(gains) >= 2.5}")


if __name__ == "__main__":
    main()
