# Energy-aware routing for 1,000 wireless sensors

This project measures time until the first sensor runs out of energy. That endpoint is useful when every location matters. The last round counts as the depletion event, with no guarantee that its reports arrived.

## Reproduce

Use Python 3.11–3.13 in a virtual environment. From the extracted directory run

```sh
python -m pip install -r requirements.txt
python -m unittest
python routing.py
python routing.py --start 5 --out validation
python routing.py --start 5 --battery 10 --out sensitivity
```

Each invocation overwrites matching files. Use a new --out folder for a different experiment. Read summary.csv for paired lifetimes. To inspect sensor 17 after each round and reconstruct its next advertised label, run

```python
import numpy as np
e = np.load("results/Q_0.npz")["residual_J"]
print(e[:, 17])
print(np.ceil(255 * e[:, 17] / 2))
```

Rows begin after round one. Columns use zero-based sensor IDs. Saved joules use float32, so reconstructed labels near a boundary can differ by one. Simulation uses double precision.

## Radio and traffic model

A seed places sensors uniformly in a 300 m square with a powered sink at its center. Every 30 minutes each sensor originates one 4,000-bit report. Relays forward reports separately. A link can span 35 m. Inward moves cross at least one 20 m radial band, so paths cannot loop. If any sensor has no inward edge, the whole graph switches to decreasing shortest-hop distance. Disconnected deployments raise an error.

Each sensor estimates residual joules by subtracting modeled radio costs. A 64-bit broadcast carries an 8-bit battery level rounded upward. All sensor neighbors pay to receive it. For b bits sent d meters, TX costs b × (50 nJ + 100 pJ × d²) and RX costs b × 50 nJ. Broadcast uses maximum range. Forwarding counts accumulate from outer to inner layers. The simulator checks that all reports are scheduled to reach the sink before debiting batteries.

## Policies

* Online tabular Q-learning uses sensor ID as state and eligible next hop as action. Initial Q is negative transmit energy in mJ. With probability 0.05 a node explores uniformly. Otherwise it maximizes Q plus eight times the advertised remaining fraction. Reward is negative link cost minus one quarter of the relay's entire round cost, both in mJ. The selected entry moves 25% toward reward plus 0.85 times the next node's maximum Q. Sink and terminal continuation values are zero. This is an energy-biased behavior policy with changing traffic and partial observations. Convergence is not assumed.
* The centralized genetic algorithm searches complete forwarding trees using 12 candidates across five evaluated generations each round. It minimizes maximum plus mean fractional drain relative to advertised energy. Four elites survive. Uniform crossover and 8% per-gene mutation generate offspring. The previous winner seeds the next round.
* Both use identical topology, traffic, battery and radio accounting within a pair. The simulation assumes perfect scheduling and free computation, route installation and learning feedback. It omits interference, idle draw, sensing, packet loss and battery chemistry. Labels simulate neighbor communication in memory. Hardware measurements would be needed for field predictions.

## Interpretation

Gain in days equals the paired difference in depletion rounds times minutes per round divided by 1,440. At 30 minutes, 2.5 days requires 120 extra rounds. Changing the reporting interval rescales days directly because this model excludes time-dependent drain.

| Deployment seeds | Energy per node | Mean Q rounds | Mean GA rounds | Mean gain in days | Pairs reaching 2.5 days |
|---|---:|---:|---:|---:|---:|
| 0–4 development | 2 J | 95.0 | 62.2 | 0.683 | 0/5 |
| 5–9 validation | 2 J | 99.6 | 74.2 | 0.529 | 0/5 |
| 5–9 sensitivity | 10 J | 591.8 | 393.6 | 4.129 | 4/5 |

An initial shortest-hop-only design on seeds 0–4 at 2 J averaged −0.021 days. I switched both algorithms to radial bands to allow more route choices, then evaluated on fresh seeds. To reproduce that preliminary run, remove the radial band override in network() and run with --out hop_only. The 10 J scenario was added after the 2 J development run. Seed 7 at 10 J gained only 2.02 days. The target therefore depends on deployment and energy budget. These small samples compare one implementation of each policy.
