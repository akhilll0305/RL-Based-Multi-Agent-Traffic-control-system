"""Turning share per signalised approach (share of the entering flow that does not go straight), Section 5.2.
Run from the repository root: python tools/paper_figs/turning_shares.py  -> turning_shares.csv
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import OUT, TEX  # noqa: E402,F401
import sys
sys.path.insert(0, 'src')
from collections import defaultdict
import pandas as pd
import sumolib
from traffic_rl import baselines as bl

CASES = [('grid4', 'original', 'sumo_files/grid4/multiagent.net.xml', 'sumo_files/grid4/calibrated.rou.xml'),
         ('grid4', 'final', 'sumo_files/grid4/multiagent.net.xml', 'sumo_files/grid4/turn18.rou.xml'),
         ('grid8', 'original', 'sumo_files/grid8/network.net.xml', 'sumo_files/grid8/calibrated.rou.xml'),
         ('grid8', 'final', 'sumo_files/grid8/network.net.xml', 'sumo_files/grid8/turn18.rou.xml')]
rows = []
for name, demand, netf, route in CASES:
    net = sumolib.net.readNet(netf)
    tot, turn = defaultdict(float), defaultdict(float)
    for q, edges in bl.route_flows(route):
        for a, b in zip(edges, edges[1:]):
            ea = net.getEdge(a)
            if ea.getToNode().getType() != 'traffic_light':
                continue
            conns = ea.getOutgoing().get(net.getEdge(b), [])
            tot[a] += q
            turn[a] += q * (not conns or conns[0].getDirection() != 's')
    share = {e: turn[e] / tot[e] for e in tot}
    worst = max(share, key=share.get)
    rows.append(dict(net=name, demand=demand, max_share=round(share[worst], 3), max_approach=worst,
                     overall_share=round(sum(turn.values()) / sum(tot.values()), 3)))
d = pd.DataFrame(rows)
d.to_csv(OUT / 'turning_shares.csv', index=False)
print(d.to_string(index=False))
