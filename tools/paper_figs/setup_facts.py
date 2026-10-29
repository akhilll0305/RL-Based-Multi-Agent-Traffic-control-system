"""Network, demand and Webster-plan facts for Section 5, from the SUMO files (no simulation).

Webster plans are computed exactly as scripts/evaluate_baselines.py does (traffic_rl.baselines.webster_plan,
saturation flow 1764 veh/h/lane); the grids plan on the hourly-mean file turn18.rou.xml, the single
intersection on calibrated.rou.xml. v/c is the critical-approach degree of saturation under that plan.
Run from the repository root: python tools/paper_figs/setup_facts.py
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import OUT, TEX  # noqa: E402,F401
import sys
sys.path.insert(0, 'src')
import numpy as np
import pandas as pd
import sumolib
from traffic_rl import baselines as bl
from traffic_rl.envs.common import DIRECTIONS

SAT = 1764.0
NETS = {  # net file, planning route file, run route file, {tls: {dir: edge}} from the env classes
    'single': ('sumo_files/single/intersection.net.xml', 'sumo_files/single/calibrated.rou.xml',
               'sumo_files/single/calibrated.rou.xml', 'traffic_rl.envs.single', 'SumoEnvironment'),
    'grid4': ('sumo_files/grid4/multiagent.net.xml', 'sumo_files/grid4/turn18.rou.xml',
              'sumo_files/grid4/turn18_dynamic.rou.xml', 'traffic_rl.envs.grid4', 'MultiAgentSumoEnvironment'),
    'grid8': ('sumo_files/grid8/network.net.xml', 'sumo_files/grid8/turn18.rou.xml',
              'sumo_files/grid8/turn18_dynamic.rou.xml', 'traffic_rl.envs.grid8', 'EightIntersectionEnv'),
}
plans, nets = [], []
for name, (netf, plan_route, run_route, mod, cls) in NETS.items():
    env = getattr(__import__(mod, fromlist=[cls]), cls)()          # no SUMO started by the constructor
    edges = {env.tls_id: env.edges} if hasattr(env, 'tls_id') else env.edges
    flows = bl.approach_flows(plan_route, edges)
    lanes = bl.lane_counts(netf, edges)
    for tls in edges:
        g_ns, g_ew, cycle, Y = bl.webster_plan(flows[tls], lanes[tls], SAT)
        x_ns, x_ew = bl.degree_of_saturation(flows[tls], lanes[tls], SAT, g_ns, g_ew)
        plans.append(dict(net=name, tls=tls, entering_veh_h=round(sum(flows[tls].values())),
                          Y=round(Y, 3), cycle_s=round(cycle, 1), green_ns=g_ns, green_ew=g_ew,
                          vc_max=round(max(x_ns, x_ew), 2)))
    net = sumolib.net.readNet(netf)
    inner = [e for e in net.getEdges() if e.getFromNode().getType() == 'traffic_light'
             and e.getToNode().getType() == 'traffic_light']
    app = [net.getEdge(e) for d in edges.values() for e in d.values()]
    demand = sum(q for q, _ in bl.route_flows(plan_route))   # hourly mean (the run file has 4 period flows)
    nets.append(dict(net=name, signals=len(edges), edges=len(net.getEdges()),
                     lanes_per_approach=sorted({e.getLaneNumber() for e in app}),
                     speed_ms=sorted({round(e.getSpeed(), 2) for e in app}),
                     approach_len_m=f'{min(e.getLength() for e in app):.0f}-{max(e.getLength() for e in app):.0f}',
                     inner_link_m=f'{min(e.getLength() for e in inner):.0f}' if inner else '-',
                     demand_veh_h=round(demand)))
pd.DataFrame(plans).to_csv(OUT / 'webster_plans.csv', index=False)
pd.DataFrame(nets).to_csv(OUT / 'networks.csv', index=False)
print(pd.DataFrame(nets).to_string(index=False)); print(pd.DataFrame(plans).to_string(index=False))
