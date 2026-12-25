import sys, json
sys.path.insert(0, '.')
import sim  # reruns the B=1000/4000 part too (cheap); then B=10000
r = [sim.run(400, 10000, 1300 + i) for i in range(2)]
o = json.load(open('out_sim.json')); o['rate_400cases_B10000'] = r
json.dump(o, open('out_sim.json', 'w'), indent=1); print(r)
