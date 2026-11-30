import json, os, subprocess
import pandas as pd

with open("pf-fleet/fleet/fleet_100.json") as f:
    d100 = json.load(f)
sub = dict(d100)
sub["fleet_size"] = 1
sub["components"] = [c for c in d100["components"] if c["id"] == 77]
tmp_f = "pf-fleet/cpu/tmp_id77_save.json"
with open(tmp_f, "w") as f:
    json.dump(sub, f)

rows = []
for s in range(50):
    seed_val = 1337 + s * 1000
    out_f = "pf-fleet/cpu/tmp_id77_save_out.json"
    subprocess.run(["pf-fleet/cpu/pf_cpu.exe", "--fleet", tmp_f, "--Nx", "300", "--Nu", "20", "--threads", "4", "--seed", str(seed_val), "--output", out_f], check=True, stdout=subprocess.DEVNULL)
    r = json.load(open(out_f))["results"][0]
    rows.append({"seed": seed_val, "P_hat": r["P_hat"], "median_rul": r["median_rul"]})

for fn in [tmp_f, "pf-fleet/cpu/tmp_id77_save_out.json"]:
    if os.path.exists(fn):
        os.remove(fn)

pd.DataFrame(rows).to_csv("pf-fleet/bench/id77_50seeds.csv", index=False)
print("Saved pf-fleet/bench/id77_50seeds.csv (50 rows)")
