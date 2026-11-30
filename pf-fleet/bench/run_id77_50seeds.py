import json, os, subprocess
import numpy as np

with open("pf-fleet/fleet/fleet_100.json") as f:
    d100 = json.load(f)
sub = dict(d100)
sub["fleet_size"] = 1
sub["components"] = [c for c in d100["components"] if c["id"] == 77]
tmp_f = "pf-fleet/cpu/tmp_id77_50.json"
with open(tmp_f, "w") as f:
    json.dump(sub, f)

# 1. 50 seeds on CPU (s=0 is exact default seed 1337)
p50 = []
for s in range(50):
    seed_val = 1337 + s * 1000
    out_f = "pf-fleet/cpu/tmp_id77_50_out.json"
    subprocess.run(["pf-fleet/cpu/pf_cpu.exe", "--fleet", tmp_f, "--Nx", "300", "--Nu", "20", "--threads", "4", "--seed", str(seed_val), "--output", out_f], check=True, stdout=subprocess.DEVNULL)
    p50.append(json.load(open(out_f))["results"][0]["P_hat"])

p50 = np.array(p50)
print(f"50 seeds (seed[0]=1337 -> {p50[0]:.6f}):")
print(f"  mean={np.mean(p50):.4f}, std={np.std(p50, ddof=1):.4f}, min={np.min(p50):.4f}, max={np.max(p50):.4f}")
print(f"  rank of seed 1337 ({p50[0]:.4f}): {int(np.sum(p50 >= p50[0]))} / 50 (>= {p50[0]:.4f})")
print(f"  top 5 values: {[round(float(x), 4) for x in np.sort(p50)[-5:]]}")

# 2. 3-seed Reference (Nx=20000, Nu=100)
ref_p = []
for seed_val in [1337, 2337, 3337]:
    out_f = "pf-fleet/cpu/tmp_id77_ref3.json"
    subprocess.run(["pf-fleet/cpu/pf_cpu.exe", "--fleet", tmp_f, "--Nx", "20000", "--Nu", "100", "--threads", "8", "--seed", str(seed_val), "--output", out_f], check=True, stdout=subprocess.DEVNULL)
    ref_p.append(json.load(open(out_f))["results"][0]["P_hat"])

print(f"3-seed Reference (Nx=20000, Nu=100): {[round(float(x), 6) for x in ref_p]} -> mean={np.mean(ref_p):.6f}, std={np.std(ref_p, ddof=1):.6f}")

for fn in [tmp_f, "pf-fleet/cpu/tmp_id77_50_out.json", "pf-fleet/cpu/tmp_id77_ref3.json"]:
    if os.path.exists(fn):
        os.remove(fn)
