import json, os, subprocess

with open("pf-fleet/fleet/fleet_100.json") as f:
    d100 = json.load(f)
sub = dict(d100)
sub["fleet_size"] = 1
sub["components"] = [c for c in d100["components"] if c["id"] == 77]
tmp_f = "pf-fleet/cpu/tmp_id77_ref.json"
with open(tmp_f, "w") as f:
    json.dump(sub, f)

# Large-sample reference: Nx=20000, Nu=100
subprocess.run(["pf-fleet/cpu/pf_cpu.exe", "--fleet", tmp_f, "--Nx", "20000", "--Nu", "100", "--threads", "8", "--seed", "1337", "--output", "pf-fleet/cpu/tmp_id77_ref_out.json"], check=True)
ref = json.load(open("pf-fleet/cpu/tmp_id77_ref_out.json"))["results"][0]
print(f"ID 77 Reference (Nx=20000, Nu=100, seed=1337): P_hat={ref['P_hat']:.6f}, SE_cluster={ref['SE_cluster']:.6f}, med_rul={ref['median_rul']}")

# Default seed=1337 at Nx=300, Nu=20 on CPU and seed=42 on GPU sim
subprocess.run(["pf-fleet/cpu/pf_cpu.exe", "--fleet", tmp_f, "--Nx", "300", "--Nu", "20", "--threads", "4", "--seed", "1337", "--output", "pf-fleet/cpu/tmp_id77_def_c.json"], check=True, stdout=subprocess.DEVNULL)
subprocess.run(["pf-fleet/gpu/gpu_engine.exe", "--fleet", tmp_f, "--Nx", "300", "--Nu", "20", "--mapping", "M1", "--seed", "42", "--output", "pf-fleet/gpu/tmp_id77_def_g.json"], check=True, stdout=subprocess.DEVNULL)
dc = json.load(open("pf-fleet/cpu/tmp_id77_def_c.json"))["results"][0]
dg = json.load(open("pf-fleet/gpu/tmp_id77_def_g.json"))["results"][0]
print(f"ID 77 CPU (Nx=300, Nu=20, seed=1337): P_hat={dc['P_hat']:.6f}, med_rul={dc['median_rul']}")
print(f"ID 77 GPU sim (Nx=300, Nu=20, seed=42): P_hat={dg['P_hat']:.6f}, med_rul={dg['median_rul']}")

for fn in [tmp_f, "pf-fleet/cpu/tmp_id77_ref_out.json", "pf-fleet/cpu/tmp_id77_def_c.json", "pf-fleet/gpu/tmp_id77_def_g.json"]:
    if os.path.exists(fn):
        os.remove(fn)
