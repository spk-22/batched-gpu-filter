import json, os, subprocess, glob
import numpy as np
from PIL import Image

# 1. Extract ID 77 into single-component fleet JSON
with open("pf-fleet/fleet/fleet_100.json") as f:
    d100 = json.load(f)
sub = dict(d100)
sub["fleet_size"] = 1
sub["components"] = [c for c in d100["components"] if c["id"] == 77]
tmp_fleet = "pf-fleet/cpu/tmp_id77.json"
with open(tmp_fleet, "w") as f:
    json.dump(sub, f)

cpu_p, gpu_p = [], []
for s in range(1, 11):
    seed_cpu = 1337 + s * 1000
    seed_gpu = 42 + s * 1000
    subprocess.run(["pf-fleet/cpu/pf_cpu.exe", "--fleet", tmp_fleet, "--Nx", "300", "--Nu", "20", "--threads", "4", "--seed", str(seed_cpu), "--output", "pf-fleet/cpu/tmp_id77_cpu.json"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["pf-fleet/gpu/gpu_engine.exe", "--fleet", tmp_fleet, "--Nx", "300", "--Nu", "20", "--mapping", "M1", "--seed", str(seed_gpu), "--output", "pf-fleet/gpu/tmp_id77_gpu.json"], check=True, stdout=subprocess.DEVNULL)
    cpu_p.append(json.load(open("pf-fleet/cpu/tmp_id77_cpu.json"))["results"][0]["P_hat"])
    gpu_p.append(json.load(open("pf-fleet/gpu/tmp_id77_gpu.json"))["results"][0]["P_hat"])

for f_rm in [tmp_fleet, "pf-fleet/cpu/tmp_id77_cpu.json", "pf-fleet/gpu/tmp_id77_gpu.json"]:
    if os.path.exists(f_rm):
        os.remove(f_rm)

print("ID 77 CPU 10 seeds P_hat:", [round(x, 4) for x in cpu_p])
print(f"ID 77 CPU mean +/- std: {np.mean(cpu_p):.4f} +/- {np.std(cpu_p, ddof=1):.4f}, range=[{min(cpu_p):.4f}, {max(cpu_p):.4f}]")
print("ID 77 GPU 10 seeds P_hat:", [round(x, 4) for x in gpu_p])
print(f"ID 77 GPU mean +/- std: {np.mean(gpu_p):.4f} +/- {np.std(gpu_p, ddof=1):.4f}, range=[{min(gpu_p):.4f}, {max(gpu_p):.4f}]")

# 2. Export all plots to fallback PDF
pngs = sorted(glob.glob("pf-fleet/plots/*.png"))
if pngs:
    imgs = [Image.open(p).convert("RGB") for p in pngs]
    pdf_out = "pf-fleet/plots/all_plots_fallback.pdf"
    imgs[0].save(pdf_out, save_all=True, append_images=imgs[1:])
    print(f"Exported {len(pngs)} plots to {pdf_out}")
