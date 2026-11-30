import glob
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

pngs = sorted(glob.glob("pf-fleet/plots/*.png"))
pdf_out = "pf-fleet/plots/all_plots_fallback.pdf"
with PdfPages(pdf_out) as pdf:
    for p in pngs:
        img = mpimg.imread(p)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(p, fontsize=9)
        plt.tight_layout()
        pdf.savefig(fig, dpi=150)
        plt.close(fig)
print(f"Exported {len(pngs)} plots to {pdf_out}")
