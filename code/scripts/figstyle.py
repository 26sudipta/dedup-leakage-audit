"""Shared look for the paper's figures (section 6 of the 6-page plan: colour-blind-safe colours, the same
scales across panels, intervals on every point, axes in words with units)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito colours, which stay distinct under the common colour-vision deficiencies
DIFFICULTY_COLOUR = {"easy": "#0072B2", "random": "#7F7F7F", "hard": "#D55E00"}
NATURAL_COLOUR = "#000000"
LEARNER_COLOUR = {"1nn": "#E69F00", "linear": "#56B4E9", "ft_std": "#009E73", "ft_mem": "#CC79A7"}
LEARNER_MARKER = {"1nn": "o", "linear": "s", "ft_std": "^", "ft_mem": "D"}
LEARNER_NAME = {"1nn": "1-NN", "linear": "Linear probe", "ft_std": "FT-std", "ft_mem": "FT-mem"}
COLUMN_WIDTH = 3.5  # inches, IEEE two-column


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral"],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "legend.fontsize": 6,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6, "lines.linewidth": 0.9,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "errorbar.capsize": 0,
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,  # STIX ships with matplotlib and matches Times; TrueType, so no Type 3 fonts (T57)
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def save(fig, stem, root):
    """figures/final/<stem>.pdf for the paper and figures/drafts/<stem>.png to look at."""
    (root / "figures/final").mkdir(parents=True, exist_ok=True)
    (root / "figures/drafts").mkdir(parents=True, exist_ok=True)
    fig.savefig(root / f"figures/final/{stem}.pdf")
    fig.savefig(root / f"figures/drafts/{stem}.png", dpi=300)
    plt.close(fig)
