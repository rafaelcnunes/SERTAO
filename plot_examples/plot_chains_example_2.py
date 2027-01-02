import numpy as np
import matplotlib.pyplot as plt
from getdist import loadMCSamples, plots

def load_samples_with_omegam(path):
    """
    Carrega chains do GetDist, com Omega_m (cadeias antigas não o contêm).
    """
    samples = loadMCSamples(path)
    if samples.getParamNames().hasParam('Omega_m'):
        return samples

    p = samples.getParams()
    Omega_m = p.Omega_cdm + p.Omega_b

    samples.addDerived(
        Omega_m,
        name='Omega_m',
        label=r'\Omega_m'
    )

    return samples


# ============================================================
# Cadeias a carregar: legenda -> raiz dos arquivos
#
# Estas são geradas por configs/examples/, por exemplo:
#   mpirun -np 4 python run.py configs/examples/bao_desi.yaml
# ============================================================

CHAINS = {
    r'PP&SH0ES + BAO + BBN': 'chains/LCDM_pantheon_plus_shoes',
    r'BAO + BBN':            'chains/LCDM_bao_desi',
    r'CMB + BAO':            'chains/LCDM_cmb',
}
COLORS = ['green', 'black', 'blue']

samples = {label: load_samples_with_omegam(root)
           for label, root in CHAINS.items()}

# ============================================================
# Parâmetros a plotar (M_B só existe nas cadeias com Pantheon+)
# ============================================================

params_to_plot = [
    'Omega_m',
    'H0',
    'M_B',
]
params_to_plot = [p for p in params_to_plot
                  if any(s.getParamNames().hasParam(p) for s in samples.values())]


# ============================================================
# Configuração do plot
# ============================================================

g = plots.get_subplot_plotter()

g.settings.alpha_filled_add = 0.5
g.settings.title_limit_fontsize = 14
g.settings.figure_legend_frame = False
g.settings.legend_fontsize = 14
g.settings.axes_labelsize = 16


# ============================================================
# Triangle plot
# ============================================================

g.triangle_plot(
    list(samples.values()),
    params_to_plot,
    contour_colors=COLORS,      # 1D e 2D ('colors' só pinta os contornos)
    filled=True,
    legend_labels=list(samples),
    legend_loc='upper right'
)


# ============================================================
# Estatísticas
# ============================================================

for label, s in samples.items():
    print(f"\n{label}")

    # GetDist guarda -ln L
    print("  chi2_min =", 2.0 * np.min(s.loglikes))

    # Gelman–Rubin (R - 1), somente se houver múltiplas cadeias
    if len(s.chain_offsets) > 2:
        print("  Gelman–Rubin R-1 =", s.getGelmanRubin())

    # Tabela LaTeX, limites de 68%
    print(s.getTable(limit=1).tableTex())


# ============================================================
# Mostrar figura
# ============================================================

plt.show()
