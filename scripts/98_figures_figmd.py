#!/usr/bin/env python3
"""DsuzINV script 98: Fig 1-4 and S1, S3, S4 and S5 Figs of the manuscript.

Every value is read from the result files of the analysis scripts, with the functions and assertions of script 50.
Style and the category-to-color mapping: scripts/figmd_style.py. Fig 1B: In(X)A of the Yantai assembly is shown as
ancestral with an asterisk for its additional 0.6-Mb rearrangement (yantai_xa_ancestral).

Output names (name in the code -> manuscript figure -> file in results/figures):
  Fig1 -> Fig 1 -> DsuzINV_Fig1      Fig4 -> Fig 2 -> DsuzINV_Fig2
  Fig5 -> Fig 3 -> DsuzINV_Fig3      Fig6 -> Fig 4 -> DsuzINV_Fig4
  Fig2 -> S1 Fig -> DsuzINV_FigS1    FigS2 -> S3 Fig -> DsuzINV_FigS3
  Fig3 -> S4 Fig -> DsuzINV_FigS4    FigS3 -> S5 Fig -> DsuzINV_FigS5

Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/98_figures_figmd.py [fig1 ...]
(function names as in the first column, in lower case: fig1, fig4, ...). Seed for horizontal jitter: 20261115.
Software:
Python 3.9.6, matplotlib 3.4.2, numpy 1.21.1, pandas 1.3.1 (env jupyter-ml).
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location('s50', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                   '50_figures.py'))
s50 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s50)
import figmd_style as st  # noqa: E402
from figmd_style import (ANC, DER, HET, NA, BLACK, GREY, MID, PALE, SEQ, FS_ID, FS_KEY, FS_NOTE,  # noqa: E402
                         FS_TICK, FS_AXIS, LW_DATA, LW_ERR, LW_REF, Canvas, ref_h, ref_v, mean_line)
from figmd_style import FOCAL, TEAL, PURPLE, text_on  # noqa: E402
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrow, Rectangle  # noqa: E402

P, RES = s50.P, s50.RES
FIG = os.path.join(RES, 'figures')
PREFIX = 'DsuzINV_'
NEWNAME = {'Fig1': 'Fig1', 'Fig4': 'Fig2', 'Fig5': 'Fig3', 'Fig6': 'Fig4', 'Fig2': 'FigS1', 'FigS2': 'FigS3',
           'Fig3': 'FigS4', 'FigS3': 'FigS5'}
INVS = s50.INVS
CMAP = LinearSegmentedColormap.from_list('prism_purple', SEQ)


def stem(name):
    return os.path.join(FIG, PREFIX + NEWNAME[name])


def key_handles(items, kind='o', ms=3.5):
    """Legend handles: (label, colour) -> filled markers without border, or lines (kind='line')."""
    if kind == 'line':
        return [Line2D([], [], color=c, lw=LW_DATA) for _, c in items], [l_ for l_, _ in items]
    return ([Line2D([], [], marker=kind, ls='', color=c, ms=ms, mew=0) for _, c in items],
            [l_ for l_, _ in items])


# ================================================================ Fig 1
def yantai_xa_ancestral():
    """Check in the alignment that the Yantai assembly carries both ancestral junctions of In(X)A.

    Script 27 calls this inversion 'unresolved' because it compares the sequence 5-100 kb on the two sides of each
    breakpoint, and an additional inversion in the Yantai assembly includes the left (A-C) junction. Here the junctions
    are read directly: blocks (MAPQ >= 20, >= 50 kb) whose ends lie within 5 kb of the breakpoints must be neighbours on
    the Yantai sequence (<= 5 kb apart): the sequence left of 17.94 Mb (A) next to the sequence left of 21.88 Mb (C),
    and the sequence right of 17.94 Mb (B) next to the sequence right of 21.88 Mb (D). Returns the size (Mb, IsoJpt1.0)
    of the additional inversion."""
    t = pd.read_csv(os.path.join(P, 'asm', 'IsoJpt_vs_Yantai.paf'), sep='\t', header=None, usecols=range(12))
    t = t[(t[0] == 'NC_092084.1') & (t[11] >= 20) & (t[3] - t[2] >= 50_000)]
    t = t[t[5] == t.groupby(5)[10].sum().idxmax()]

    def end(q_end, side):
        """Target coordinate of the block end at IsoJpt1.0 position q_end (Mb); side: which end of the block."""
        col = 3 if side == 'right' else 2
        b = t[(t[col] - q_end * 1e6).abs() <= 5_000]
        assert len(b) == 1, (q_end, side, len(b))
        b = b.iloc[0]
        return b[8] if (b[4] == '+') == (side == 'right') else b[7]

    ac = abs(end(17.9395, 'right') - end(21.8804, 'right'))
    bd = abs(end(17.9424, 'left') - end(21.8831, 'left'))
    assert ac <= 5_000 and bd <= 5_000, (ac, bd)
    a = t[(t[3] - 17.9395e6).abs() <= 5_000].iloc[0]
    c = t[(t[3] - 21.8804e6).abs() <= 5_000].iloc[0]
    size = (a[3] - a[2] + c[3] - c[2]) / 1e6
    print('Yantai In(X)A: ancestral junctions A-C (gap %d bp) and B-D (gap %d bp) present; additional inversion of '
          '%.2f Mb (%.2f Mb outside and %.2f Mb inside In(X)A)' % (ac, bd, size, (a[3] - a[2]) / 1e6, (c[3] - c[2]) / 1e6))
    return size


def fig1():
    fai = pd.read_csv(os.path.join(P, 'data', 'ref', 'IsoJpt1.0.fa.fai'), sep='\t', header=None, index_col=0)[1]
    chroms = [('2L', 'NC_092080.1'), ('2R', 'NC_092081.1'), ('3', 'NC_092082.1'), ('X', 'NC_092084.1')]
    inv = {'In(2R)A': ('NC_092081.1', 7.41, 17.59), 'In(3R)A': ('NC_092082.1', 70.69, 77.06),
           'In(3R)B': ('NC_092082.1', 83.51, 87.75), 'In(X)A': ('NC_092084.1', 17.94, 21.88)}
    c = Canvas(7.0, 5.15)
    X0 = 0.5                                          # left edge of the plot boxes of row C
    SQ, GAP = 1.25, 0.5
    right = X0 + 4 * SQ + 3 * GAP
    # A: chromosomes, drawn to scale (diagram: no box)
    ax = c.ax(X0, 0.25, right - X0, 1.0, box=False)
    xmax = 96.0
    for i, (lab, ch) in enumerate(chroms):
        L = fai[ch] / 1e6
        y = len(chroms) - 1 - i
        ax.add_patch(Rectangle((0, y - 0.17), L, 0.34, fc=PALE, ec=BLACK, lw=LW_REF))
        ax.text(-1.2, y, lab, ha='right', va='center', fontsize=FS_KEY)
        for n, (cc, a, b) in inv.items():
            if cc == ch:
                ax.add_patch(Rectangle((a, y - 0.17), b - a, 0.34, fc=TEAL, ec=BLACK, lw=LW_REF))
                ax.text((a + b) / 2, y + 0.26, n, ha='center', va='bottom', fontsize=FS_KEY)
    ax.plot([xmax - 10, xmax], [-0.75, -0.75], color=BLACK, lw=LW_DATA, solid_capstyle='butt')
    ax.text(xmax - 5, -0.9, '10 Mb', ha='center', va='top', fontsize=FS_NOTE)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-1.15, len(chroms) - 0.35)
    # B: gene order in each assembly (diagram: no box)
    a1 = pd.read_csv(os.path.join(RES, 'DsuzINV_assembly_arrangements.tsv'), sep='\t')
    a2 = pd.read_csv(os.path.join(RES, 'DsuzINV_hifiasm_arrangements.tsv'), sep='\t')
    labmap = {'2R 7.41-17.59': 'In(2R)A', '3 70.69-77.06': 'In(3R)A', '3 83.51-87.75': 'In(3R)B',
              'X 17.94-21.88': 'In(X)A'}
    rows = [('IsoJpt1.0 (Japan)', None), ('RU_1.0 (strain WT10)', 'RU_1.0 (control)'),
            ('Yantai (China)', 'China Yantai GCA_050084665.1'),
            ('UK, primary', 'UK idDroSuzu1.1 primary GCA_986694505.1'),
            ('UK, alternate', 'UK idDroSuzu1.1 alternate GCA_986694565.1'),
            ('Romania', 'Romania GB-ls-coga4 GCA_037074645.2'),
            ('IsoJpt1.0 line, hap. 1', 'hifiasm IsoJap hap1'), ('IsoJpt1.0 line, hap. 2', 'hifiasm IsoJap hap2')]
    A = pd.concat([a1, a2])
    CW, RH = 0.5, 0.17                                # cell width and row height (inches)
    BX, BT = X0 + 1.05, 1.75                          # grid left edge and top
    bx = c.ax(BX, BT, 4 * CW, len(rows) * RH, box=False)
    for i, (lab, key) in enumerate(rows):
        y = len(rows) - 1 - i
        bx.text(-0.12, y, lab, ha='right', va='center', fontsize=FS_KEY)
        for j, n in enumerate(INVS):
            if key is None:
                pol = 'ancestral' if n == 'In(3R)B' else 'derived'
            else:
                r = A[(A.assembly == key) & (A.inversion.map(labmap) == n)]
                assert len(r) == 1, (key, n)
                v = r.arrangement_polarity.iloc[0]
                pol = v if isinstance(v, str) else 'unresolved'
            star = ''
            if lab == 'Yantai (China)' and n == 'In(X)A':
                assert pol == 'unresolved' and 0.55 <= yantai_xa_ancestral() < 0.65
                pol, star = 'ancestral', '*'
            col = {'derived': DER, 'ancestral': ANC}.get(pol, NA)
            txt = {'derived': 'D', 'ancestral': 'A'}.get(pol, '–') + star
            bx.add_patch(Rectangle((j + 0.05, y - 0.42), 0.9, 0.84, fc=col, ec='none'))
            bx.text(j + 0.5, y, txt, ha='center', va='center', fontsize=FS_NOTE, color=text_on(col))
    for j, n in enumerate(INVS):
        bx.text(j + 0.5, len(rows) - 0.4, n, ha='center', va='bottom', fontsize=FS_KEY)
    bx.set_xlim(0, 4)
    bx.set_ylim(-0.5, len(rows) - 0.5)
    # key for B, to the right of the grid
    kx, ky = BX + 4 * CW + 0.35, BT + 0.25
    for k, (col, t, lab) in enumerate([(DER, 'D', 'derived order'), (ANC, 'A', 'ancestral order'),
                                       (NA, '–', 'not resolved')]):
        kax = c.ax(kx, ky + k * 0.22 - 0.07, 0.13, 0.13, box=False)
        kax.add_patch(Rectangle((0, 0), 1, 1, fc=col, ec='none'))
        kax.text(0.5, 0.5, t, ha='center', va='center', fontsize=FS_NOTE, color=text_on(col))
        kax.set_xlim(0, 1)
        kax.set_ylim(0, 1)
        c.text(kx + 0.2, ky + k * 0.22 + 0.025, lab, fontsize=FS_KEY)
    c.text(kx + 0.065, ky + 3 * 0.22 + 0.04, '*', fontsize=FS_KEY, ha='center')
    c.text(kx + 0.2, ky + 3 * 0.22 + 0.025, 'with an additional 0.6-Mb rearrangement', fontsize=FS_KEY)
    # C: dot plots (square boxes)
    specs = [('In(2R)A', 'Yantai', 'NC_092081.1', 4.5, 20.5), ('In(3R)A', 'Yantai', 'NC_092082.1', 67.5, 80.0),
             ('In(3R)B', 'UKpri', 'NC_092082.1', 80.5, 90.8), ('In(X)A', 'Yantai', 'NC_092084.1', 15.0, 24.5)]
    tname = {'Yantai': 'Yantai (Mb)', 'UKpri': 'UK primary (Mb)'}
    CT = 3.55
    axC = []
    for k, (n, asm, ch, lo, hi) in enumerate(specs):
        ax = c.ax(X0 + k * (SQ + GAP), CT, SQ, SQ)
        axC.append(ax)
        t = pd.read_csv(os.path.join(P, 'asm', f'IsoJpt_vs_{asm}.paf'), sep='\t', header=None, usecols=range(12))
        t = t[(t[0] == ch) & (t[11] >= 20) & ((t[3] - t[2]) >= 20_000) & (t[3] > lo * 1e6) & (t[2] < hi * 1e6)]
        tgt = t.groupby(5)[10].sum().idxmax()         # target sequence with most aligned bases in the window
        t = t[t[5] == tgt]
        major = t.groupby(4)[10].sum().idxmax()
        for r in t.itertuples():
            x0, x1 = r[3] / 1e6, r[4] / 1e6
            y0, y1 = (r[8] / 1e6, r[9] / 1e6) if r[5] == '+' else (r[9] / 1e6, r[8] / 1e6)
            ax.plot([x0, x1], [y0, y1], color=BLACK if r[5] != major else MID, lw=LW_DATA,
                    solid_capstyle='butt')
        _, a, b = inv[n]
        for v in (a, b):
            ref_v(ax, v, zorder=0)
        ax.set_xlim(lo, hi)
        ax.locator_params(nbins=4)
        ax.set_xlabel('IsoJpt1.0 (Mb)')
        ax.set_ylabel(tname[asm])
        c.text(X0 + k * (SQ + GAP), CT - 0.06, n, fontsize=FS_ID)
    xl = c.ylabel_left(axC) - 0.05
    c.letter('A', xl, 0.2)
    c.letter('B', xl, BT - 0.2)
    c.letter('C', xl, CT - 0.06)
    legend = """Manuscript figure: Fig 1 (legend in the manuscript).

Sources: data/ref/IsoJpt1.0.fa.fai; results/DsuzINV_assembly_arrangements.tsv; results/DsuzINV_hifiasm_arrangements.tsv; asm/IsoJpt_vs_{Yantai,UKpri}.paf (minimap2 asm5)."""
    st.save(c.fig, stem('Fig1'), legend)


# ================================================================ Fig 2
C_TE74, C_TE09 = PURPLE, BLACK              # the two parts of the junction element (Fig 2 only)


def fig2():
    R = pd.read_csv(os.path.join(RES, 'DsuzINV_junction_repeats.tsv'), sep='\t')
    B = pd.read_csv(os.path.join(RES, 'DsuzINV_breakpoint_genes.tsv'), sep='\t')
    c = Canvas(7.0, 3.3)
    # A: the six derived junctions of IsoJpt1.0 on one common scale (diagram: no box)
    der = B[(B.assembly == 'IsoJpt1.0') & (B.arrangement == 'derived')]
    assert len(der) == 6
    AX0, AW, TOP0, TH = 0.3, 3.55, 0.45, 0.4         # left, width, first track top, track pitch (inches)
    XL = (-900, 6700)
    for i, r in enumerate(der.itertuples()):
        top = TOP0 + i * TH
        c.text(AX0, top + 0.05, f'{r.inversion}, derived junction {r.junction} ({r.width / 1000:.1f} kb)',
               fontsize=FS_NOTE)
        ax = c.ax(AX0, top + 0.09, AW, 0.24, box=False)
        ax.add_patch(Rectangle((0, -0.5), r.end - r.start, 1.0, fc=PALE, ec='none'))
        ax.plot(XL, [0, 0], color=MID, lw=LW_REF, zorder=1)
        rr = R[(R.chrom == r.chrom) & (R.end > r.start + XL[0]) & (R.start < r.start + XL[1])]
        for q in rr.itertuples():
            col = {'TE01374': C_TE74, 'TE01209': C_TE09}.get(q.repeat, MID)
            x0, x1 = q.start - r.start, q.end - r.start
            y = 0.22 if q.strand == '+' else -0.22
            L = x1 - x0
            hl = min(150, L * 0.4)
            if q.strand == '+':
                ax.add_patch(FancyArrow(x0, y, L, 0, width=0.3, head_width=0.3, head_length=hl,
                                        length_includes_head=True, color=col, lw=0, zorder=2))
            else:
                ax.add_patch(FancyArrow(x1, y, -L, 0, width=0.3, head_width=0.3, head_length=hl,
                                        length_includes_head=True, color=col, lw=0, zorder=2))
        ax.set_xlim(*XL)
        ax.set_ylim(-0.5, 0.5)
    # scale bar and key
    sb = c.ax(AX0, TOP0 + 6 * TH + 0.02, AW, 0.12, box=False)
    sb.plot([XL[1] - 1000, XL[1]], [0.5, 0.5], color=BLACK, lw=LW_DATA, solid_capstyle='butt')
    sb.text(XL[1] - 500, 0.0, '1 kb', ha='center', va='top', fontsize=FS_NOTE)
    sb.set_xlim(*XL)
    sb.set_ylim(-1, 1)
    kx, ktop = AX0, TOP0 + 6 * TH + 0.08
    for lab, col in (('TE01374', C_TE74), ('TE01209', C_TE09), ('other repeats', MID)):
        kax = c.ax(kx, ktop, 0.16, 0.08, box=False)
        kax.add_patch(FancyArrow(0, 0, 1, 0, width=0.8, head_width=0.8, head_length=0.4,
                                 length_includes_head=True, color=col, lw=0))
        kax.set_xlim(0, 1)
        kax.set_ylim(-0.5, 0.5)
        c.text(kx + 0.21, ktop + 0.075, lab, fontsize=FS_KEY)
        kx += 0.21 + 0.07 * len(lab) + 0.15
    # B: distance from each ancestral breakpoint to the nearest gene start (log scale)
    anc = B[B.arrangement == 'ancestral'].copy()
    assert len(anc) == 6
    anc['lab'] = [f'{r.inversion} {r.junction}' for r in anc.itertuples()]
    BX, BT, BW, BH = 4.85, 0.45, 2.05, 2.25
    ax = c.ax(BX, BT, BW, BH)
    y = np.arange(len(anc))[::-1]
    d = anc.nearest_start_dist.values.astype(float)
    inside = anc.overlapping.notna().values          # In(3R)B: Hmt-1 5' UTR exon, Rlb1 intron
    counted = (~inside) & (d <= 5000)
    assert counted.sum() == 4
    ax.hlines(y, 1, np.maximum(d, 1), color=MID, lw=LW_DATA, zorder=2)
    ax.scatter(np.maximum(d, 1)[counted], y[counted], s=14, c=BLACK, lw=0, zorder=3)
    ax.scatter(np.maximum(d, 1)[~counted], y[~counted], s=14, c=MID, lw=0, zorder=3)
    ax.set_xscale('log')
    ax.set_xlim(0.7, 4e4)
    gl = [(ax.text(1.0, yy + 0.2, g, va='bottom', ha='left', fontsize=FS_NOTE, style='italic'), yy, dd)
          for yy, dd, g in zip(y, d, anc.nearest_start_gene)]
    c.fig.canvas.draw()
    rend = c.fig.canvas.get_renderer()
    for t_, yy, dd in gl:                            # distance in plain text right after the italic gene name
        x1 = ax.transData.inverted().transform((t_.get_window_extent(rend).x1, 0))[0]
        ax.text(x1, yy + 0.2, f' ({dd:.0f} bp)', va='bottom', ha='left', fontsize=FS_NOTE)
    ax.set_xticks([1, 10, 100, 1000, 10000])
    ax.set_xticklabels(['1', '10', '100', '1,000', '10,000'])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ref_v(ax, 5000)
    ax.text(5000, len(anc) - 0.35, '5 kb', ha='center', va='bottom', fontsize=FS_NOTE)
    ax.set_yticks(y)
    ax.set_yticklabels(anc.lab)
    ax.set_ylim(-0.7, len(anc) - 0.4)
    ax.set_xlabel('Distance to the nearest gene start (bp)')
    h, l_ = key_handles([('upstream of a gene, outside genes', BLACK), ("inside the 5' end of a gene", MID)])
    c.fig.legend(h, l_, loc='upper left', bbox_to_anchor=((BX - 0.05) / c.w, 1 - (BT + BH + 0.42) / c.h),
                 ncol=1, borderaxespad=0, handletextpad=0.2, labelspacing=0.3)
    xl = AX0 - 0.05
    c.letter('A', xl, 0.17)
    c.letter('B', c.ylabel_left([ax]) - 0.05, 0.17)
    legend = """Manuscript figure: S1 Fig (legend in the manuscript).

Sources: results/DsuzINV_junction_repeats.tsv (RepeatMasker, IsoJpt1.0); results/DsuzINV_breakpoint_genes.tsv and .log (permutation test)."""
    st.save(c.fig, stem('Fig2'), legend)


# ================================================================ Fig 3
def heatmap(c, x, top, M, cw, rh, vmax, fmt, dark):
    """Cells of M (rows top to bottom) with their values (6 pt); returns the axes."""
    ax = c.ax(x, top, M.shape[1] * cw, M.shape[0] * rh)
    st.closed_axes(ax)                               # thin frame bounds the near-white cells; no tick marks
    ax.tick_params(length=0)
    ax.pcolormesh(np.arange(M.shape[1] + 1) - 0.5, np.arange(M.shape[0] + 1) - 0.5, np.ma.masked_invalid(M),
                  cmap=CMAP, vmin=0, vmax=vmax, edgecolors='none', rasterized=False)
    ax.set_ylim(M.shape[0] - 0.5, -0.5)
    ax.set_xlim(-0.5, M.shape[1] - 0.5)
    for (i, j), z in np.ndenumerate(M):
        if np.isfinite(z):
            ax.text(j, i, fmt(z), ha='center', va='center', fontsize=FS_NOTE,
                    color=text_on(mpl.colors.to_hex(CMAP(min(z / vmax, 1.0)))))
    return ax


def colour_scale(c, x, top, h, vmax, ticks, labels, label, extend='neither'):
    import matplotlib as mpl
    cax = c.ax(x, top, 0.08, h)
    cb = c.fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, vmax), cmap=CMAP), cax=cax,
                        extend=extend)
    cb.outline.set_linewidth(st.LW_BOX)
    cb.solids.set_rasterized(False)                  # matplotlib rasterizes scales with >= 50 steps
    cb.set_ticks(ticks)
    cb.set_ticklabels(labels)
    cax.tick_params(length=st.TICK_LEN, width=st.LW_TICK, labelsize=FS_TICK, pad=st.TICK_PAD)
    cb.set_label(label, fontsize=FS_KEY, labelpad=0.05 * 72)
    return cax


def fig3():
    ns = s50.s45()
    runs, lew, main, S = ns['flies']()
    tab = ns['calls_table']()
    region = pd.Series({r: (S.loc[r, 'population'] if r in S.index else 'China_Chengdu') for r in runs})
    asia = region.str.contains('Korea|Ehime|Japan|China').values
    C5 = pd.read_csv(os.path.join(RES, 'DsuzINV_phase1_C5.tsv'), sep='\t')
    key = {'In(2R)A': 'In2RA', 'In(3R)A': 'In3RA', 'In(3R)B': 'In3RB', 'In(X)A': 'InXA'}
    vecs, vars_ = {}, {}
    for k in ['genome', 'genome_masked']:
        val, vec = np.linalg.eigh(np.loadtxt(os.path.join(P, 'genotypes', 'angsd', 'phase1', f'pca_{k}.cov')))
        o = np.argsort(val)[::-1][:6]
        vecs[k], vars_[k] = vec[:, o], val[o] / val.sum()
        for j in range(6):
            for n in INVS:
                y = tab[key[n]]['final'].values.astype(float)
                m = ~np.isnan(y)
                r2 = np.corrcoef(vecs[k][m, j], y[m])[0, 1] ** 2
                ref = C5[(C5.set == k) & (C5.pc == j + 1)][f'r2_{key[n]}'].iloc[0]
                assert abs(r2 - ref) < 1e-3, (k, j, n, r2, ref)
    # derived copies: IsoJpt1.0 (ref) is derived for In(2R)A, In(3R)A, In(X)A; RU_1.0-based alt for In(3R)B
    der = {n: (2 - tab[key[n]]['final'].values if n != 'In(3R)B' else tab[key[n]]['final'].values) for n in INVS}
    v = vecs['genome']
    c = Canvas(7.0, 4.25)
    X0, TOP1, TOP2 = 0.45, 0.3, 2.75
    BW, BH, BG = 1.25, 1.15, 0.42                      # row B boxes
    RIGHT = X0 + 4 * BW + 3 * BG
    # A: PC1 against PC2
    ax = c.ax(X0, TOP1, 2.5, 1.75)
    ax.scatter(v[~asia, 0], v[~asia, 1], s=6, c=MID, lw=0)
    ax.scatter(v[asia, 0], v[asia, 1], s=6, c=BLACK, lw=0)
    ax.set_xlabel(f'PC1 ({100 * vars_["genome"][0]:.1f}%)')
    ax.set_ylabel(f'PC2 ({100 * vars_["genome"][1]:.1f}%)')
    ax.set_xticks([])
    ax.set_yticks([])
    h, l_ = key_handles([('Asia', BLACK), ('Americas and Europe', MID)])
    ax.legend(h, l_, loc='upper left', handletextpad=0.2, labelspacing=0.3)
    axA = ax
    # C: r2 heatmaps (whole genome; inversions and 2 Mb on each side excluded) and colour scale
    CW, RH = 0.27, 0.25
    hx2 = RIGHT - 0.08 - 0.15 - 5 * CW
    hx1 = hx2 - 0.15 - 5 * CW
    for k2, (k, title) in enumerate([('genome', 'Whole genome'), ('genome_masked', 'Inversions ±2 Mb excluded')]):
        M = np.array([[C5[(C5.set == k) & (C5.pc == j + 1)][f'r2_{key[n]}'].iloc[0] for n in INVS]
                      + [C5[(C5.set == k) & (C5.pc == j + 1)]['r2_asia'].iloc[0]] for j in range(6)])
        hx = hx1 if k2 == 0 else hx2
        ax = heatmap(c, hx, TOP1, M, CW, RH, 0.5, lambda z: f'{z:.2f}', 0.27)
        ax.set_xticks(range(5))
        ax.set_xticklabels(INVS + ['Asia'], rotation=90)
        ax.set_yticks(range(6))
        ax.set_yticklabels([f'PC{j + 1}' for j in range(6)] if k2 == 0 else [])
        c.text(hx, TOP1 - 0.06, title, fontsize=FS_ID)
        if k2 == 0:
            axC = ax
    colour_scale(c, RIGHT - 0.08, TOP1 + 0.25, 1.0, 0.5, [0, 0.25, 0.5], ['0', '0.25', '≥ 0.5'], 'r²')
    # B: PC3-PC6 against derived copies of one inversion (jitter, mean line)
    rng = np.random.default_rng(20261115)
    pairs = [(2, 'In(3R)B'), (3, 'In(2R)A'), (4, 'In(3R)A'), (5, 'In(X)A')]
    axB = []
    for i, (j, n) in enumerate(pairs):
        x = X0 + i * (BW + BG)
        ax = c.ax(x, TOP2, BW, BH)
        axB.append(ax)
        y = der[n]
        for g, col in zip([0, 1, 2], [ANC, HET, DER]):
            m = y == g
            ax.scatter(g + rng.uniform(-0.18, 0.18, m.sum()), v[m, j], s=4, c=col, lw=0, zorder=3)
            mean_line(ax, g, v[m, j].mean())
        r2 = C5[(C5.set == 'genome') & (C5.pc == j + 1)][f'r2_{key[n]}'].iloc[0]
        ax.set_xticks([0, 1, 2])
        ax.set_xlim(-0.5, 2.5)
        ax.set_yticks([])
        ax.set_xlabel('Derived copies')
        ax.set_ylabel(f'PC{j + 1} ({100 * vars_["genome"][j]:.1f}%)')
        c.text(x, TOP2 - 0.06, f'{n}, r² = {r2:.2f}', fontsize=FS_ID)
    xl = c.ylabel_left([axA] + axB) - 0.05
    c.letter('A', xl, TOP1 - 0.06)
    c.letter('B', xl, TOP2 - 0.06)
    c.letter('C', c.ylabel_left([axC]) - 0.05, TOP1 - 0.06)
    legend = """Manuscript figure: S4 Fig (legend in the manuscript).

Sources: genotypes/angsd/phase1/pca_genome{,_masked}.cov (PCAngsd 1.36.4, script 45); genotype calls of scripts 22, 35 and 37 (script 45 calls_table); r² values recomputed and checked against results/DsuzINV_phase1_C5.tsv. Horizontal jitter seed 20261115."""
    st.save(c.fig, stem('Fig3'), legend)


# ================================================================ Fig 4
def fig4():
    T = s50.freq_table()
    regions = list(dict.fromkeys(T.region))
    ys, yy, labs = [], 0.0, []
    for reg in regions:                              # rows from the top; a gap between regions
        for _ in range((T.region == reg).sum()):
            ys.append(yy)
            yy -= 1
        yy -= 0.7
    ys = np.array(ys)
    c = Canvas(7.0, 3.6)
    X0, TOP, W, G, H = 1.25, 0.3, 1.15, 0.15, 2.6
    axs = []
    for k, n in enumerate(INVS):
        x = X0 + k * (W + G)
        ax = c.ax(x, TOP, W, H)
        axs.append(ax)
        for y, r in zip(ys, T.itertuples()):
            f, lo, hi = T.loc[r.Index, n]
            col, mk = (BLACK, 'o') if r.kind == 'flies' else (MID, 's')
            ax.hlines(y, lo, hi, color=col, lw=LW_ERR, zorder=2)
            ax.plot([f], [y], marker=mk, ms=3.2, mew=0, color=col, ls='', zorder=3)
        ax.set_xlim(-0.04, 1.04)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(['0', '0.5', '1'])
        ax.set_ylim(ys.min() - 0.7, ys.max() + 0.7)
        if k == 0:
            ax.set_yticks(ys)
            ax.set_yticklabels(T.name)
        else:
            ax.set_yticks([])
        c.text(x, TOP - 0.06, n, fontsize=FS_ID)
    for reg in regions:
        m = (T.region == reg).values
        axs[-1].text(1.08, ys[m].mean(), reg.replace('Japan and ', 'Japan and\n'), va='center', ha='left',
                     fontsize=FS_KEY, transform=axs[-1].get_yaxis_transform())
    c.text(X0 + 2 * W + 1.5 * G, TOP + H + 0.32, 'Frequency of the derived arrangement', ha='center',
           fontsize=FS_AXIS)
    h, l_ = key_handles([('individual flies', BLACK)])
    h2, l2 = key_handles([('pooled sample', MID)], kind='s')
    c.fig.legend(h + h2, l_ + l2, loc='upper center', ncol=2, columnspacing=1.5, handletextpad=0.2,
                 bbox_to_anchor=((X0 + 2 * W + 1.5 * G) / c.w, 1 - (TOP + H + 0.42) / c.h), borderaxespad=0)
    legend = """Manuscript figure: Fig 2 (legend in the manuscript).

Sources: results/DsuzINV_frequencies_unrelated.tsv; results/DsuzINV_inv3RB_frequencies.tsv; results/DsuzINV_snp_freq_by_distance.tsv (pools); results/DsuzINV_inv3RB_pool_freq.tsv; Chengdu 0 of 18 chromosomes (script 37; Wilson interval). Values checked against Table 2 (script 50 freq_table)."""
    st.save(c.fig, stem('Fig4'), legend)


# ================================================================ Fig 5
def fig5():
    nul = s50.s5_null()
    Fst = pd.read_csv(os.path.join(RES, 'DsuzINV_origin_pools_fst.tsv'), sep='\t')
    c = Canvas(7.0, 4.35)
    X0, TOP1, W, G, H = 0.55, 0.3, 1.25, 0.45, 0.95
    bins = np.arange(0, 0.86, 0.02)
    axA, counts = [], []
    for k, n in enumerate(INVS):
        x = X0 + k * (W + G)
        ax = c.ax(x, TOP1, W, H)
        axA.append(ax)
        Ds, D = nul[n], float(nul[n + '_D'][0])
        counts.append((n, Ds.size, Ds.max(), D))
        ax.hist(Ds, bins=bins, color=NA, lw=0)
        ax.set_yscale('log')
        ax.set_ylim(0.7, 2e4)
        ax.set_yticks([1, 10, 100, 1000, 10000])
        ax.set_yticklabels(['1', '10', '100', '1,000', '10,000'] if k == 0 else [])
        ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.axvline(D, color=FOCAL, lw=LW_DATA)
        left = D > 0.6                               # value on the side of the line with room
        ax.text(D - 0.025 if left else D + 0.025, 300, f'{D:.2f}', fontsize=FS_NOTE, ha='right' if left else 'left',
                va='center')
        ax.set_xlim(0, 0.9)
        ax.set_xticks([0, 0.4, 0.8])
        ax.set_xlabel('|Japan − China|')
        if k == 0:
            ax.set_ylabel('Matched SNPs')
        c.text(x, TOP1 - 0.06, n, fontsize=FS_ID)
    # B: autosomal FST among pools
    order = ['CN-Bei', 'CN-Lia', 'CN-Shi', 'CN-Nin', 'JP-Sap', 'JP-Tok', 'JP-Sap2', 'JP-Kan', 'ES-Bar']
    names = {'CN-Bei': 'Beijing', 'CN-Lia': 'Liaoyuan', 'CN-Shi': 'Shiping', 'CN-Nin': 'Ningbo*',
             'JP-Sap': 'Sapporo 14', 'JP-Tok': 'Tokyo*', 'JP-Sap2': 'Sapporo 19', 'JP-Kan': 'Kanazawa',
             'ES-Bar': 'Barcelona'}
    A = Fst[(Fst.cls == 'autosome') & Fst.pop1.isin(order) & Fst.pop2.isin(order)]
    M = np.full((9, 9), np.nan)
    for r in A.itertuples():
        i, j = order.index(r.pop1), order.index(r.pop2)
        M[i, j] = M[j, i] = r.fst
    TOP2, CELL = 1.95, 0.2
    HX = X0 + 0.55
    ax = heatmap(c, HX, TOP2, M, CELL, CELL, 0.04, lambda z: f'{100 * z:.1f}', 0.024)
    ax.set_xticks(range(9))
    ax.set_xticklabels([names[p] for p in order], rotation=90)
    ax.set_yticks(range(9))
    ax.set_yticklabels([names[p] for p in order])
    axB = ax
    c.text(HX, TOP2 - 0.06, 'Autosomal F$_{ST}$ at collinear sites', fontsize=FS_ID)
    colour_scale(c, HX + 9 * CELL + 0.12, TOP2 + 0.4, 1.0, 0.04, [0, 0.02, 0.04], ['0', '2', '≥ 4'],
                 'F$_{ST}$ × 100', extend='neither')
    # C: derived frequency in the Japanese and Chinese pools
    CX = 4.2
    ax = c.ax(CX, TOP2, X0 + 4 * W + 3 * G - CX, 1.6)
    T = s50.freq_table().set_index('name')
    cn = ['Beijing (pool)', 'Liaoyuan (pool)', 'Ningbo (pool)', 'Shiping (pool)']
    jp = ['Sapporo 2014 (pool)', 'Tokyo 2016 (pool)', 'Sapporo 2019 (pool)', 'Kanazawa 2019 (pool)']
    for k, n in enumerate(INVS):
        for grp, col, dx in [(cn, MID, -0.13), (jp, BLACK, 0.13)]:
            v = np.array([T.loc[s_, n][0] for s_ in grp])
            ax.scatter(np.full(len(v), k + dx), v, s=12, c=col, lw=0, zorder=3)
    ax.set_xticks(range(4))
    ax.set_xticklabels(INVS)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(-0.04, 1.04)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(['0', '0.5', '1'])
    ax.set_ylabel('Derived frequency')
    h, l_ = key_handles([('Japanese pools', BLACK), ('Chinese pools', MID)])
    ax.legend(h, l_, loc='lower center', bbox_to_anchor=(0.5, 0.17), ncol=2, columnspacing=1.2, handletextpad=0.2,
              borderaxespad=0)
    axC = ax
    xl = c.ylabel_left(axA + [axB]) - 0.05
    c.letter('A', xl, TOP1 - 0.06)
    c.letter('B', xl, TOP2 - 0.06)
    c.letter('C', c.ylabel_left([axC]) - 0.05, TOP2 - 0.06)
    cnt = '; '.join(f'{n}, {m:,} SNPs (largest difference {mx:.2f})' for n, m, mx, _ in counts)
    legend = f"""Manuscript figure: Fig 3 (legend in the manuscript).

Sources: per-SNP differences recomputed from the cached counts of script 42 (results/tmp_42) and checked against results/DsuzINV_origin_pools_invdiff.tsv; results/DsuzINV_origin_pools_fst.tsv; pool frequencies as in Fig 2."""
    st.save(c.fig, stem('Fig5'), legend)


# ================================================================ Fig 6
def fig6():
    D = pd.read_csv(os.path.join(RES, 'DsuzINV_D1_age.tsv'), sep='\t')
    key = {'In(2R)A': 'In2RA', 'In(3R)A': 'In3RA', 'In(3R)B': 'In3RB', 'In(X)A': 'InXA'}
    c = Canvas(7.0, 3.9)
    X0, TOP1, TOP2 = 0.55, 0.3, 2.35
    W, G, H = 1.25, 0.45, 0.95
    RIGHT = X0 + 4 * W + 3 * G
    # A: age ratio near the breakpoints and in the center, with 95% intervals
    ax = c.ax(X0, TOP1, 3.0, 1.5)
    for k, n in enumerate(INVS):
        d = D[D.inversion == key[n]].set_index('part')
        for part, dx, col in [('breakpoints', -0.12, FOCAL), ('middle', 0.12, GREY)]:
            a, se = d.loc[part, 'age_ratio_corr'], d.loc[part, 'age_ratio_corr_se']
            ax.vlines(k + dx, a - 1.96 * se, a + 1.96 * se, color=col, lw=LW_ERR, zorder=2)
            ax.plot([k + dx], [a], marker='o', ms=3.5, mew=0, color=col, zorder=3)
        ax.plot([k], [d.loc['controls', 'age_ratio']], marker='_', ms=7, mew=LW_DATA, color=BLACK, zorder=2)
    ref_h(ax, 0)
    ax.set_xticks(range(4))
    ax.set_xticklabels(INVS)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(-0.02, 0.13)
    ax.set_yticks([0, 0.05, 0.1])
    ax.set_yticklabels(['0', '0.05', '0.1'])
    ax.set_ylabel('Age ratio A')
    h, l_ = key_handles([('near breakpoints', FOCAL), ('center', GREY)])
    h.append(Line2D([], [], marker='_', ls='', color=BLACK, ms=6, mew=LW_DATA))
    l_.append('controls (uncorrected)')
    ax.legend(h, l_, loc='upper right', handletextpad=0.2, labelspacing=0.3)
    axA = ax
    # B: pi within derived / pi within ancestral
    BX = 4.4
    ax = c.ax(BX, TOP1, RIGHT - BX, 1.5)
    ends = {}
    for n in INVS:
        d = D[D.inversion == key[n]].set_index('part')
        rb = d.loc['breakpoints', 'pi_der'] / d.loc['breakpoints', 'pi_anc']
        rm = d.loc['middle', 'pi_der'] / d.loc['middle', 'pi_anc']
        ax.plot([0, 1], [rb, rm], color=MID, lw=LW_DATA, zorder=2)
        ax.scatter([0], [rb], s=14, c=FOCAL, lw=0, zorder=3)
        ax.scatter([1], [rm], s=14, c=GREY, lw=0, zorder=3)
        ends[n] = rm
    ly = dict(ends)
    order_ = sorted(ly, key=ly.get, reverse=True)
    for a_, b_ in zip(order_, order_[1:]):           # from the top down, labels at least 0.08 apart
        if ly[a_] - ly[b_] < 0.08:
            ly[b_] = ly[a_] - 0.08
    for n in INVS:
        ax.text(1.08, ly[n], n, va='center', fontsize=FS_NOTE)
    ref_h(ax, 1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['near breakpoints', 'center'])
    ax.set_xlim(-0.25, 1.5)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(['0', '0.5', '1'])
    ax.set_ylabel('π$_{der}$ / π$_{anc}$')
    axB = ax
    # C: diagnostic SNPs along each inversion
    pos = s50.diag_positions()
    bins = np.linspace(0, 1, 21)
    axC, nsnp = [], {}
    for k, n in enumerate(INVS):
        x = X0 + k * (W + G)
        ax = c.ax(x, TOP2, W, H)
        axC.append(ax)
        h_, _ = np.histogram(pos[n], bins=bins)
        nsnp[n] = len(pos[n])
        ax.bar(bins[:-1], h_ / h_.sum(), width=0.05, align='edge', color=MID, lw=0)
        ref_h(ax, 1 / 20, zorder=3)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(['BP', 'center', 'BP'])
        ax.set_ylim(0, 0.42)
        ax.set_yticks([0, 0.2, 0.4])
        ax.set_yticklabels(['0', '0.2', '0.4'] if k == 0 else [])
        if k == 0:
            ax.set_ylabel('Fraction of\ndiagnostic SNPs')
        c.text(x, TOP2 - 0.06, f'{n} ({len(pos[n]):,} SNPs)', fontsize=FS_ID)
    xl = c.ylabel_left([axA] + axC) - 0.05
    c.letter('A', xl, TOP1 - 0.06)
    c.letter('B', c.ylabel_left([axB]) - 0.05, TOP1 - 0.06)
    c.letter('C', xl, TOP2 - 0.06)
    legend = """Manuscript figure: Fig 4 (legend in the manuscript).

Sources: results/DsuzINV_D1_age.tsv; diagnostic SNPs recomputed as in script 20 and checked against its log (1,689; 2,806; 17,944), In(3R)B from results/DsuzINV_inv3RB_diagnostic_snps.tsv.gz (2,343; script 35)."""
    st.save(c.fig, stem('Fig6'), legend)


# ================================================================ S2 Fig
def figS2():
    Sc = pd.read_csv(os.path.join(RES, 'DsuzINV_snp_scores.tsv'), sep='\t')
    Wn = pd.read_csv(os.path.join(RES, 'DsuzINV_snp_windows.tsv'), sep='\t')
    labs = [('In(2R)A', '2R 7.41-17.59', 'inv_2R', 6.67, 16.93),
            # In(3R)A RU_1.0 interval: between the junction primer sites (script 59)
            ('In(3R)A', '3 70.69-77.06', 'inv_3R70', 16.30, 23.05),
            ('In(X)A', 'X 17.94-21.88', 'inv_X', 17.97, 21.91)]
    c = Canvas(7.0, 3.65)
    X0, W, G, TOP1, H1, TOP2, H2 = 0.6, 1.8, 0.42, 0.3, 1.2, 2.35, 1.0
    rng = np.random.default_rng(20261115)
    cats = [('ref/ref', 'Derived\nhomozygote', DER), ('ref/alt', 'Hetero-\nzygote', HET),
            ('alt/alt', 'Ancestral\nhomozygote', ANC), ('uncertain', 'Uncertain', NA)]
    axA, axB = [], []
    for k, (n, lab, reg, a, b) in enumerate(labs):
        x = X0 + k * (W + G)
        ax = c.ax(x, TOP1, W, H1)
        axA.append(ax)
        d = Sc[Sc.inversion == lab]
        if n == 'In(X)A':
            d = d[d.sex == 'female']
        for i, (cat, nm, col) in enumerate(cats):
            v = d[d.junction_call == cat].snp_score.values
            ax.scatter(i + rng.uniform(-0.2, 0.2, v.size), v, s=4, c=col, lw=0, zorder=3)
            if v.size:
                mean_line(ax, i, v.mean())
        ax.set_xticks(range(4))
        ax.set_xticklabels([q[1] for q in cats])
        ax.set_xlim(-0.6, 3.6)
        ax.set_ylim(-0.04, 1.04)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(['0', '0.5', '1'] if k == 0 else [])
        if k == 0:
            ax.set_ylabel('SNP score\n(ancestral alleles)')
        ax.set_xlabel('Junction-based genotype')
        c.text(x, TOP1 - 0.06, n + (' (females)' if n == 'In(X)A' else ''), fontsize=FS_ID)
        ax2 = c.ax(x, TOP2, W, H2)
        axB.append(ax2)
        w = Wn[Wn.region == reg]
        ax2.axvspan(a, b, color=PALE, lw=0, zorder=0)
        ax2.plot(w.mid_Mb, w.abs_r_pc1, color=BLACK, lw=LW_DATA, marker='o', ms=2.2, mew=0, zorder=3)
        ax2.set_ylim(0, 1)
        ax2.set_yticks([0, 0.5, 1])
        ax2.set_yticklabels(['0', '0.5', '1'] if k == 0 else [])
        ax2.set_xlabel('RU_1.0 position (Mb)')
        if k == 0:
            ax2.set_ylabel('|r|, window PC1\nand genotype')
    xl = c.ylabel_left(axA + axB) - 0.05
    c.letter('A', xl, TOP1 - 0.06)
    c.letter('B', xl, TOP2 - 0.06)
    legend = """Manuscript figure: S3 Fig (legend in the manuscript).

Sources: results/DsuzINV_snp_scores.tsv (leave-one-out SNP scores, script 20; junction calls of script 14); results/DsuzINV_snp_windows.tsv. Horizontal jitter seed 20261115."""
    st.save(c.fig, stem('FigS2'), legend)


# ================================================================ S3 Fig
LW_S4 = 0.8          # S4 Fig: three overlapping lines per panel


def figS3():
    s53 = importlib.util.module_from_spec(importlib.util.spec_from_file_location(
        's53', os.path.join(P, 'scripts', '53_arrangement_diversity.py')))
    s53.__spec__.loader.exec_module(s53)
    Wd = pd.read_csv(os.path.join(RES, 'DsuzINV_arrangement_diversity_windows.tsv.gz'), sep='\t')
    C = pd.read_csv(os.path.join(RES, 'DsuzINV_arrangement_sweeps_grid.tsv.gz'), sep='\t')
    pk = pd.read_csv(os.path.join(os.path.dirname(P), 'results', 'F_sweep_peaks.tsv'), sep='\t')
    pk = pk[pk.species == 'Dsuz'].copy()
    pk['rel'] = pk.max_clr / pk.threshold
    B54 = pd.read_csv(os.path.join(RES, 'DsuzINV_breakpoint_pool_peaks.tsv'), sep='\t')
    for x in B54.itertuples():                       # row D shows the same peaks that script 54 tested
        q = pk[(pk.chrom == x.chrom) & (pk.max_pos >= x.breakpoint - 200_000) & (pk.max_pos <= x.breakpoint + 200_000)]
        assert abs((q.rel.max() if len(q) else 0) - x.rel) < 1e-3 * max(1, x.rel), x
    names = {'In2RA': 'In(2R)A', 'In3RA': 'In(3R)A', 'In3RB': 'In(3R)B', 'InXA': 'In(X)A'}
    chrname = {'NC_092081.1': '2R', 'NC_092082.1': '3', 'NC_092084.1': 'X'}
    col = {'der': DER, 'anc': ANC, 'mixed': HET}
    lab = {'der': 'derived homokaryotypes', 'anc': 'ancestral homokaryotypes', 'mixed': 'mixed sample'}
    FLANK = 3_000_000
    ok = Wd[Wd.nSites >= s53.MIN_SITES]
    bgD, thr = {}, {}
    for g, d in ok.groupby('group'):
        for cls in ('background_A', 'background_X'):
            b = d[d.part == cls]
            bgD[(g, cls)] = b.D.median()
            thr[(g, cls)] = np.percentile(C[(C.group == g) & (C.part == cls)].clr, 99)
    c = Canvas(7.0, 5.3)
    X0, W, G, TOP, H, VG = 0.62, 1.35, 0.32, 0.3, 1.0, 0.14
    tops = [TOP + r * (H + VG) for r in range(4)]
    grid = [[None] * 4 for _ in range(4)]
    for k, n in enumerate(s53.INVS):
        ch, a, b = s53.BP[n]
        cls = 'background_X' if ch == s53.XCHROM else 'background_A'
        lo, hi = a - FLANK, b + FLANK
        x = X0 + k * (W + G)
        axs = [c.ax(x, tops[r], W, H) for r in range(4)]
        for r in range(4):
            grid[r][k] = axs[r]
        for kind in ('mixed', 'anc', 'der'):
            g = 'mixed' if kind == 'mixed' else f'{n}_{kind}'
            d = Wd[(Wd.group == g) & (Wd.chrom == ch) & (Wd.start >= lo) & (Wd.end <= hi)].copy()
            d['bin'] = (d.start - lo) // 250_000                 # 250-kb windows from the 50-kb sums
            agg = d.groupby('bin').agg(tW=('tW', 'sum'), tP=('tP', 'sum'), nSites=('nSites', 'sum'),
                                       start=('start', 'min'))
            agg = agg[agg.nSites >= 5 * s53.MIN_SITES]
            xx = (agg.start + 125_000) / 1e6
            axs[0].plot(xx, 1000 * agg.tP / agg.nSites, color=col[kind], lw=LW_S4, label=lab[kind])
            axs[1].plot(xx, s53.tajima(agg.tW.values, agg.tP.values) - bgD[(g, cls)], color=col[kind], lw=LW_S4)
            cc = C[(C.group == g) & (C.chrom == ch) & (C.pos >= lo) & (C.pos <= hi)].copy()
            cc['bin'] = (cc.pos - lo) // 50_000
            m = cc.groupby('bin').agg(clr=('clr', 'max'), pos=('pos', 'min'))
            axs[2].plot((m.pos + 25_000) / 1e6, m.clr / thr[(g, cls)], color=col[kind], lw=LW_S4)
        p = pk[(pk.chrom == ch) & (pk.max_pos >= lo) & (pk.max_pos <= hi)]
        axs[3].vlines(p.max_pos / 1e6, 0, p.rel, color=GREY, lw=LW_DATA)
        axs[3].set_ylim(0, 16)
        for ax in axs:
            ax.axvspan(a / 1e6, b / 1e6, color=PALE, lw=0, zorder=0)
            ax.set_xlim(lo / 1e6, hi / 1e6)
            if ax is not axs[3]:
                ax.set_xticklabels([])
        for ax in axs[2:]:
            for xv in (a, b):
                ref_v(ax, xv / 1e6, zorder=1)
        ref_h(axs[1], 0, zorder=1)
        ref_h(axs[2], 1, zorder=1)
        axs[3].set_xlabel(f'{chrname[ch]} position (Mb)')
        c.text(x, TOP - 0.06, names[n] + (' (females)' if n == 'InXA' else ''), fontsize=FS_ID)
    ylab = ['π (× 10$^{-3}$)', "Tajima's D\n− background", 'CLR / 99th\npercentile', 'Pool CLR /\nthreshold']
    for r in range(4):
        grid[r][0].set_ylabel(ylab[r])
    xl = c.ylabel_left([grid[r][0] for r in range(4)]) - 0.05
    for r, L in enumerate('ABCD'):
        c.letter(L, xl, tops[r] - 0.06 if r == 0 else tops[r] + 0.1)
    h, l_ = grid[0][0].get_legend_handles_labels()
    c.fig.legend(h[::-1], l_[::-1], loc='upper center', ncol=3, columnspacing=1.5,
                 bbox_to_anchor=((X0 + 2 * W + 1.5 * G) / c.w, 1 - (tops[3] + H + 0.42) / c.h), borderaxespad=0)
    legend = """Manuscript figure: S5 Fig (legend in the manuscript).

Sources: results/DsuzINV_arrangement_diversity_windows.tsv.gz and results/DsuzINV_arrangement_sweeps_grid.tsv.gz (script 53); results/DsuzINV_breakpoint_pool_peaks.tsv (script 54); ../results/F_sweep_peaks.tsv."""
    st.save(c.fig, stem('FigS3'), legend)


if __name__ == '__main__':
    todo = sys.argv[1:] or ['fig1', 'fig2', 'fig3', 'fig4', 'fig5', 'fig6', 'figS2', 'figS3']
    for name in todo:
        globals()[name]()
