"""Figure style of the manuscript figures, with colors from the CARTO "Prism" qualitative palette.

Rules (sizes at final publication size):
  - Arial throughout; panel letters 11 pt bold, capitals; panel headings 8 pt; axis titles 7.5 pt; tick labels,
    keys and statistical annotations 6.5 pt; nothing below 6 pt
  - axes open (left and bottom), 0.6 pt; tick marks 0.5 pt, 2.5 pt long, outward; 0.7 mm between tick and tick
    label; 1.2 mm between tick labels and axis title; no grid, no legend frames, white background
  - data lines 1.0 pt; error bars 0.6 pt; reference lines 0.45 pt (dashed); statistical brackets 0.5 pt
  - text, axes and fine outlines charcoal #333333; grays for context; stronger colors only for compared groups
  - outer margin 2 mm on each side (bbox tight, pad 2 mm)

Category-to-color mapping, identical in every figure (CARTO Prism hex values verified from palettable 3.3.3,
palettable/cartocolors/colormaps.py, _PRISM):
  ancestral arrangement      #1D6996  Prism blue
  derived arrangement        #E17C05  Prism orange
  heterozygote / mixed       #0F8554  Prism green
  focal observation vs a     #94346E  Prism magenta (observed value against a gray null or reference)
    gray reference
  figure-specific groups     #38A6A5  Prism teal, #5F4690 Prism purple (only where no other meaning is shown)
  not resolved               #BDBDBD
  context                    #666666 (Prism gray), #969696 (medium gray), #D9D9D9 (light gray),
                             #EDEDED (inversion shading)
  sequential scale           white to Prism purple #5F4690 to dark purple, stops spaced evenly in OKLab lightness
The ancestral/derived/heterozygote set was checked for all pairs on white: color-vision-deficiency delta E >= 8.4, normal-vision delta E >= 15.5. Orange on white has contrast
2.96:1, so orange is used for marks with a key or a direct label, never for text.

Every figure is written as <stem>.pdf and <stem>.svg (vector, live Arial text), <stem>.png (600 dpi) and, if
given, <stem>_legend.md. Before saving, every visible text element is checked to be at least 6 pt.
"""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.text import Text  # noqa: E402

# ---- Arial: genuine Monotype faces in ~/.local/share/fonts; fail rather than substitute
for _f in sorted(glob.glob(os.path.expanduser('~/.local/share/fonts/arial*.ttf'))):
    fm.fontManager.addfont(_f)
_resolved = fm.findfont(fm.FontProperties(family='Arial'), fallback_to_default=False)
assert os.path.basename(_resolved).lower().startswith('arial'), 'Arial not found: %s' % _resolved

IN = 72.0                                  # points per inch
MM = IN / 25.4                             # points per millimetre

# ---- sizes (points)
FS_PANEL, FS_ID, FS_AXIS, FS_TICK, FS_KEY, FS_NOTE, FS_MIN = 11, 8, 7.5, 6.5, 6.5, 6, 6
LW_BOX, LW_TICK, LW_DATA, LW_ERR, LW_REF, LW_MEAN, LW_BRACKET = 0.6, 0.5, 1.0, 0.6, 0.45, 1.2, 0.5
TICK_LEN, TICK_PAD, LABEL_PAD = 2.5, 0.7 * MM, 1.2 * MM
DASH = (0, (2, 2))                         # 2 pt on, 2 pt off (lines.scale_dashes is off)
PAD_OUT = 2.0 / 25.4                       # outer margin, inches

# ---- colors
PRISM = ('#5F4690', '#1D6996', '#38A6A5', '#0F8554', '#73AF48', '#EDAD08', '#E17C05', '#CC503E', '#94346E',
         '#6F4070', '#666666')            # CARTO Prism, 11 colors (palettable 3.3.3)
PALETTE = PRISM
BLACK = '#333333'                          # charcoal: text, axes, fine outlines, neutral data
GREY, MID, NA, LIGHT, PALE = '#666666', '#969696', '#BDBDBD', '#D9D9D9', '#EDEDED'
ANC, DER, HET = '#1D6996', '#E17C05', '#0F8554'
FOCAL = '#94346E'
TEAL, PURPLE = '#38A6A5', '#5F4690'
for _c in (ANC, DER, HET, FOCAL, TEAL, PURPLE, GREY):
    assert _c in PRISM


def _srgb_to_lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def hex_to_oklab(h):
    r, g, b = _srgb_to_lin([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    l_ = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_ = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return np.array([0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
                     1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
                     0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_])


def oklab_to_hex(lab):
    L, a, b = lab
    l_ = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    rgb = _lin_to_srgb([4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
                        -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
                        -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_])
    return '#' + ''.join('%02X' % int(round(255 * v)) for v in rgb)


def _seq_ramp(top, n=9, l_end=0.27):
    """White -> `top` -> darker `top`, stops spaced evenly in OKLab lightness (monotone)."""
    w, t = hex_to_oklab('#FFFFFF'), hex_to_oklab(top)
    d = t.copy()
    d[0] = l_end
    d[1:] = t[1:] * 0.8
    Ls = np.linspace(w[0], l_end, n)
    out = []
    for L in Ls:
        if L >= t[0]:
            f = (w[0] - L) / (w[0] - t[0])
            out.append(oklab_to_hex(w + f * (t - w)))
        else:
            f = (t[0] - L) / (t[0] - l_end)
            out.append(oklab_to_hex(t + f * (d - t)))
    return out


SEQ = _seq_ramp(PURPLE)
_L = [hex_to_oklab(c)[0] for c in SEQ]
assert all(a > b for a, b in zip(_L, _L[1:])), 'sequential ramp not monotone in lightness'


def contrast(c1, c2):
    """WCAG contrast ratio of two hex colors."""
    def lum(h):
        r, g, b = _srgb_to_lin([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    a, b = sorted((lum(c1), lum(c2)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def text_on(fill):
    """Text color with the higher contrast on a filled shape: white or charcoal."""
    return 'white' if contrast('#FFFFFF', fill) >= contrast(BLACK, fill) else BLACK


plt.rcParams.update({
    'font.family': 'Arial', 'font.size': FS_TICK, 'text.color': BLACK,
    'axes.labelsize': FS_AXIS, 'axes.labelcolor': BLACK, 'axes.labelpad': LABEL_PAD,
    'axes.edgecolor': BLACK, 'axes.linewidth': LW_BOX, 'axes.grid': False,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': FS_ID, 'axes.titlepad': 3,
    'axes.facecolor': 'white',
    'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK, 'xtick.color': BLACK, 'ytick.color': BLACK,
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'xtick.major.size': TICK_LEN, 'ytick.major.size': TICK_LEN, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
    'xtick.major.width': LW_TICK, 'ytick.major.width': LW_TICK, 'xtick.minor.width': LW_TICK,
    'ytick.minor.width': LW_TICK,
    'xtick.major.pad': TICK_PAD, 'ytick.major.pad': TICK_PAD, 'xtick.minor.pad': TICK_PAD,
    'ytick.minor.pad': TICK_PAD,
    'lines.linewidth': LW_DATA, 'lines.scale_dashes': False, 'patch.linewidth': 0, 'hatch.linewidth': 0.5,
    'legend.frameon': False, 'legend.fontsize': FS_KEY, 'legend.handletextpad': 0.4,
    'legend.borderaxespad': 0.3, 'legend.borderpad': 0.2,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
    'mathtext.bf': 'Arial:bold', 'mathtext.sf': 'Arial', 'mathtext.default': 'regular',
    'savefig.facecolor': 'white', 'figure.facecolor': 'white'})


class Canvas:
    """Figure laid out in inches, measured from the top-left corner."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w, h))

    def ax(self, x, top, w, h, box=True, **kw):
        a = self.fig.add_axes([x / self.w, 1 - (top + h) / self.h, w / self.w, h / self.h], **kw)
        (box_axes if box else no_box)(a)
        return a

    def text(self, x, top, s, **kw):
        kw.setdefault('va', 'baseline')
        kw.setdefault('fontsize', FS_KEY)
        return self.fig.text(x / self.w, 1 - top / self.h, s, **kw)

    def ylabel_left(self, axes):
        """Left edge (inches from the left of the figure) of the y-axis labels, values and ticks of the axes."""
        self.fig.canvas.draw()
        r = self.fig.canvas.get_renderer()
        xs = []
        for a in axes:
            xs.append(a.get_window_extent(r).x0 - (TICK_LEN if a.get_yticks().size else 0) * self.fig.dpi / IN)
            if a.yaxis.label.get_text() and a.yaxis.label.get_visible():
                xs.append(a.yaxis.label.get_window_extent(r).x0)
            xs += [t.get_window_extent(r).x0 for t in a.get_yticklabels() if t.get_text() and t.get_visible()]
        return min(xs) / self.fig.dpi

    def letter(self, s, x, top):
        """Panel letter: 11 pt, bold, capital; baseline `top` inches from the top of the figure."""
        return self.text(x, top, s, fontsize=FS_PANEL, fontweight='bold', ha='left')


def box_axes(a):
    """Open axes: left and bottom spines, outward ticks."""
    for k, sp in a.spines.items():
        sp.set_visible(k in ('left', 'bottom'))
        sp.set_linewidth(LW_BOX)
        sp.set_color(BLACK)
    a.tick_params(length=TICK_LEN, width=LW_TICK, direction='out', pad=TICK_PAD, color=BLACK)


def closed_axes(a):
    """All four spines (for heatmaps and color scales, where the frame bounds the cells)."""
    for sp in a.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(LW_BOX)
        sp.set_color(BLACK)


def no_box(a):
    for sp in a.spines.values():
        sp.set_visible(False)
    a.set_xticks([])
    a.set_yticks([])


def ref_h(a, y, **kw):
    a.axhline(y, color=kw.pop('color', BLACK), lw=LW_REF, ls=DASH, zorder=kw.pop('zorder', 1), **kw)


def ref_v(a, x, **kw):
    a.axvline(x, color=kw.pop('color', BLACK), lw=LW_REF, ls=DASH, zorder=kw.pop('zorder', 1), **kw)


def mean_line(a, x, y, half=0.28, **kw):
    """Mean of a jitter-plot group: horizontal line."""
    a.hlines(y, x - half, x + half, color=kw.pop('color', BLACK), lw=LW_MEAN, zorder=kw.pop('zorder', 4), **kw)


def check_text(fig, minimum=FS_MIN):
    """Every visible, non-empty text element is at least `minimum` points."""
    bad = []
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip() and t.get_fontsize() < minimum - 1e-9:
            bad.append((t.get_text()[:30], t.get_fontsize()))
    assert not bad, 'text below %g pt: %s' % (minimum, bad[:10])


def save(fig, stem, legend=None):
    """Write <stem>.pdf, .svg, .png (600 dpi) and, if given, the legend as <stem>_legend.md."""
    check_text(fig)
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    for ext, meta in (('pdf', {'Creator': 'matplotlib', 'CreationDate': None}), ('svg', {'Date': None}),
                      ('png', None)):
        fig.savefig(f'{stem}.{ext}', dpi=600, bbox_inches='tight', pad_inches=PAD_OUT, metadata=meta)
    plt.close(fig)
    if legend is not None:
        with open(f'{stem}_legend.md', 'w') as fh:
            fh.write(legend.strip() + '\n')
    print('wrote', os.path.basename(stem), '(pdf, svg, png' + (', legend)' if legend else ')'))
