#!/usr/bin/env python3
"""DsuzINV script 27: which arrangement of each inversion does each public assembly carry?

Input: minimap2 asm5 alignments of IsoJpt1.0 (query) to each assembly (target): asm/IsoJpt_vs_{Yantai,UKpri,UKalt,
Romania}.paf (script 27a) and, as positive control, the RU_1.0 alignment of script 02
(Data_scratch/zhao/suzukii_QC/sv_dsuz/asm/IsoJpt_vs_RU1.paf; RU_1.0 carries the other order at 2R, X and 83.5 Mb and
the IsoJpt1.0 order at 70.7 Mb).

Breakpoints (IsoJpt1.0): 2R 7,409,839 / 17,592,005; X 17,940,962 / 21,881,681; chromosome 3
70,692,434 / 77,059,511 and 83,509,369 / 87,745,869.

Per assembly and breakpoint b (alignments with MAPQ >= 20 and >= 5 kb aligned):
- spanning: one alignment covers b - 5 kb to b + 5 kb -> IsoJpt1.0 order at b.
- otherwise flank blocks: the alignment with the largest overlap with the outside window (5-100 kb from b, away from
  the inversion) and with the inside window (5-100 kb from b, into the inversion). Same target sequence, same strand
  and target positions at b within 50 kb -> IsoJpt1.0 order; same target and opposite strand -> inverted junction;
  different target sequences or a missing block -> unresolved (contig or scaffold end, or no unique alignment).
- partner check for an inverted junction: in a simple inversion, the outside block at b1 is joined to the inside block
  at b2 (and vice versa). Target distance between the outside block end at b1 and the inside block end at b2 is
  reported; <= 50 kb on the same target = simple-inversion junction.
Inversion call: both breakpoints IsoJpt1.0 order -> IsoJpt1.0 arrangement; both inverted -> other arrangement;
otherwise unresolved. Polarity: IsoJpt1.0 order = derived at 2R, X and 70.7 Mb; ancestral at 83.5 Mb.

Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/27_assembly_arrangements.py
Outputs: results/DsuzINV_assembly_arrangements.{tsv,log}
Partner rule (column call_partner; the column call is unchanged): if the outside block at b1 and
the inside block at b2 lie on the same target sequence, on opposite strands, with target positions <= 50 kb apart, and
the same holds for the outside block at b2 and the inside block at b1, both junctions of the other arrangement are
present -> 'other order (partner rule)'. This covers assemblies whose contig breaks inside the inversion (hifiasm hap2
at 2R), which the call column reports as unresolved.
Options (added for the hifiasm haplotypes of script 32; defaults unchanged):
  --paf NAME=FILE (repeatable) classifies these alignments instead of the default set; --out PREFIX sets the outputs.
"""
import argparse
import os

import numpy as np
import pandas as pd

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
PAF = {'RU_1.0 (control)': '/ru-auth/local/home/lzhao/Data_scratch/zhao/suzukii_QC/sv_dsuz/asm/IsoJpt_vs_RU1.paf',
       'China Yantai GCA_050084665.1': os.path.join(P, 'asm', 'IsoJpt_vs_Yantai.paf'),
       'UK idDroSuzu1.1 primary GCA_986694505.1': os.path.join(P, 'asm', 'IsoJpt_vs_UKpri.paf'),
       'UK idDroSuzu1.1 alternate GCA_986694565.1': os.path.join(P, 'asm', 'IsoJpt_vs_UKalt.paf'),
       'Romania GB-ls-coga4 GCA_037074645.2': os.path.join(P, 'asm', 'IsoJpt_vs_Romania.paf')}
INV = {'2R 7.41-17.59': ('NC_092081.1', 7_409_839, 17_592_005, 'derived'),
       '3 70.69-77.06': ('NC_092082.1', 70_692_434, 77_059_511, 'derived'),
       'X 17.94-21.88': ('NC_092084.1', 17_940_962, 21_881_681, 'derived'),
       '3 83.51-87.75': ('NC_092082.1', 83_509_369, 87_745_869, 'ancestral')}
ap = argparse.ArgumentParser()
ap.add_argument('--paf', action='append', metavar='NAME=FILE', help='alignments to classify instead of the default set')
ap.add_argument('--out', default=os.path.join(RES, 'DsuzINV_assembly_arrangements'), help='output prefix')
args = ap.parse_args()
if args.paf:
    PAF = dict(x.split('=', 1) for x in args.paf)
NEAR, FAR, ADJ = 5_000, 100_000, 50_000
LOG = []


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


def read_paf(f):
    t = pd.read_csv(f, sep='\t', header=None, usecols=range(12),
                    names=['q', 'ql', 'qs', 'qe', 'strand', 't', 'tl', 'ts', 'te', 'nm', 'alen', 'mapq'])
    return t[(t.mapq >= 20) & (t.alen >= 5_000)]


def tpos(a, x):
    """Target coordinate of IsoJpt1.0 position x by linear interpolation inside alignment a."""
    f = (min(max(x, a.qs), a.qe) - a.qs) / max(a.qe - a.qs, 1)
    return a.ts + f * (a.te - a.ts) if a.strand == '+' else a.te - f * (a.te - a.ts)


def best(t, chrom, lo, hi):
    s = t[(t.q == chrom) & (t.qe > lo) & (t.qs < hi)]
    if not len(s):
        return None
    ov = np.minimum(s.qe, hi) - np.maximum(s.qs, lo)
    return s.loc[ov.idxmax()]


def junction(t, chrom, b, inside_dir):
    """inside_dir = +1 if the inversion lies to the right of b (left breakpoint), -1 otherwise."""
    span = t[(t.q == chrom) & (t.qs <= b - NEAR) & (t.qe >= b + NEAR)]
    out_lo, out_hi = (b - FAR, b - NEAR) if inside_dir > 0 else (b + NEAR, b + FAR)
    in_lo, in_hi = (b + NEAR, b + FAR) if inside_dir > 0 else (b - FAR, b - NEAR)
    o, i = best(t, chrom, out_lo, out_hi), best(t, chrom, in_lo, in_hi)
    info = dict(spanning=len(span), out_target=None if o is None else o.t, in_target=None if i is None else i.t,
                out_strand=None if o is None else o.strand, in_strand=None if i is None else i.strand)
    if len(span):
        return 'IsoJpt order (spanning)', o, i, info
    if o is None or i is None:
        return 'unresolved (no block)', o, i, info
    if o.t != i.t:
        return 'unresolved (different target sequences)', o, i, info
    if o.strand == i.strand:
        d = abs(tpos(o, b) - tpos(i, b))
        info['target_gap'] = d
        return ('IsoJpt order (flanks adjacent)' if d <= ADJ else 'unresolved (same strand, not adjacent)'), o, i, info
    return 'inverted junction', o, i, info


rows = []
for asm, f in PAF.items():
    if not os.path.exists(f):
        log(f'{asm}: {f} missing; skipped')
        continue
    t = read_paf(f)
    log(f'\n== {asm}: {len(t):,} alignments (MAPQ >= 20, >= 5 kb), {t.alen.sum() / 1e6:.1f} Mb aligned')
    for inv, (chrom, b1, b2, iso_pol) in INV.items():
        r1, o1, i1, inf1 = junction(t, chrom, b1, +1)
        r2, o2, i2, inf2 = junction(t, chrom, b2, -1)
        partner, opp = [], []
        for (o, other_in) in ((o1, i2), (o2, i1)):
            if o is not None and other_in is not None and o.t == other_in.t:
                bo = b1 if o is o1 else b2
                bi = b2 if o is o1 else b1
                partner.append(abs(tpos(o, bo) - tpos(other_in, bi)))
                opp.append(o.strand != other_in.strand)
            else:
                partner.append(np.nan)
                opp.append(False)
        pcall = ('other order (partner rule)' if all(np.isfinite(partner)) and max(partner) <= ADJ and all(opp)
                 else 'not shown')
        iso1, iso2 = r1.startswith('IsoJpt order'), r2.startswith('IsoJpt order')
        if iso1 and iso2:
            call = 'IsoJpt1.0 order'
        elif r1 == 'inverted junction' and r2 == 'inverted junction':
            call = 'other order' + ('' if all(np.isfinite(partner)) and max(partner) <= ADJ
                                   else ' (junction partners not adjacent: not a simple inversion with these breakpoints)')
        else:
            call = 'unresolved'
        pol = ('' if call == 'unresolved' else
               (iso_pol if call == 'IsoJpt1.0 order' else ('ancestral' if iso_pol == 'derived' else 'derived')))
        log(f'  {inv:<14}: {call}{" -> " + pol if pol else ""}; partner rule: {pcall}'
            + ('' if pcall == 'not shown' else f' (partner distances {partner[0] / 1e3:.1f}, {partner[1] / 1e3:.1f} kb)'))
        for k, (r, inf) in enumerate(((r1, inf1), (r2, inf2)), start=1):
            log(f'      breakpoint {k}: {r}; outside block {inf["out_target"]} {inf["out_strand"]}, inside block '
                f'{inf["in_target"]} {inf["in_strand"]}; spanning alignments {inf["spanning"]}'
                + (f'; target gap {inf["target_gap"] / 1e3:.1f} kb' if 'target_gap' in inf else ''))
        if call.startswith('other'):
            log(f'      partner distances (outside b1 to inside b2; outside b2 to inside b1): '
                + ', '.join('na' if not np.isfinite(x) else f'{x / 1e3:.1f} kb' for x in partner))
        rows.append(dict(assembly=asm, inversion=inv, call=call, arrangement_polarity=pol, call_partner=pcall, bp1=r1, bp2=r2,
                         partner1_kb=partner[0] / 1e3, partner2_kb=partner[1] / 1e3))
R = pd.DataFrame(rows)
log('\n== Summary (polarity of the arrangement carried)')
if len(R):
    piv = R.pivot(index='assembly', columns='inversion', values='arrangement_polarity').fillna('')
    piv = piv.replace('', 'unresolved')
    for line in piv.to_string().split('\n'):
        log('  ' + line)
R.to_csv(args.out + '.tsv', sep='\t', index=False, float_format='%.1f')
with open(args.out + '.log', 'w') as fh:
    fh.write(f'DsuzINV script 27, {pd.Timestamp.now():%Y-%m-%d %H:%M}\n' + '\n'.join(LOG) + '\n')
