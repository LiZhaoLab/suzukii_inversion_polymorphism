#!/usr/bin/env python3
"""DsuzINV script 56b: tables for the bench protocol, the main-set
choice and the primer order file, read from the outputs of script 56. No new analysis.

Main set: for each of the 16 sites, the set-A primer unless its strain-check class is 'fail'; then its set-B
partner (which must not be 'fail'). Set-C reactions use the main-set primer of the partner site.

Run from Dsuz_inversions/ with a Python 3 that has pandas:
  <python> scripts/56b_pcr_doc_tables.py
Outputs (results/): DsuzINV_pcr_doc_tables.md (one section per table, '<!-- KEY -->' headers),
  DsuzINV_pcr_primer_order.tsv, DsuzINV_pcr_main_set.tsv (main-set reactions with sizes)
"""
import os

import pandas as pd

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
fp = pd.read_csv(os.path.join(RES, 'DsuzINV_pcr_final_primers.tsv'), sep='\t')
pr = pd.read_csv(os.path.join(RES, 'DsuzINV_pcr_insilico_all.tsv'), sep='\t')
INVNAME = {'2R': 'In(2R)A', '3-70.7': 'In(3R)A', 'X': 'In(X)A', '3-83.5': 'In(3R)B', 'CTL': 'control'}
PRE = {'2R': '2R', '3-70.7': '3_707', 'X': 'X', '3-83.5': '3_835'}
ORDER = ['2R', '3-70.7', '3-83.5', 'X']
ASM = ['IsoJpt1.0', 'RU_1.0', 'Yantai', 'UK_pri', 'UK_alt', 'Romania', 'WT3_pri', 'WT3_alt', 'WT3_v01', 'ICDPP',
       'Italy']
SHORT = {'IsoJpt1.0': 'IsoJpt', 'RU_1.0': 'WT10', 'Yantai': 'Yantai', 'UK_pri': 'UK-1', 'UK_alt': 'UK-2',
         'Romania': 'GB-ls', 'WT3_pri': 'WT3', 'WT3_alt': 'WT3-alt', 'WT3_v01': 'v01-2013', 'ICDPP': 'ICDPP',
         'Italy': 'Italy-2013'}
STRAIN = {'IsoJpt1.0': 'IsoJpt1.0 (IsoJpt line, Tokyo, Japan)', 'RU_1.0': 'RU_1.0 (WT10, USA, laboratory strain)',
          'Yantai': 'ASM5008466v1 (RW-2025a, Yantai, China)', 'UK_pri': 'idDroSuzu1.1 copy 1 (wild fly, UK)',
          'UK_alt': 'idDroSuzu1.1 copy 2 (same fly)', 'Romania': 'GB-ls-coga4 (Bucharest, Romania)',
          'WT3_pri': 'LBDM_Dsuz_2.1 primary (WT3, Watsonville, California, USA)',
          'WT3_alt': 'LBDM_Dsuz_2.1 alternate haplotigs (WT3)',
          'WT3_v01': 'Dsuzukii.v01 (2013 short-read assembly; strain not given)',
          'ICDPP': 'ASM4011454v1 (ICDPP-ams-1, Bucharest, Romania)',
          'Italy': 'ASM32698v1 (Trentino, Italy; 2013 short-read assembly)'}
by = fp.set_index('name')
OUT = []


def section(key, text):
    OUT.append(f'<!-- {key} -->\n{text.rstrip()}\n')


def sizes(p1, p2):
    s = pr[((pr.fwd == p1) & (pr.rev == p2)) | ((pr.fwd == p2) & (pr.rev == p1))]
    return {a: sorted(s[s.assembly == a]['size'].tolist()) for a in ASM}


def fmt_sizes(z):
    return {a: ('/'.join(f'{x:,}' for x in v) if v else '–') for a, v in z.items()}


def rng(z, keep=None):
    v = [x for a, l in z.items() for x in l if keep is None or a in keep]
    if not v:
        return '–'
    return f'{min(v):,}' if min(v) == max(v) else f'{min(v):,}–{max(v):,}'


def asm_words(r):
    diffs = []
    for p in r['asm_detail'].split():
        a, v = p.split(':', 1)
        if v.startswith('ok') or v in ('nf', 'divergent'):
            continue
        diffs.append(f'{SHORT[a]} {v}')
    return f"{int(r['asm_found'])}/11; " + ('identical' if not diffs else ', '.join(diffs))


def read_words(r):
    s = f"{int(r['fly_var_any'])} of {int(r['fly_assessable'])} flies"
    if r['fly_var_3p5']:
        s += f" ({int(r['fly_var_3p5'])} in 3'-terminal 5 nt)"
    if not pd.isna(r['pool_max']):
        s += f"; pools max {r['pool_max']:.2f}"
    return s


# ---------------- main set
main = {}
for inv in ORDER:
    for site in 'ABCD':
        a = f'{PRE[inv]}_{site}'
        b = f'{a}2'
        if by.loc[a, 'check_class'] != 'fail':
            main[a] = a
        else:
            assert by.loc[b, 'check_class'] != 'fail', b
            main[a] = b
REPL = {a: m for a, m in main.items() if a != m}

# ---------------- reactions of the main set
rows = []
for inv in ORDER:
    der_iso = inv != '3-83.5'
    anc = [('A', 'C'), ('B', 'D')] if der_iso else [('A', 'B'), ('C', 'D')]
    der = [('A', 'B'), ('C', 'D')] if der_iso else [('A', 'C'), ('B', 'D')]
    for arr, pairs in (('ancestral', anc), ('derived', der)):
        for s1, s2 in pairs:
            p1, p2 = main[f'{PRE[inv]}_{s1}'], main[f'{PRE[inv]}_{s2}']
            rows.append(dict(inv=inv, set='main', arrangement=arr, junction=f'{s1}–{s2}', p1=p1, p2=p2,
                             z=sizes(p1, p2)))
for _, r in fp[fp.set == 'J'].sort_values('name').iterrows():
    partner = main.get(r['partner'], r['partner'])
    rows.append(dict(inv=r['inv'], set='C', arrangement='derived (set C)', junction=r['name'].split('_')[-1],
                     p1=r['name'], p2=partner, z=sizes(r['name'], partner)))
if 'CTL_F' in by.index:
    for rr in ('CTL_R1k', 'CTL_R6k'):
        rows.append(dict(inv='CTL', set='CTL', arrangement='DNA quality', junction='2L', p1='CTL_F', p2=rr,
                         z=sizes('CTL_F', rr)))

pd.DataFrame([dict({k: v for k, v in r.items() if k != 'z'}, **fmt_sizes(r['z'])) for r in rows]).to_csv(
    os.path.join(RES, 'DsuzINV_pcr_main_set.tsv'), sep='\t', index=False)

# reactions table for the document: range over assemblies, WT10 size, number of assemblies
t = ['| Inversion | Reaction | Primers | Product of | Expected size (bp), range over assemblies | WT10 (RU_1.0) | '
     'Assemblies with the product |', '|---|---|---|---|---|---|---|']
for r in rows:
    z = r['z']
    n = sum(1 for a in ASM if z[a])
    lab = r['junction'] if r['set'] != 'C' else f"set C {r['junction']}"
    t.append(f"| {INVNAME[r['inv']]} | {lab} | {r['p1']} + {r['p2']} | {r['arrangement']} | {rng(z)} | "
             f"{fmt_sizes(z)['RU_1.0']} | {n} |")
section('REACTIONS', '\n'.join(t))

# per-assembly table (appendix)
t = ['| Inversion | Reaction | Primers | ' + ' | '.join(SHORT[a] for a in ASM) + ' |',
     '|---|---|---|' + '---|' * len(ASM)]
for r in rows:
    z = fmt_sizes(r['z'])
    lab = r['junction'] if r['set'] != 'C' else f"set C {r['junction']}"
    t.append(f"| {INVNAME[r['inv']]} | {lab} ({r['arrangement']}) | {r['p1']} + {r['p2']} | "
             + ' | '.join(z[a] for a in ASM) + ' |')
section('REACTIONS_PER_ASSEMBLY', '\n'.join(t))

# ---------------- main primer table
t = ["| Inversion | Site | Name | Sequence 5'→3' | Length | Tm (°C) | GC % | Orientation | Position (IsoJpt1.0) | "
     "Class |", '|---|---|---|---|---|---|---|---|---|---|']
for inv in ORDER:
    for site in 'ABCD':
        r = by.loc[main[f'{PRE[inv]}_{site}']]
        nm = r.name + (' (replaces ' + f'{PRE[inv]}_{site})' if r.name != f'{PRE[inv]}_{site}' else '')
        t.append(f"| {INVNAME[inv]} | {site} | {nm} | {r['seq']} | {int(r['len'])} | {r['tm']} | {r['gc']} | "
                 f"{r['orient']} | {r['chrom']}:{int(r['start']):,}–{int(r['end']):,} | {r['check_class']} |")
section('MAINTABLE', '\n'.join(t))

# ---------------- set A check table
t = ["| Name | Class | Assemblies: site found; differences (kind and distance from 3' end) | Flies with a variant "
     "(of assessable flies); pools | Positions that differ (distance from 3' end: flies with variant; fraction of "
     "fly reads; highest pool fraction) | Used in main set |", '|---|---|---|---|---|---|']
for nm in [f'{PRE[i]}_{s}' for i in ORDER for s in 'ABCD']:
    r = by.loc[nm]
    det = r['read_detail'] if isinstance(r['read_detail'], str) and r['read_detail'] else 'none'
    det = det.replace(';', '; ')
    t.append(f"| {nm} | {r['check_class']} | {asm_words(r)} | {read_words(r)} | {det} | "
             f"{'yes' if main[nm] == nm else 'no, replaced by ' + main[nm]} |")
section('SETA_TABLE', '\n'.join(t))

# ---------------- set B table
t = ["| Name | Replaces | Sequence 5'→3' | Length | Tm (°C) | GC % | Orientation | Position (IsoJpt1.0) | Class | "
     "Flies with a variant; pools | In main set |", '|---|---|---|---|---|---|---|---|---|---|---|']
for inv in ORDER:
    for site in 'ABCD':
        a = f'{PRE[inv]}_{site}'
        r = by.loc[f'{a}2']
        t.append(f"| {r.name} | {a} | {r['seq']} | {int(r['len'])} | {r['tm']} | {r['gc']} | {r['orient']} | "
                 f"{r['chrom']}:{int(r['start']):,}–{int(r['end']):,} | {r['check_class']} | {read_words(r)} | "
                 f"{'yes' if main[a] == r.name else 'no'} |")
section('SETB', '\n'.join(t))

# ---------------- set C table
t = ["| Name | Inversion | Sequence 5'→3' | Length | Tm (°C) | Pair with | Product (bp) | Assemblies with "
     "the product / with the junction assembled | Derived-homozygous flies: assessable, with a variant | Class |",
     '|---|---|---|---|---|---|---|---|---|---|']
for r in rows:
    if r['set'] != 'C':
        continue
    j = by.loc[r['p1']]
    n = sum(1 for a in ASM if r['z'][a])
    t.append(f"| {j.name} | {INVNAME[j['inv']]} | {j['seq']} | "
             f"{int(j['len'])} | {j['tm']} | {r['p2']} | {rng(r['z'])} | {n} / {int(j['n_der_jun'])} | "
             f"{int(j['fly_assessable'])}, {int(j['fly_var_any'])} | {j['check_class']} |")
section('SETC', '\n'.join(t))

# ---------------- control table
if 'CTL_F' in by.index:
    t = ["| Name | Sequence 5'→3' | Length | Tm (°C) | GC % | Position (IsoJpt1.0) | Class | Flies with a variant; "
         "pools |", '|---|---|---|---|---|---|---|---|']
    for nm in ('CTL_F', 'CTL_R1k', 'CTL_R6k'):
        r = by.loc[nm]
        t.append(f"| {nm} | {r['seq']} | {int(r['len'])} | {r['tm']} | {r['gc']} | "
                 f"{r['chrom']}:{int(r['start']):,}–{int(r['end']):,} | {r['check_class']} | {read_words(r)} |")
    section('CTL', '\n'.join(t))

# ---------------- strain arrangement table (from main-set products)
# Products not used for the arrangement call: the 9,880-bp In(3R)A A-B product of Dsuzukii.v01 lies on scaffold
# KI419658.1, which also carries the ancestral A-C junction 0.4 kb from the same A site (probable misassembly).
ARTIFACT = {('WT3_v01', frozenset({'3_707_A', '3_707_B'}))}
t = ['| Assembly (strain, origin) | In(2R)A | In(3R)A | In(3R)B | In(X)A |', '|---|---|---|---|---|']
for a in ASM:
    cells = []
    for inv in ORDER:
        rr = [r for r in rows if r['inv'] == inv and r['set'] == 'main']
        anc = any(r['z'][a] for r in rr if r['arrangement'] == 'ancestral')
        der = any(r['z'][a] for r in rr if r['arrangement'] == 'derived'
                  and (a, frozenset({r['p1'], r['p2']})) not in ARTIFACT)
        art = any(r['z'][a] for r in rr if (a, frozenset({r['p1'], r['p2']})) in ARTIFACT)
        cells.append(('both' if anc and der else 'derived' if der else 'ancestral' if anc else 'not seen')
                     + (' (note 1)' if art else ''))
    t.append(f'| {STRAIN[a]} | ' + ' | '.join(cells) + ' |')
section('STRAINTABLE', '\n'.join(t))

# ---------------- order file
order = []
for nm in [main[f'{PRE[i]}_{s}'] for i in ORDER for s in 'ABCD']:
    order.append(('main set', nm))
for nm in fp[fp.set == 'B']['name']:
    if nm not in main.values():
        order.append(('set B (replacement)', nm))
# the four set-A primers that failed the strain check are not ordered (listed in the document only)
for nm in fp[fp.set == 'J']['name']:
    order.append(('set C (short derived product)', nm))
for nm in fp[fp.set == 'CTL']['name']:
    order.append(('DNA-quality control', nm))
od = pd.DataFrame([dict(group=g, inversion=INVNAME[by.loc[n, 'inv']], name=n, sequence=by.loc[n, 'seq'],
                        length=int(by.loc[n, 'len']), scale='25 nmol', purification='standard desalting')
                   for g, n in order])
od.to_csv(os.path.join(RES, 'DsuzINV_pcr_primer_order.tsv'), sep='\t', index=False)
t = ["| Group | Inversion | Name | Sequence 5'→3' | Length |", '|---|---|---|---|---|']
for _, r in od.iterrows():
    t.append(f"| {r['group']} | {r['inversion']} | {r['name']} | {r['sequence']} | {r['length']} |")
section('ORDER', '\n'.join(t))
section('REPLACED', ', '.join(f'{a} → {b}' for a, b in REPL.items()))

with open(os.path.join(RES, 'DsuzINV_pcr_doc_tables.md'), 'w') as fh:
    fh.write('\n'.join(OUT))
print(f'main set: {len(main)} primers; replaced {REPL}; order file {len(od)} primers')
