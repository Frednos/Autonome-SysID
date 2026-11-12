"""Deler dataene i trening, validering og test for sway-modellen (M2).

  trening    : egne runs (supergruppe 2, 6. nov)
  validering : supergruppe 3 (heading, 6. nov): sirkler og zig-zag i manuell modus
  test       : supergruppe 4 (lukket sløyfe heading, 3. nov): heading-steg, zig-zag og chirp
  svak       : supergruppe 1 (surge) og 5 (fart): nesten rett frem, lite variasjon i r.
               Holdes utenfor hovedtallene, men lagres slik at de kan sees på.

Fra hvert run brukes den aktive delen: litt rett-frem-kjøring før første steg, og frem til
coast down. Hvert segment er sammenhengende i tid (Ts = 0.1 s), så modellen kan simuleres
gjennom ett segment om gangen. Splitten gjøres per segment, aldri per måling.

Ut: data_split/train.csv, val.csv, test.csv, svak.csv  +  figurer/split.png
Verdiene er urørt: v positiv mot babord, r positiv mot klokka (likt i alle filene).
Kolonnen t_seg er tid fra start av segmentet.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATAMAPPE = 'sysid_experiment_data'
UTMAPPE = 'data_split'

# ---------- Valg du kan endre ----------
# sett -> liste med (fil, gruppenavn, runs som skal med; None = alle)
SPLITT = {
    'train': [('nov6_group2.csv', 'g2', [1, 2, 3, 5, 6, 7])],   # run 4 avbrutt etter 16 s
    'val':   [('nov6_group3.csv', 'g3', None)],
    'test':  [('nov3_group4.csv', 'g4', None)],
    'svak':  [('nov6_group1.csv', 'g1', None), ('nov3_group5.csv', 'g5', None)],
}

IKKE_AKTIV = 'approach|coast|settle'   # steg som ikke regnes som selve testen
FOR_STEG_S = 5.0                       # sekunder som tas med før første aktive steg
KUTT_T_RUN = {('g2', 3): 56.0}         # g2 run 3: kutt siste doublet-par, båt passerte ca. 11:18
MIN_LENGDE_S = 10.0

KOLONNER = ['sett', 'gruppe', 'segment', 't_seg', 'time_unix', 'run', 'maneuver', 'step', 'mode',
            'control', 'u', 'v', 'r', 'heading_deg', 'x', 'y']

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(UTMAPPE, exist_ok=True)
os.makedirs('figurer', exist_ok=True)


def les(fil):
    df = pd.read_csv(os.path.join(DATAMAPPE, fil)).dropna(subset=['u', 'v', 'r']).reset_index(drop=True)
    df['t'] = df.time_unix - df.time_unix.iloc[0]
    return df


def aktiv_del(df, gruppe, run):
    """Fra FOR_STEG_S før første aktive steg til siste aktive steg slutter (eller KUTT_T_RUN)."""
    d = df[df.run == run]
    steg = d.step.fillna('')
    aktiv = d[(steg != '') & ~steg.str.contains(IKKE_AKTIV)]
    if aktiv.empty:
        return d.iloc[0:0]
    t_fra = aktiv.t_run.iloc[0] - FOR_STEG_S
    t_til = min(aktiv.t_run.iloc[-1], KUTT_T_RUN.get((gruppe, run), np.inf))
    return d[(d.t_run >= t_fra) & (d.t_run <= t_til)]


# ---------- Plukk ut segmenter ----------
filer = {}       # gruppe -> hele filen (til figuren)
segmenter = []   # (sett, gruppe, navn, DataFrame)
for sett, kilder in SPLITT.items():
    for fil, gruppe, runs in kilder:
        df = les(fil)
        filer[gruppe] = df
        if runs is None:
            runs = sorted(df.run.dropna().unique().astype(int))
        for k in runs:
            d = aktiv_del(df, gruppe, k)
            if len(d) * 0.1 < MIN_LENGDE_S:
                print(f'Hopper over {gruppe} run {k}: for kort ({len(d) * 0.1:.0f} s)')
                continue
            segmenter.append((sett, gruppe, f'{gruppe}_run{k}', d))

# ---------- Lagre og oppsummer ----------
deler = {s: [] for s in SPLITT}
print(f'\n{"sett":<6}{"segment":<10}{"manøver":<24}{"lengde":>7}{"u snitt":>9}{"r std":>7}{"|r| maks":>9}{"v std":>7}')
for sett, gruppe, navn, d in segmenter:
    d = d.copy()
    d['sett'], d['gruppe'], d['segment'] = sett, gruppe, navn
    d['t_seg'] = (d.time_unix - d.time_unix.iloc[0]).round(2)
    deler[sett].append(d[KOLONNER])
    hull = (d.time_unix.diff() > 0.15).sum()
    print(f'{sett:<6}{navn:<10}{str(d.maneuver.iloc[0])[:23]:<24}{d.t_seg.iloc[-1]:6.1f}s{d.u.mean():9.2f}'
          f'{d.r.std():7.2f}{d.r.abs().max():9.2f}{d.v.std():7.3f}' + (f'  <- {hull} hull i tidsserien!' if hull else ''))

print()
for sett, liste in deler.items():
    ut = pd.concat(liste) if liste else pd.DataFrame(columns=KOLONNER)
    ut.to_csv(f'{UTMAPPE}/{sett}.csv', index=False)
    print(f'{UTMAPPE}/{sett}.csv: {len(liste)} segmenter, {len(ut) * 0.1:.0f} s')

# ---------- Figur: hva havnet hvor ----------
farge = {'train': 'C0', 'val': 'C1', 'test': 'C2', 'svak': 'C4'}
navn_sett = {'train': 'trening', 'val': 'validering', 'test': 'test', 'svak': 'svak (lite r)'}
grupper = [g for kilder in SPLITT.values() for _, g, _ in kilder]
fig, ax = plt.subplots(len(grupper), 2, figsize=(16, 2.4 * len(grupper)), squeeze=False)
for rad, gruppe in zip(ax, grupper):
    df = filer[gruppe]
    for a, kol in zip(rad, ['r', 'v']):
        a.plot(df.t, df[kol], color='0.8', lw=0.6)
        for sett, g, navn, d in segmenter:
            if g == gruppe:
                a.plot(d.t, d[kol], color=farge[sett], lw=0.9)
        a.set_ylabel(f'{gruppe}: {kol} [{"rad/s" if kol == "r" else "m/s"}]')
        a.grid(alpha=0.3)
ax[0, 0].legend(handles=[plt.Line2D([], [], color=c, label=navn_sett[s]) for s, c in farge.items()]
                + [plt.Line2D([], [], color='0.8', label='ikke brukt')], ncol=5, fontsize=8, loc='lower right')
for a in ax[-1]:
    a.set_xlabel('t [s] fra start av filen')
fig.suptitle('Splitt av data: yaw rate r (venstre) og sway v (høyre) per gruppe', y=0.995)
fig.tight_layout()
fig.savefig('figurer/split.png', dpi=120)
print('Figur: figurer/split.png')
