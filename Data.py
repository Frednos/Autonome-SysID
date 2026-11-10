"""Visualisering av USV-kjøringen 6. nov (gruppe 2) før sys-id av sway-modellen.

Sway-modell (M2):  T_v * dv/dt + v = K_v * r
Kolonner: x = øst [m], y = nord [m], u/v = surge/sway [m/s] (over grunn), r = yaw rate [rad/s].

OBS fortegn: r i loggen er motsatt av d(heading)/dt (korrelasjon -1.0). Banen bekrefter at
heading er riktig (kompass, med klokka positiv), så r > 0 betyr sving MOT klokka.
Bestem én konvensjon (f.eks. r_ned = -r) før sys-id.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FIL = 'nov6_group2.csv'
FIGMAPPE = 'figurer'
VIS = '--ikke-vis' not in sys.argv   # kjør med --ikke-vis for bare å lagre PNG

# Hendelser fra log_06_11_26.pdf (norsk tid, hele minutter). Vises bare hvis de ligger innenfor dataene.
LOGG_DATO = '2026-11-06'
LOGG = [
    ('11:05:00', 'step sirkel (0.5, yaw 0.2)'),
    ('11:08:00', 'problem: båten drar mot venstre'),
    ('11:11:00', 'step sirkel (0.5, yaw -0.2), større sirkel'),
    ('11:15:00', 'trøbbel med båten'),
    ('11:17:00', 'doublet (0.25, yaw 0.25)'),
    ('11:18:00', 'båt passerer'),
    ('11:21:00', 'båt passerer'),
    ('11:24:00', 'doublet (0.6, yaw 0.15)'),
    ('11:27:00', 'step sirkel (0.7, yaw -0.07)'),
    ('11:29:00', 'step sirkel (0.7, yaw 0.07)'),
    ('11:31:00', 'RC, kjører rett frem'),
]

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(FIGMAPPE, exist_ok=True)

# ---------- Les inn ----------
df = pd.read_csv(FIL).dropna(subset=['x'])
df['tid'] = pd.to_datetime(df.time_unix, unit='s', utc=True).dt.tz_convert('Europe/Oslo')
df['t'] = df.time_unix - df.time_unix.iloc[0]          # sekunder fra start
df['r_deg'] = np.rad2deg(df.r)
t0 = df.tid.iloc[0]

logg = pd.DataFrame(LOGG, columns=['kl', 'tekst'])
logg['tid'] = pd.to_datetime(LOGG_DATO + ' ' + logg.kl).dt.tz_localize('Europe/Oslo')
logg['t'] = (logg.tid - t0).dt.total_seconds()
logg = logg[(logg.t >= 0) & (logg.t <= df.t.iloc[-1])]
if logg.empty:
    print('Merk: ingen hendelser i loggen ligger innenfor dataene '
          f'({df.tid.iloc[0]:%H:%M} - {df.tid.iloc[-1]:%H:%M}). Sjekk tidene/dato i LOGG.')

runs = sorted(df.run.dropna().unique().astype(int))
farger = plt.cm.tab10(np.linspace(0, 1, 10))
print(f'{len(df)} rader, {df.tid.iloc[0]:%H:%M:%S} - {df.tid.iloc[-1]:%H:%M:%S}')
for k in runs:
    d = df[df.run == k]
    print(f'  run {k}: {d.maneuver.iloc[0]:<18} {d.t.iloc[0]:6.0f}-{d.t.iloc[-1]:6.0f} s  '
          f'({d.t.iloc[-1] - d.t.iloc[0]:.0f} s)')


def marker_runs(ax):
    """Skraver run-intervaller og legger på logghendelser."""
    for k in runs:
        d = df[df.run == k]
        ax.axvspan(d.t.iloc[0], d.t.iloc[-1], color=farger[k % 10], alpha=0.15, lw=0)
    for _, h in logg.iterrows():
        ax.axvline(h.t, color='k', ls=':', lw=0.8)


# ---------- Figur 1: oversikt ----------
fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(4, 2, width_ratios=[1, 2])

ax = fig.add_subplot(gs[:, 0])
ax.plot(df.x, df.y, color='0.75', lw=0.8, label='manuell / ikke run')
for k in runs:
    d = df[df.run == k]
    ax.plot(d.x, d.y, color=farger[k % 10], lw=1.5, label=f'run {k} ({d.maneuver.iloc[0]})')
    ax.plot(d.x.iloc[0], d.y.iloc[0], 'o', color=farger[k % 10])
ax.set_xlabel('Øst [m]'); ax.set_ylabel('Nord [m]'); ax.set_aspect('equal')
ax.set_title('Bane (o = start av run)'); ax.legend(fontsize=7); ax.grid(alpha=0.3)

signaler = [('u', 'u [m/s]'), ('v', 'v [m/s]'), ('r_deg', 'r [deg/s]'), ('heading_deg', 'heading [deg]')]
akser = []
for i, (kol, navn) in enumerate(signaler):
    a = fig.add_subplot(gs[i, 1], sharex=akser[0] if akser else None)
    a.plot(df.t, df[kol], lw=0.6, color='C0')
    a.set_ylabel(navn); a.grid(alpha=0.3); marker_runs(a)
    akser.append(a)
for k in runs:
    d = df[df.run == k]
    akser[0].text(d.t.mean(), akser[0].get_ylim()[1], f'run {k}', ha='center', va='bottom', fontsize=8)
for _, h in logg.iterrows():
    akser[-1].text(h.t, 0, h.tekst, rotation=90, fontsize=7, va='bottom')
akser[-1].set_xlabel(f't [s] fra {t0:%H:%M:%S}')
fig.suptitle('Hele kjøringen 6. nov - gruppe 2')
fig.tight_layout()
fig.savefig(f'{FIGMAPPE}/oversikt.png', dpi=130)


# ---------- Figur 2: én figur per run ----------
for k in runs:
    d = df[df.run == k]
    tr = d.t_run
    fig, ax = plt.subplots(5, 1, figsize=(11, 10), sharex=True)
    ax[0].plot(tr, d.surge_force, label='surge_force'); ax[0].plot(tr, d.yaw_moment, label='yaw_moment')
    ax[0].set_ylabel('kommando [-]'); ax[0].legend(fontsize=8)
    ax[1].plot(tr, d.u); ax[1].set_ylabel('u [m/s]')
    ax[2].plot(tr, d.r_deg, color='C2'); ax[2].set_ylabel('r [deg/s]')
    ax[3].plot(tr, d.v, color='C3'); ax[3].set_ylabel('v [m/s]')
    ax[4].plot(tr, np.rad2deg(np.unwrap(np.deg2rad(d.heading_deg))), color='C4')
    ax[4].set_ylabel('heading [deg]\n(uten 0/360-hopp)')
    ax[4].set_xlabel('t_run [s]')
    # marker overganger mellom steg
    skift = d.step.ne(d.step.shift())
    for _, s in d[skift].iterrows():
        for a in ax:
            a.axvline(s.t_run, color='k', lw=0.5, alpha=0.4)
        if isinstance(s.step, str):
            ax[0].text(s.t_run, ax[0].get_ylim()[1], s.step.split(' ', 2)[-1], fontsize=6, rotation=30, va='bottom')
    for a in ax:
        a.grid(alpha=0.3)
    avbrutt = ' (kort/avbrutt?)' if tr.iloc[-1] < 30 else ''
    fig.suptitle(f'Run {k}: {d.maneuver.iloc[0]}  kl. {d.tid.iloc[0]:%H:%M:%S}{avbrutt}', y=0.995)
    fig.tight_layout()
    fig.savefig(f'{FIGMAPPE}/run{k}.png', dpi=120)


# ---------- Figur 3: sway mot yaw rate ----------
# Stasjonært gir modellen v = K_v * r, så v-r-plottet viser om K_v er synlig i dataene.
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
m = df.run.notna() & (df.u > 0.2)
sc = ax[0].scatter(df.r[m], df.v[m], c=df.u[m], s=3, cmap='viridis')
fig.colorbar(sc, ax=ax[0], label='u [m/s]')
K = np.polyfit(df.r[m], df.v[m], 1)
rr = np.linspace(df.r[m].min(), df.r[m].max(), 10)
ax[0].plot(rr, np.polyval(K, rr), 'r--', label=f'grov LS: v = {K[0]:.3f} r + {K[1]:.3f}')
ax[0].set_xlabel('r [rad/s]'); ax[0].set_ylabel('v [m/s]'); ax[0].legend()
ax[0].set_title('v mot r i run-ene (u > 0.2)'); ax[0].grid(alpha=0.3)

for k in runs:
    d = df[(df.run == k) & (df.u > 0.2)]
    ax[1].scatter(d.r, d.v, s=3, color=farger[k % 10], label=f'run {k}')
ax[1].set_xlabel('r [rad/s]'); ax[1].set_ylabel('v [m/s]'); ax[1].legend(fontsize=8, markerscale=3)
ax[1].set_title('Samme, farget per run'); ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f'{FIGMAPPE}/sway_v_mot_r.png', dpi=130)

print(f'Figurer lagret i {FIGMAPPE}/')
if VIS:
    plt.show()
