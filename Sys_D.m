%% Sys_D.m - Systemidentifikasjon av sway-modellen (M2)
%
%   T_v * dv/dt + v = K_v * r        inngang: yaw rate r,  utgang: sway-hastighet v
%
% Leser data_split/train.csv, val.csv, test.csv og svak.csv (laget av split_data.py) og setter opp
% ett iddata-objekt per sett, med ett eksperiment per segment.
%
%   trening    : egne runs (supergruppe 2)
%   validering : supergruppe 3 (sirkler og zig-zag, manuell modus)
%   test       : supergruppe 4 (heading-steg, zig-zag og chirp med autopilot)
%   svak       : supergruppe 1 og 5 (nesten rett frem, lite variasjon i r)
%
% Fortegn: loggen bruker v positiv mot babord og r positiv mot klokka (sjekket mot GPS-bane
% og heading). Her snus begge til NED: v positiv mot styrbord, r positiv med klokka.
% K_v og T_v blir de samme i begge systemer, siden begge signalene snus.
%
% Offset: målt v er ikke null når båten kjører rett frem (typisk +0.05 m/s i NED), og nivået
% er ulikt fra segment til segment. Modell B estimerer derfor én konstant offset per segment,
% på samme måte som starttilstanden. Modell B forutsier altså ENDRINGER i v, ikke absolutt nivå.

clear; clc; close all;

Ts      = 0.1;           % samplingstid [s]
mappe   = 'data_split';
TIL_NED = true;          % true: snu v og r til NED.  false: behold loggens fortegn
N_ITER  = 8;             % runder med "estimer modell -> oppdater offset" for modell B

%% 1. Les inn og lag iddata
train = lesSett(fullfile(mappe, 'train.csv'), Ts, TIL_NED);
val   = lesSett(fullfile(mappe, 'val.csv'),   Ts, TIL_NED);
test  = lesSett(fullfile(mappe, 'test.csv'),  Ts, TIL_NED);
svak  = lesSett(fullfile(mappe, 'svak.csv'),  Ts, TIL_NED);

fprintf('Trening:    %d segmenter (%s)\n', numel(train.ExperimentName), strjoin(train.ExperimentName', ', '));
fprintf('Validering: %d segmenter (%s)\n', numel(val.ExperimentName),   strjoin(val.ExperimentName', ', '));
fprintf('Test:       %d segmenter (%s)\n', numel(test.ExperimentName),  strjoin(test.ExperimentName', ', '));
fprintf('Svak:       %d segmenter (%s)\n', numel(svak.ExperimentName),  strjoin(svak.ExperimentName', ', '));

% Hent ut ett enkelt segment slik:  d = getexp(train, 'g2_run1');

%% 2. Se på dataene (v øverst, r nederst, ett vindu per sett)
figure('Name', 'Training');    plot(train);
figure('Name', 'Validation'); plot(val);
figure('Name', 'Test');       plot(test);

%% 3. Grey-box-modell: parametrene er K_v og T_v direkte (se swayModell nederst)
% Ikke bruk detrend: i step-runene er r og v nesten konstante, og gjennomsnittet ER informasjonen om K_v.
% Segmentene starter ikke i ro, derfor estimeres starttilstanden.
init = idgrey(@swayModell, {'K_v', -0.3; 'T_v', 1}, 'c');
init.Structure.Parameters(2).Minimum = 0.05;       % T_v > 0
opt  = greyestOptions('InitialState', 'estimate', 'Display', 'off');
copt = compareOptions('InitialCondition', 'estimate');

%% 4. Modell A: uten offset
sysA = greyest(train, init, opt);
skrivParametre('Modell A (uten offset):       ', sysA);

%% 5. Modell B: samme modell, men med én offset per segment
% Veksler mellom å estimere modellen og å oppdatere offsetene (snitt av målt minus simulert).
offTrain = zeros(1, numel(train.ExperimentName));
sysB = init;
for it = 1:N_ITER
    sysB = greyest(trekkFra(train, offTrain), sysB, opt);     % starter fra forrige estimat
    offTrain = finnOffset(train, sysB, offTrain, 1, copt);
end
skrivParametre('Modell B (offset per segment):', sysB);
% Usikkerheten for modell B er regnet med offsetene holdt fast, og er derfor litt for liten.

% Offset for de andre settene estimeres med modellen holdt fast
offVal  = finnOffset(val,  sysB, zeros(1, numel(val.ExperimentName)),  N_ITER, copt);
offTest = finnOffset(test, sysB, zeros(1, numel(test.ExperimentName)), N_ITER, copt);
offSvak = finnOffset(svak, sysB, zeros(1, numel(svak.ExperimentName)), N_ITER, copt);

%% 6. Sammenlign på alle settene (simulert utgang, NRMSE-fit i prosent)
figure('Name', 'Validation: measured vs simulated (model B)');
compare(trekkFra(val, offVal), sysB, copt);
figure('Name', 'Test: measured vs simulated (model B)');
compare(trekkFra(test, offTest), sysB, copt);

fprintf('\nFit (NRMSE %%) per segment:   A (uten offset)   B (med offset)   offset [m/s]\n');
sett = {'Trening', train, offTrain; 'Validering', val, offVal; 'Test', test, offTest; 'Svak', svak, offSvak};
for i = 1:size(sett, 1)
    [d, off] = sett{i, 2:3};
    [~, fitA] = compare(d, sysA, copt);
    [~, fitB] = compare(trekkFra(d, off), sysB, copt);
    if ~iscell(fitA), fitA = {fitA}; fitB = {fitB}; end
    fprintf('  %s (snitt: A %.0f, B %.0f)\n', sett{i, 1}, mean([fitA{:}]), mean([fitB{:}]));
    for k = 1:numel(fitA)
        fprintf('    %-10s %17.1f %16.1f %14.3f\n', d.ExperimentName{k}, fitA{k}, fitB{k}, off(k));
    end
end

%% 7. Black-box: lineære modeller der struktur og orden velges fra dataene
% Hver kandidat estimeres på treningsdata med samme offset-håndtering som modell B.
% Orden velges ut fra fit på VALIDERING. Testsettet brukes bare til det endelige tallet.
tfOpt  = tfestOptions('InitialCondition', 'estimate', 'Display', 'off');
oeOpt  = oeOptions('InitialCondition', 'estimate', 'Display', 'off');
arxOpt = arxOptions('InitialCondition', 'estimate');
ssOpt  = ssestOptions('InitialState', 'estimate', 'Display', 'off');

% navn, antall frie parametre, estimeringsfunksjon
kandidater = {
    'tf: 1 pole, 1 zero',       3, @(d) tfest(d, 1, 1, tfOpt)
    'tf: 2 poles',              3, @(d) tfest(d, 2, 0, tfOpt)
    'tf: 2 poles, 1 zero',      4, @(d) tfest(d, 2, 1, tfOpt)
    'oe  [1 1 1]',              2, @(d) oe(d, [1 1 1], oeOpt)
    'oe  [2 2 1]',              4, @(d) oe(d, [2 2 1], oeOpt)
    'oe  [3 3 1]',              6, @(d) oe(d, [3 3 1], oeOpt)
    'arx [1 1 1]',              2, @(d) arx(d, [1 1 1], arxOpt)
    'arx [2 2 1]',              4, @(d) arx(d, [2 2 1], arxOpt)
    'arx [4 4 1]',              8, @(d) arx(d, [4 4 1], arxOpt)
    'ss: order 1',              2, @(d) ssest(d, 1, ssOpt)
    'ss: order 2',              4, @(d) ssest(d, 2, ssOpt)
    'ss: order 3',              6, @(d) ssest(d, 3, ssOpt)
    };
N_ITER_BB = 5;

fprintf('\nSnitt-fit (NRMSE %%), offset per segment:\n');
fprintf('  %-28s %5s %9s %11s %6s\n', 'modell', 'par.', 'trening', 'validering', 'test');
fprintf('  %-28s %5d %9.1f %11.1f %6.1f\n', 'grey-box B: K_v/(T_v s+1)', 2, ...
        snittFit(train, offTrain, sysB, copt), snittFit(val, offVal, sysB, copt), snittFit(test, offTest, sysB, copt));

nK = size(kandidater, 1);
bb = cell(nK, 1);  fitBB = nan(nK, 3);
for i = 1:nK
    try
        [bb{i}, off] = estimerMedOffset(train, kandidater{i, 3}, N_ITER_BB, copt);
        fitBB(i, 1) = snittFit(train, off, bb{i}, copt);
        fitBB(i, 2) = snittFit(val,  finnOffset(val,  bb{i}, zeros(1, numel(val.ExperimentName)),  N_ITER_BB, copt), bb{i}, copt);
        fitBB(i, 3) = snittFit(test, finnOffset(test, bb{i}, zeros(1, numel(test.ExperimentName)), N_ITER_BB, copt), bb{i}, copt);
        fprintf('  %-28s %5d %9.1f %11.1f %6.1f\n', kandidater{i, 1:2}, fitBB(i, :));
    catch feil
        fprintf('  %-28s feilet: %s\n', kandidater{i, 1}, feil.message);
    end
end

[~, best] = max(fitBB(:, 2));
sysBB = bb{best};
p = pole(sysBB);
if sysBB.Ts > 0, p = log(p) / sysBB.Ts; end          % diskrete poler regnes om til kontinuerlige
fprintf('\nBeste black-box på validering: %s\n', kandidater{best, 1});
fprintf('  stasjonær forsterkning %.3f m/rad,  tidskonstanter [s]: %s\n', dcgain(sysBB), mat2str(sort(-1 ./ real(p))', 2));

% Samme valideringsdata (offset fra grey-box) for begge modellene i figuren
figure('Name', 'Validation: grey-box vs best black-box');
compare(trekkFra(val, offVal), sysB, sysBB, copt);
legend('measured', 'grey-box B', ['black-box: ' kandidater{best, 1}]);

%% 8. Figurer: grey-box mot beste black-box (lagres i figurer/)
% Hver modell bruker sine egne offsets, og målt v vises urørt (NED).
navnBB   = ['black-box (' kandidater{best, 1} ')'];
offValBB  = finnOffset(val,  sysBB, zeros(1, numel(val.ExperimentName)),  N_ITER_BB, copt);
offTestBB = finnOffset(test, sysBB, zeros(1, numel(test.ExperimentName)), N_ITER_BB, copt);

plottSammenligning(val,  offVal,  offValBB,  sysB, sysBB, navnBB, copt, ...
    'Validation (group 3): measured v vs grey-box and black-box', fullfile('figurer', 'greybox_vs_blackbox_val.png'));
plottSammenligning(test, offTest, offTestBB, sysB, sysBB, navnBB, copt, ...
    'Test (group 4): measured v vs grey-box and black-box', fullfile('figurer', 'greybox_vs_blackbox_test.png'));

% Sprangrespons: v når r går fra 0 til 1 rad/s
fig = figure('Name', 'Step response', 'Position', [100 100 700 420]);
t = 0:0.02:12;
plot(t, step(sysB, t), 'LineWidth', 1.6); hold on;
plot(t, step(sysBB, t), 'LineWidth', 1.6);
yline(dcgain(sysB), ':'); yline(dcgain(sysBB), ':');
grid on; xlabel('time [s]'); ylabel('v [m/s]');
title('Step response: r from 0 to 1 rad/s');
legend(sprintf('grey-box: K_v = %.2f, T_v = %.2f s', getpvec(sysB)), ...
       sprintf('%s: steady state %.2f', navnBB, dcgain(sysBB)), 'Location', 'northeast');
exportgraphics(fig, fullfile('figurer', 'greybox_vs_blackbox_sprang.png'), 'Resolution', 150);

%% Hjelpefunksjoner
function plottSammenligning(data, offG, offBB, sysG, sysBB, navnBB, copt, tittel, fil)
    % Ett delplott per segment: målt v, grey-box og black-box, med fit i tittelen.
    [yG,  fitG]  = compare(trekkFra(data, offG),  sysG,  copt);
    [yBB, fitBB] = compare(trekkFra(data, offBB), sysBB, copt);
    ym = data.OutputData;
    if ~iscell(ym), ym = {ym}; yG = {yG}; yBB = {yBB}; fitG = {fitG}; fitBB = {fitBB}; end
    n = numel(ym);
    kol = ceil(sqrt(n));  rad = ceil(n / kol);
    fig = figure('Name', tittel, 'Position', [50 50 420 * kol, 260 * rad + 60]);
    tl = tiledlayout(rad, kol, 'TileSpacing', 'compact', 'Padding', 'compact');
    for i = 1:n
        nexttile;
        t = (0:numel(ym{i}) - 1)' * data.Ts{1};
        plot(t, ym{i}, 'k', 'LineWidth', 0.8); hold on;
        plot(t, yG{i}.OutputData  + offG(i),  'LineWidth', 1.4);
        plot(t, yBB{i}.OutputData + offBB(i), 'LineWidth', 1.4);
        grid on;
        title(sprintf('%s   grey %.0f %% | black %.0f %%', data.ExperimentName{i}, fitG{i}, fitBB{i}), ...
              'Interpreter', 'none', 'FontSize', 9);
    end
    xlabel(tl, 'time [s]');  ylabel(tl, 'v [m/s]');
    title(tl, tittel);
    lg = legend({'measured', 'grey-box', navnBB}, 'Orientation', 'horizontal');
    lg.Layout.Tile = 'south';
    exportgraphics(fig, fil, 'Resolution', 150);
end

function [sys, off] = estimerMedOffset(data, estimer, nIter, copt)
    % Veksler mellom å estimere modellen og å oppdatere én offset per eksperiment.
    off = zeros(1, numel(data.ExperimentName));
    for it = 1:nIter
        sys = estimer(trekkFra(data, off));
        off = finnOffset(data, sys, off, 1, copt);
    end
end

function f = snittFit(data, off, sys, copt)
    % Snitt av NRMSE-fit over eksperimentene, simulert utgang.
    [~, fit] = compare(trekkFra(data, off), sys, copt);
    if ~iscell(fit), fit = {fit}; end
    f = mean([fit{:}]);
end

function [A, B, C, D] = swayModell(K_v, T_v, ~)
    % T_v * dv/dt + v = K_v * r   skrevet som   dv/dt = -(1/T_v) v + (K_v/T_v) r,   y = v
    A = -1 / T_v;
    B = K_v / T_v;
    C = 1;
    D = 0;
end

function skrivParametre(tittel, sys)
    % Skriver K_v og T_v med ett standardavvik.
    p  = getpvec(sys);
    sd = sqrt(diag(getcov(sys)));
    fprintf('%s  K_v = %.3f +/- %.3f m/rad,  T_v = %.2f +/- %.2f s\n', tittel, p(1), sd(1), p(2), sd(2));
end

function data = lesSett(fil, Ts, tilNed)
    % Leser én csv og lager iddata med ett eksperiment per segment.
    T = readtable(fil, 'TextType', 'string');
    navn = unique(T.segment, 'stable');
    fortegn = 1 - 2 * tilNed;            % -1 hvis NED, ellers +1
    deler = cell(1, numel(navn));
    for i = 1:numel(navn)
        S = T(T.segment == navn(i), :);
        deler{i} = iddata(fortegn * S.v, fortegn * S.r, Ts);
    end
    if isscalar(deler)
        data = deler{1};
    else
        data = merge(deler{:});
    end
    data.ExperimentName = cellstr(navn);
    data.InputName  = 'r';   data.InputUnit  = 'rad/s';
    data.OutputName = 'v';   data.OutputUnit = 'm/s';
    data.TimeUnit   = 'seconds';
end

function data = trekkFra(data, off)
    % Trekker en konstant offset fra v i hvert eksperiment.
    y = data.OutputData;
    if iscell(y)
        for i = 1:numel(y), y{i} = y{i} - off(i); end
    else
        y = y - off;
    end
    data.OutputData = y;
end

function off = finnOffset(data, sys, off, nIter, copt)
    % Oppdaterer offset per eksperiment: snitt av (målt - simulert) med modellen holdt fast.
    for it = 1:nIter
        d = trekkFra(data, off);
        ysim = compare(d, sys, copt);
        ym = d.OutputData;
        if ~iscell(ysim), ysim = {ysim}; ym = {ym}; end
        for i = 1:numel(ysim)
            off(i) = off(i) + mean(ym{i} - ysim{i}.OutputData);
        end
    end
end
