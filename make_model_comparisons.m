% make_model_comparisons.m
% 5-page supplementary figure: our policy-regularization model (left column)
% vs a competing model (right column) on the 4 tasks, drawn as in the fixed-beta
% summary figure (Castane data marked, Turner as curves across blocks).
%   p1 vanilla RL (no pi0)
%   p2 Daw 2005, forgetting 0.98,  position known when uncued
%   p3 Daw 2005, forgetting 0.98,  position unknown when uncued
%   p4 Daw 2005, forgetting 0.999, position known when uncued
%   p5 Daw 2005, forgetting 0.999, position unknown when uncued
%   p6 fixed-beta control (k = 0): beta schedule vs fixed beta = 1, 3, 10
% Data (all n = 25, mean +/- SEM):
%   ours    1_main_simulations/res_*.mat (main runs)
%   vanilla 1_main_simulations/vanilla_run/res_*.mat  ('main_vanilla' mode, lambda = 0)
%   fixed b 3_fixed_beta/beta1|beta3|beta10/res_*.mat (k = k_uncued = 0)
%   Daw     2_daw_dual_controller/daw_results/ (position unknown; Yin, Castane for both versions)
%           2_daw_dual_controller/daw_stage_results/ (position known; Turner, Mizes)
% Paths are relative to this file (CODE_UPDATED/).

function make_model_comparisons(only, out)
% only: page numbers to draw (default all); out: output folder (default supp/model_comparisons)
set(groot, 'defaultAxesFontName', 'Palatino', 'defaultTextFontName', 'Palatino', ...   % Palatino for all text and numbers
    'defaultLegendFontName', 'Palatino', 'defaultColorbarFontName', 'Palatino');
root = fileparts(mfilename('fullpath'));   % CODE_UPDATED folder
if nargin < 2; out = fullfile(root, 'figures_supp', 'model_comparisons'); end
if ~isfolder(out); mkdir(out); end
ours = ourmodel(fullfile(root, '1_main_simulations'));
pages = {ourmodel(fullfile(root, '1_main_simulations', 'vanilla_run')), {'Vanilla RL (no \pi_0)', 'vanilla RL (no \pi_0)'}, 'vanilla';
         daw(0.98, true),   {'Daw et al. (2005), position observable', 'Daw et al. (2005): sequence position observable in uncued phases (forgetting 0.98)'},    'daw_gf0p98_position';
         daw(0.98, false),  {'Daw et al. (2005), position not observable', 'Daw et al. (2005): sequence position not observable in uncued phases (forgetting 0.98)'},  'daw_gf0p98_noposition';
         daw(0.999, true),  {'Daw et al. (2005), position observable', 'Daw et al. (2005): sequence position observable in uncued phases (forgetting 0.999)'},   'daw_gf0p999_position';
         daw(0.999, false), {'Daw et al. (2005), position not observable', 'Daw et al. (2005): sequence position not observable in uncued phases (forgetting 0.999)'}, 'daw_gf0p999_noposition'};
pages(end+1, :) = {{ourmodel(fullfile(root, '3_fixed_beta', 'beta1')), ourmodel(fullfile(root, '3_fixed_beta', 'beta3')), ...
    ourmodel(fullfile(root, '3_fixed_beta', 'beta10'))}, {[char(946) ' = 1 (fixed)'], [char(946) ' = 3 (fixed)'], [char(946) ' = 10 (fixed)']}, 'fixed_beta_k0'};
files = cell(1, size(pages, 1));
if nargin < 1 || isempty(only); only = 1:size(pages, 1); end
for p = only
    if p < size(pages, 1)
        f = draw_page({ours, pages{p,1}}, {'Policy-regularization model', pages{p,2}{1}}, ...
            ['Policy regularization vs. ' pages{p,2}{2}]);
    else
        f = draw_page([{ours}, pages{p,1}], [{[char(946) ' schedule (main)']}, pages{p,2}], ...
            ['Fixed-' char(946) ' control (k = 0): no single fixed ' char(946) ' reproduces all four tasks']);
    end
    base = fullfile(out, sprintf('p%d_%s', p, pages{p,3}));
    saveas(f, [base '.png']); print(f, [base '.svg'], '-dsvg', '-painters');
    exportgraphics(f, [base '.pdf'], 'ContentType', 'vector'); files{p} = [base '.pdf'];   % embeds Palatino (print -dpdf falls back to Courier)
    close(f);
end
if numel(only) == size(pages, 1); system(['pdfunite ' strjoin(cellfun(@(x) ['"' x '"'], files, 'UniformOutput', false), ' ') ...
    ' "' fullfile(root, 'figures_supp', 'model_comparisons.pdf') '"']); end
end


% all fields: groups in order Sham, DLS, DMS (Mizes: DLS, DMS); animals in columns
function M = ourmodel(d)
y = load(fullfile(d, 'res_yin.mat')); c = load(fullfile(d, 'res_castane.mat'));
t = load(fullfile(d, 'res_turner.mat')); k = load(fullfile(d, 'res_mizes.mat'));
M.dev = y.pct_devalued([3 1 2], :); M.val = y.pct_valued([3 1 2], :);     % stored DLS, DMS, Sham
M.per = squeeze(sum(c.all_persev, 2)); M.lrn = squeeze(sum(c.all_learn, 2));   % Sham, DLS, DMS; summed over reversals
M.blk = t.correct_blocks;                                                 % Sham, DLS, DMS x blocks x animals
M.miz = {k.cue_pre, k.cue_post, k.seq_pre, k.seq_post};                   % DLS, DMS
end

function D = daw(gf, position)
o = [3 1 2]; tag = sprintf('gf%s', strrep(sprintf('%g', gf), '.', 'p'));    % stored DLS, DMS, Sham
dd = fullfile(fileparts(mfilename('fullpath')), '2_daw_dual_controller');
L = @(d, t) load(fullfile(dd, d, sprintf('%s_%s.mat', t, tag)));
y = L('daw_results', 'dnd_yin'); c = L('daw_results', 'dnd_castane');
if position; t = L('daw_stage_results', 'dnd_stage_turner'); k = L('daw_stage_results', 'dnd_stage_mizes');
else;        t = L('daw_results', 'dnd_turner');             k = L('daw_results', 'dnd_mizes'); end
D.dev = y.R.pct_dev(o, :); D.val = y.R.pct_val(o, :);
D.per = 3 * c.R.persev(o, :); D.lrn = 3 * c.R.learn(o, :);              % stored per reversal -> summed
D.blk = t.R.blocks(o, :, :);
D.miz = {k.R.cue_pre, k.R.cue_post, k.R.aut_pre, k.R.aut_post};
end


function f = draw_page(cols, ttl, sgt)
nc = numel(cols);
f = figure('Position', [60 60 390 * nc 1180], 'Color', 'w'); fs = 11;
sem = @(X) std(X, [], 2) / sqrt(size(X, 2));
lab = {'Sham', 'DLS', 'DMS'};
data_persev = [61 68 127]; data_learn = [70 62 54];         % Castane et al. 2010 Fig 6C (accumulated), Sham, DLS, DMS
tcol = [0 0 0; 0.8 0 0; 0 0 0.8]; tmk = {'o', '^', 's'};      % Sham, DLS, DMS (as Turner Fig 2E)
yC = max([data_persev data_learn, cellfun(@(X) max([mean(X.per, 2) + sem(X.per); mean(X.lrn, 2) + sem(X.lrn)]), cols)]) * 1.3;
for j = 1:nc
    X = cols{j};
    % Yin
    subplot(4, nc, j); hold on;
    b = bar([mean(X.dev, 2) mean(X.val, 2)], 'grouped', 'BarWidth', 1);
    b(1).FaceColor = 'k'; b(2).FaceColor = 'w'; b(1).EdgeColor = 'k'; b(2).EdgeColor = 'k';
    errorbar(b(1).XEndPoints, mean(X.dev, 2), sem(X.dev), 'k.', 'LineWidth', 1.1);
    errorbar(b(2).XEndPoints, mean(X.val, 2), sem(X.val), 'k.', 'LineWidth', 1.1);
    set(gca, 'XTick', 1:3, 'XTickLabel', lab, 'FontSize', fs); ylim([0 135]);
    ylabel({'\bfOutcome devaluation', '\rm% of training press rate'});
    title(ttl{j}, 'FontSize', fs + 1);
    if j == 1; legend({'Devalued', 'Valued'}, 'Location', 'north', 'NumColumns', 2); legend boxoff; end
    % Castane
    subplot(4, nc, nc + j); hold on;
    b = bar([mean(X.per, 2) mean(X.lrn, 2)], 'grouped');
    b(1).FaceColor = [0.35 0.35 0.35]; b(2).FaceColor = [0.85 0.85 0.85]; b(1).EdgeColor = 'k'; b(2).EdgeColor = 'k';
    errorbar(b(1).XEndPoints, mean(X.per, 2), sem(X.per), 'k.', 'LineWidth', 1.1);
    errorbar(b(2).XEndPoints, mean(X.lrn, 2), sem(X.lrn), 'k.', 'LineWidth', 1.1);
    hd = plot(b(1).XEndPoints, data_persev, 'd', 'MarkerSize', 7, 'MarkerFaceColor', [0.85 0.33 0.1], 'MarkerEdgeColor', 'k');
    plot(b(2).XEndPoints, data_learn, 'd', 'MarkerSize', 7, 'MarkerFaceColor', [0.85 0.33 0.1], 'MarkerEdgeColor', 'k');
    set(gca, 'XTick', 1:3, 'XTickLabel', lab, 'FontSize', fs); ylim([0 yC]);
    ylabel({'\bfSerial reversal', '\rmErrors (summed over', '3 reversals)'});
    if j == 1; legend([b(1) b(2) hd], {'Perseverative', 'Learning', 'Data (Castañé 2010)'}, 'Location', 'northwest'); legend boxoff; end
    % Turner
    subplot(4, nc, 2*nc + j); hold on;
    nb = size(X.blk, 2); hl = gobjects(1, 3);
    for g = 1:3
        Bk = squeeze(X.blk(g, :, :));
        hl(g) = errorbar(1:nb, mean(Bk, 2), sem(Bk), ['-' tmk{g}], 'Color', tcol(g,:), 'LineWidth', 1.4, ...
            'MarkerSize', 6, 'MarkerFaceColor', tcol(g,:));
    end
    set(gca, 'XTick', 1:nb, 'FontSize', fs); xlim([0.7 nb + 0.3]); ylim([-15 640]);
    xlabel('Block (3 sessions)'); ylabel({'\bfSkilled sequencing', '\rmCorrect sequences / block'});
    if j == 1; legend(hl, lab, 'Location', 'northwest'); legend boxoff; end
    % Mizes
    subplot(4, nc, 3*nc + j); hold on;
    b = bar(cell2mat(cellfun(@(x) mean(x, 2), X.miz, 'UniformOutput', false)), 'grouped');
    fc = {[0.3 0.3 0.3], [0.3 0.3 0.3], [0.85 0.85 0.85], [0.85 0.85 0.85]};
    for i = 1:4
        b(i).FaceColor = fc{i}; b(i).EdgeColor = 'k';
        if mod(i, 2) == 0; b(i).LineStyle = '--'; b(i).FaceAlpha = 0.5; end
        errorbar(b(i).XEndPoints, mean(X.miz{i}, 2), sem(X.miz{i}), 'k.', 'LineWidth', 1.1);
    end
    yline(1/27, 'k--');
    set(gca, 'XTick', 1:2, 'XTickLabel', {'DLS lesion', 'DMS lesion'}, 'FontSize', fs); ylim([0 1.35]);
    ylabel({'\bfCued vs automatic', '\rmSequence accuracy'});
    if j == 1; legend(b, {'CUE pre', 'CUE post', 'AUTO pre', 'AUTO post'}, 'Location', 'north', 'NumColumns', 2); legend boxoff; end
end
sgtitle(sgt, 'FontSize', fs + 2, 'FontWeight', 'bold');
end
