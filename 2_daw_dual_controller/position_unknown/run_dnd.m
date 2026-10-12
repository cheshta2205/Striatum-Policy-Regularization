% run_dnd.m
% Daw, Niv & Dayan (2005) dual-controller model, implemented from their
% Supplementary Methods, on the four paradigms (protocols as in our sims).
% Two settings are reported:
%   gf = 0.999  main comparison (slower forgetting, so the model can acquire the
%               cued multi-step tasks)
%   gf = 0.98   Daw et al.'s published forgetting factor (supplement)
% All other parameters as published (dnd_params.m).
%
% Run from the 2_daw_dual_controller folder:
%   addpath('position_unknown');
%   run_dnd('yin', 0.999); run_dnd('castane', 0.999); run_dnd('turner', 0.999); run_dnd('mizes', 0.999);
%   (same with 0.98), then run_dnd('plot', 0.999) and run_dnd('plot', 0.98).
% Outputs: daw_results/dnd_<task>_gf<...>.mat, daw_results/log_dnd_*.txt,
%          figures_devaluation/fig_daw_noposition_uncued_gf<...>.png/.svg,
%          paper_FIGS/Robustness&VanillaRL/fig_daw_noposition_uncued_gf<...>.pdf

function run_dnd(task, gf)
here = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(here, '..', 'helper_functions')));
for d = {'figures_devaluation', fullfile('paper_FIGS', 'Robustness&VanillaRL'), 'daw_results'}
    if ~isfolder(fullfile(pwd, d{1})); mkdir(fullfile(pwd, d{1})); end
end
tag = sprintf('gf%s', strrep(sprintf('%g', gf), '.', 'p'));
ov = struct('gf', gf);
n = 25;
fn = @(t) fullfile('daw_results', sprintf('dnd_%s_%s.mat', t, tag));

switch task
    case 'yin';     rng(2205); R = dnd_yin(ov, n);     save(fn('yin'), 'R');
    case 'castane'; rng(2205); R = dnd_castane(ov, n); save(fn('castane'), 'R');
    case 'turner';  rng(2205); R = dnd_turner(ov, n);  save(fn('turner'), 'R');
    case 'mizes';   rng(2205); R = dnd_mizes(ov, n);   save(fn('mizes'), 'R');
    case 'plot'
        Y = load(fn('yin')); C = load(fn('castane')); T = load(fn('turner')); M = load(fn('mizes'));
        report(Y.R, C.R, T.R, M.R, gf);
        plot_column(Y.R, C.R, T.R, M.R, gf, tag);
        return
end
fprintf('Saved %s\n', fn(task));
end


function report(Y, C, T, M, gf)
fprintf('\n=== Daw et al. (2005) model, forgetting gf = %g ===\n', gf);
for g = 1:3
    fprintf('Yin     %-4s: valued=%.1f%%  devalued=%.1f%%  (dev vs val p=%.3g)\n', Y.labels{g}, ...
        mean(Y.pct_val(g,:)), mean(Y.pct_dev(g,:)), p2(Y.pct_dev(g,:), Y.pct_val(g,:)));
end
for g = 1:3
    fprintf('Castane %-4s: persev/rev=%.1f +/- %.1f | learn/rev=%.1f +/- %.1f\n', C.labels{g}, ...
        mean(C.persev(g,:)), sem(C.persev(g,:)), mean(C.learn(g,:)), sem(C.learn(g,:)));
end
fprintf('Castane persev: DMS-Sham p=%.3g DLS-Sham p=%.3g | learn: DMS-Sham p=%.3g DLS-Sham p=%.3g\n', ...
    p2(C.persev(2,:), C.persev(3,:)), p2(C.persev(1,:), C.persev(3,:)), p2(C.learn(2,:), C.learn(3,:)), p2(C.learn(1,:), C.learn(3,:)));
for g = 1:3
    fprintf('Turner  %-4s: correct seq (last block)=%.1f +/- %.1f | cued P1 first-try (last sess)=%.2f\n', ...
        T.labels{g}, mean(T.lastblock(g,:)), sem(T.lastblock(g,:)), mean(T.p1_first_try(g,:)));
end
for g = 1:2
    fprintf('Mizes   %-4s: CUE pre=%.2f post=%.2f | AUTO pre=%.2f post=%.2f\n', M.labels{g}, ...
        mean(M.cue_pre(g,:)), mean(M.cue_post(g,:)), mean(M.aut_pre(g,:)), mean(M.aut_post(g,:)));
end
end


function plot_column(Y, C, T, M, gf, tag)
f = figure('Position', [80 80 520 1300], 'Color', 'w'); fs = 13;
subplot(4,1,1); hold on;
md = mean(Y.pct_dev, 2); mv = mean(Y.pct_val, 2);
b = bar([md mv], 'grouped', 'BarWidth', 1);
b(1).FaceColor = [0 0 0]; b(2).FaceColor = [1 1 1]; b(1).EdgeColor = 'k'; b(2).EdgeColor = 'k';
errorbar(b(1).XEndPoints, md, sem2(Y.pct_dev), 'k.', 'LineWidth', 1.2);
errorbar(b(2).XEndPoints, mv, sem2(Y.pct_val), 'k.', 'LineWidth', 1.2);
set(gca, 'XTick', 1:3, 'XTickLabel', Y.labels, 'FontSize', fs); ylim([0 130]);
ylabel('% of training press rate'); title('A. Outcome devaluation');
legend({'Devalued', 'Valued'}, 'Location', 'northoutside', 'Orientation', 'horizontal'); legend boxoff;
subplot(4,1,2); hold on;
bar(mean(C.persev, 2), 'FaceColor', [0.5 0.5 0.5]);
errorbar(1:3, mean(C.persev, 2), sem2(C.persev), 'k.', 'LineWidth', 1.2);
set(gca, 'XTick', 1:3, 'XTickLabel', C.labels, 'FontSize', fs); ylim([0 25]);   % fixed axis across gf
ylabel({'Perseverative errors', '(per reversal)'}); title('B. Serial spatial reversal');
subplot(4,1,3); hold on;                               % curves across Phase 3, as in our Turner figure
tcol = [0.8 0 0; 0 0 0.8; 0 0 0];                      % DLS red, DMS blue, Sham black
tmk = {'^', 's', 'o'};                                 % DLS triangle, DMS square, Sham circle (as Turner Fig 2E in paper)
nb = size(T.blocks, 2); hl = gobjects(1, 3);
for g = 1:3
    Bk = squeeze(T.blocks(g, :, :));                   % blocks x animals
    hl(g) = errorbar(1:nb, mean(Bk, 2), sem2(Bk), ['-' tmk{g}], 'Color', tcol(g,:), 'LineWidth', 1.4, ...
        'MarkerSize', 6, 'MarkerFaceColor', tcol(g,:));
end
ch = 600 * (1/5)^5;                                    % chance: 600 trials x (1/5)^5
yline(ch, 'k--', 'LineWidth', 1);
set(gca, 'XTick', 1:nb, 'FontSize', fs); xlim([0.5 nb + 0.5]); ylim([0 400]);   % fixed axis across Daw versions
text(nb + 0.45, ch + 15, sprintf('chance = %.2f', ch), 'HorizontalAlignment', 'right', 'VerticalAlignment', 'bottom', 'FontSize', fs - 3);
xlabel('Block (3 sessions)'); ylabel({'Correct sequences', '(per block)'}); title('C. Skilled action sequencing');
legend(hl([3 1 2]), {'Sham', 'DLS', 'DMS'}, 'Location', 'north', 'Orientation', 'horizontal', 'FontSize', fs - 3); legend boxoff;
subplot(4,1,4); hold on;
Xd = {M.cue_pre, M.cue_post, M.aut_pre, M.aut_post};   % pre (intact) and post lesion
b = bar(cell2mat(cellfun(@(x) mean(x, 2), Xd, 'UniformOutput', false)), 'grouped');
fc = {[0.3 0.3 0.3], [0.3 0.3 0.3], [0.85 0.85 0.85], [0.85 0.85 0.85]};
for i = 1:4
    b(i).FaceColor = fc{i}; b(i).EdgeColor = 'k';
    if mod(i, 2) == 0; b(i).LineStyle = '--'; b(i).FaceAlpha = 0.5; end
    errorbar(b(i).XEndPoints, mean(Xd{i}, 2), sem2(Xd{i}), 'k.', 'LineWidth', 1.2);
end
yline(1/27, 'k--', 'LineWidth', 1);                    % chance: (1/3)^3
set(gca, 'XTick', 1:2, 'XTickLabel', M.labels, 'FontSize', fs); ylim([0 1.05]);
ylabel('Sequence accuracy'); title('D. Cued vs automatic sequencing');
legend(b, {'CUE pre', 'CUE post', 'AUTO pre', 'AUTO post'}, 'Location', 'northeast', 'NumColumns', 2); legend boxoff;
text(2.45, 0.1, 'chance = 1/27', 'HorizontalAlignment', 'right', 'FontSize', fs - 3);
sgtitle({'Daw, Niv & Dayan (2005) model, position unknown when uncued', sprintf('(DMS = tree search, DLS = cache; forgetting %g)', gf)}, 'FontSize', 13);
base = sprintf('fig_daw_noposition_uncued_%s', tag);
saveas(f, fullfile('figures_devaluation', [base '.png']));
print(f, fullfile('figures_devaluation', [base '.svg']), '-dsvg', '-painters');
set(f, 'Units', 'inches'); p = get(f, 'Position');
set(f, 'PaperUnits', 'inches', 'PaperPosition', [0 0 p(3) p(4)], 'PaperSize', [p(3) p(4)]);
print(f, fullfile('paper_FIGS', 'Robustness&VanillaRL', [base '.pdf']), '-dpdf', '-painters');
fprintf('Saved %s (.png/.svg/.pdf)\n', base);
end

function s = sem(x);  s = std(x) / sqrt(numel(x)); end
function s = sem2(X); s = std(X, [], 2) / sqrt(size(X, 2)); end
function p = p2(x, y); [~, p] = ttest2(x, y); end
