% plot_turner_dls_tau.m
% Supplementary figure: partial DLS lesions in Turner. Redraws from
% 1_main_simulations/figures_supp/turner_dls_tau_extended.mat (made by
% sim_turner_sequencing('dlstau') in 1_main_simulations, n = 25).
%   A: correct sequences per block, Sham, DMS and DLS at several tau
%   B: last-block correct sequences vs DLS tau (log y-axis)

function plot_turner_dls_tau(out)
% out: output folder (default figures_supp/ next to this script)
if nargin < 1; out = fullfile(fileparts(mfilename('fullpath')), 'figures_supp'); end
if ~isfolder(out); mkdir(out); end
t = char(964);   % tau as a Palatino character (no TeX math font)
fn = 'Palatino';
set(groot, 'defaultAxesFontName', fn, 'defaultTextFontName', fn, 'defaultLegendFontName', fn);
S = load(fullfile(fileparts(mfilename('fullpath')), '..', '1_main_simulations', 'figures_supp', 'turner_dls_tau_extended.mat'));
sem = @(X) std(X, [], 2) / sqrt(size(X, 2)); nb = size(S.Bs, 1);
f = figure('Position', [80 80 1100 430], 'Color', 'w');

% A
subplot(1, 2, 1); hold on;
rc = [0.45 0    0   ;    % tau 0     dark red
      0.85 0.1  0.1 ;    % tau 0.5   red
      0.95 0.45 0.05;    % tau 0.9   orange
      0.93 0.68 0.1 ;    % tau 0.95  amber
      0.98 0.55 0.6 ];   % tau 0.975 pink
h = gobjects(1, 2 + numel(S.ct));
h(1) = errorbar(1:nb, mean(S.Bs, 2), sem(S.Bs), '-o', 'Color', 'k', 'MarkerFaceColor', 'k', 'LineWidth', 1.5, 'MarkerSize', 6);
h(2) = errorbar(1:nb, mean(S.Bd, 2), sem(S.Bd), '-s', 'Color', [0 0 0.8], 'MarkerFaceColor', [0 0 0.8], 'LineWidth', 1.5, 'MarkerSize', 6);
for i = 1:numel(S.ct)
    h(2 + i) = errorbar(1:nb, mean(S.Bl{i}, 2), sem(S.Bl{i}), '-^', 'Color', rc(i,:), 'MarkerFaceColor', rc(i,:), ...
        'LineWidth', 1.5, 'MarkerSize', 6);
end
set(gca, 'XTick', 1:nb, 'FontSize', 12, 'FontName', fn); xlim([0.7 nb + 0.3]); box off;
xlabel('Block (3 sessions)'); ylabel('Correct sequences / block');
title('A. Partial DLS lesions across blocks', 'FontSize', 13);
legend(h, [{'Sham', 'DMS lesion'}, arrayfun(@(x) sprintf('DLS, %s = %g', t, x), S.ct, 'UniformOutput', false)], ...
    'Location', 'northwest', 'FontName', fn); legend boxoff;

% B (log y so the rise from tau = 0.5 is visible)
subplot(1, 2, 2); hold on;
lo = 0.05; hi = 400;
fill([-0.03 1.05 1.05 -0.03], [S.m_sham - S.s_sham, S.m_sham - S.s_sham, S.m_sham + S.s_sham, S.m_sham + S.s_sham], ...
    [0.88 0.88 0.88], 'EdgeColor', 'none');
plot([-0.03 1.05], [S.m_sham S.m_sham], 'k--', 'LineWidth', 1);
text(0.0, S.m_sham * 1.25, 'Sham', 'FontName', fn, 'FontSize', 11);
errorbar(S.taus, S.m, S.s, '-^', 'Color', [0.8 0 0], 'MarkerFaceColor', [0.8 0 0], 'LineWidth', 1.6, 'MarkerSize', 6);
set(gca, 'YScale', 'log', 'YTick', [0.1 1 10 100], 'YTickLabel', {'0.1', '1', '10', '100'}, ...
    'FontSize', 12, 'FontName', fn); ylim([lo hi]); xlim([-0.03 1.05]); box off;
xlabel(['DLS ' t ' (0 = full lesion, 1 = intact)']); ylabel('Correct sequences, last block (log scale)');
title(['B. Last block vs DLS ' t], 'FontSize', 13);

sgtitle(['Skilled action sequencing (Turner et al., 2022): simulated partial DLS lesions across ' t], 'FontSize', 14, 'FontWeight', 'bold', 'FontName', fn);
base = fullfile(out, 'fig_turner_dls_tau_extended');
saveas(f, [base '.png']); print(f, [base '.svg'], '-dsvg', '-painters');
exportgraphics(f, [base '.pdf'], 'ContentType', 'vector');
fprintf('Saved %s (.png/.svg/.pdf)\n', base);
end
