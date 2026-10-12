% make_fixed_beta_summary.m
% Summary figure for the fixed-beta control (R2 3e): one column per beta
% condition (schedule, beta = 1, 3, 10), one row per task, plotting the key
% measure of each task (mean +/- SEM, n = 25) from the per-animal results
% saved by run_fixed_beta (res_*.mat in each condition folder; the schedule
% column uses the main runs in 1_main_simulations).
% Rows share y-axes so magnitudes can be compared across conditions.
%
%   cd 3_fixed_beta; make_fixed_beta_summary
% Output: 3_fixed_beta/fig_fixed_beta_summary.png / .svg / .pdf

function make_fixed_beta_summary()
here  = fileparts(mfilename('fullpath'));
conds = {'schedule', 'beta1', 'beta3', 'beta10'};
ctit  = {'\beta schedule (main)', '\beta = 1 (fixed)', '\beta = 3 (fixed)', '\beta = 10 (fixed)'};
nC = numel(conds); fs = 11;
% Castane et al. 2010 Fig. 6C (errors accumulated over 3 reversals, read off the
% figure) divided by 3 -> per reversal; order Sham, DLS, DMS
data_persev = [61 68 127] / 3;
data_learn  = [70 62 54] / 3;

for c = 1:nC
    d = fullfile(here, conds{c});
    if strcmp(conds{c}, 'schedule'); d = fullfile(here, '..', '1_main_simulations'); end   % beta schedule = main runs
    Y(c) = load(fullfile(d, 'res_yin.mat'));      %#ok<AGROW>
    C(c) = load(fullfile(d, 'res_castane.mat'));  %#ok<AGROW>
    T(c) = load(fullfile(d, 'res_turner.mat'));   %#ok<AGROW>
    M(c) = load(fullfile(d, 'res_mizes.mat'));    %#ok<AGROW>
end

f = figure('Position', [40 40 1400 1150], 'Color', 'w');
ax = gobjects(4, nC);

% Row 1: Yin -- % of training press rate, devalued vs valued (DLS, DMS, Sham)
for c = 1:nC
    ax(1,c) = subplot(4, nC, c); hold on;
    md = mean(Y(c).pct_devalued, 2); mv = mean(Y(c).pct_valued, 2);
    b = bar([md mv], 'grouped', 'BarWidth', 1);
    b(1).FaceColor = [0 0 0]; b(2).FaceColor = [1 1 1]; b(1).EdgeColor = 'k'; b(2).EdgeColor = 'k';
    errorbar(b(1).XEndPoints, md, sem(Y(c).pct_devalued), 'k.', 'LineWidth', 1.1);
    errorbar(b(2).XEndPoints, mv, sem(Y(c).pct_valued),   'k.', 'LineWidth', 1.1);
    set(gca, 'XTick', 1:3, 'XTickLabel', {'DLS', 'DMS', 'Sham'}, 'FontSize', fs);
    title(ctit{c}, 'FontSize', fs + 2);
    if c == 1
        ylabel({'\bfA. Devaluation\rm', '% of training press rate'});
        legend({'Devalued', 'Valued'}, 'Location', 'north', 'NumColumns', 2, 'FontSize', fs - 2); legend boxoff;
    end
end

% Row 2: Castane -- perseverative errors per reversal (Sham, DLS, DMS)
for c = 1:nC
    ax(2,c) = subplot(4, nC, nC + c); hold on;
    P  = squeeze(mean(C(c).all_persev, 2));       % groups x animals (mean over reversals)
    Lr = squeeze(mean(C(c).all_learn, 2));
    b = bar([mean(P, 2) mean(Lr, 2)], 'grouped');
    b(1).FaceColor = [0.3 0.3 0.3]; b(2).FaceColor = [0.85 0.85 0.85]; b(1).EdgeColor = 'k'; b(2).EdgeColor = 'k';
    errorbar(b(1).XEndPoints, mean(P, 2),  sem(P),  'k.', 'LineWidth', 1.1);
    errorbar(b(2).XEndPoints, mean(Lr, 2), sem(Lr), 'k.', 'LineWidth', 1.1);
    set(gca, 'XTick', 1:3, 'XTickLabel', {'Sham', 'DLS', 'DMS'}, 'FontSize', fs);
    hd = plot(b(1).XEndPoints, data_persev, 'd', 'MarkerSize', 7, 'MarkerFaceColor', [0.85 0.33 0.1], 'MarkerEdgeColor', 'k');
    plot(b(2).XEndPoints, data_learn, 'd', 'MarkerSize', 7, 'MarkerFaceColor', [0.85 0.33 0.1], 'MarkerEdgeColor', 'k');
    if c == 1
        ylabel({'\bfB. Serial reversal\rm', 'Errors / reversal'});
        legend([b(1) b(2) hd], {'Perseverative', 'Learning', 'Data (Castañé 2010)'}, 'Location', 'northwest', 'FontSize', fs - 2); legend boxoff;
    end
end

% Row 3: Turner -- correct sequences per block across uncued Phase 3 (line plot,
% as in the main Turner figure; groups Sham, DLS, DMS, same colours)
tcol = [0 0 0; 0.8 0 0; 0 0 0.8];
for c = 1:nC
    ax(3,c) = subplot(4, nC, 2*nC + c); hold on;
    nb = size(T(c).correct_blocks, 2); hl = gobjects(1, 3);
    for g = 1:3
        Bk = squeeze(T(c).correct_blocks(g, :, :));   % blocks x animals
        hl(g) = errorbar(1:nb, mean(Bk, 2), sem(Bk), '-o', 'Color', tcol(g,:), 'LineWidth', 1.4, ...
            'MarkerSize', 4, 'MarkerFaceColor', tcol(g,:));
    end
    set(gca, 'XTick', 1:nb, 'FontSize', fs); xlim([0.5 nb + 0.5]);
    xlabel('Block (3 sessions)');
    if c == 1
        ylabel({'\bfC. Uncued sequence\rm', 'Correct seq. / block'});
        legend(hl, {'Sham', 'DLS', 'DMS'}, 'Location', 'northwest', 'FontSize', fs - 2); legend boxoff;
    end
end

% Row 4: Mizes -- full-sequence accuracy, CUE and AUTO, pre/post lesion (DLS, DMS)
for c = 1:nC
    ax(4,c) = subplot(4, nC, 3*nC + c); hold on;
    X = {M(c).cue_pre, M(c).cue_post, M(c).seq_pre, M(c).seq_post};
    b = bar(cell2mat(cellfun(@(x) mean(x, 2), X, 'UniformOutput', false)), 'grouped');
    fc = {[0.3 0.3 0.3], [0.3 0.3 0.3], [0.85 0.85 0.85], [0.85 0.85 0.85]};
    for i = 1:4
        b(i).FaceColor = fc{i}; b(i).EdgeColor = 'k';
        if mod(i, 2) == 0; b(i).LineStyle = '--'; b(i).FaceAlpha = 0.5; end
        errorbar(b(i).XEndPoints, mean(X{i}, 2), sem(X{i}), 'k.', 'LineWidth', 1.1);
    end
    set(gca, 'XTick', 1:2, 'XTickLabel', {'DLS', 'DMS'}, 'FontSize', fs);
    if c == 1; ylabel({'\bfD. Cued vs automatic\rm', 'Sequence accuracy'}); end
    if c == 2   % legend in an empty panel
        legend(b, {'CUE pre', 'CUE post', 'AUTO pre', 'AUTO post'}, 'Location', 'north', ...
            'NumColumns', 2, 'FontSize', fs - 2); legend boxoff;
    end
end

% shared y-axis within each row
ylims = {[0 135], [], [], [0 1.35]};   % headroom for legends
for r = 1:4
    if isempty(ylims{r})
        top = max(arrayfun(@(a) max(ylim(a)), ax(r, :)));
        ylims{r} = [0 top];
    end
    set(ax(r, :), 'YLim', ylims{r}, 'Box', 'off');
end

sgtitle('Fixed \beta control: no single fixed \beta reproduces all four paradigms', 'FontSize', fs + 3);
base = fullfile(here, 'fig_fixed_beta_summary');
saveas(f, [base '.png']);
print(f, [base '.svg'], '-dsvg', '-painters');
set(f, 'Units', 'inches'); p = get(f, 'Position');
set(f, 'PaperUnits', 'inches', 'PaperPosition', [0 0 p(3) p(4)], 'PaperSize', [p(3) p(4)]);
print(f, [base '.pdf'], '-dpdf', '-painters');
fprintf('Saved %s (.png/.svg/.pdf)\n', base);

% numbers behind the figure
for c = 1:nC
    P = squeeze(mean(C(c).all_persev, 2)); L = squeeze(T(c).correct_blocks(:, end, :));
    fprintf('%-9s Yin dev%% D/M/S = %5.1f %5.1f %5.1f | Castane persev S/DLS/DMS = %5.1f %5.1f %5.1f | Turner last S/DLS/DMS = %5.1f %5.1f %5.1f | Mizes AUTO pre->post DLS %.2f->%.2f DMS %.2f->%.2f\n', ...
        conds{c}, mean(Y(c).pct_devalued, 2), mean(P, 2), mean(L, 2), ...
        mean(M(c).seq_pre(1,:)), mean(M(c).seq_post(1,:)), mean(M(c).seq_pre(2,:)), mean(M(c).seq_post(2,:)));
end
end

function s = sem(X); s = std(X, [], 2) / sqrt(size(X, 2)); end
