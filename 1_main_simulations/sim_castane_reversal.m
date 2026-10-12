% sim_castane_reversal.m -- serial spatial reversal (Castane et al., 2010), Fig. 3;
% panel C sums errors over the 3 reversals, as in Castane et al. (2010) Fig. 6C.
% Modes (n = 25 agents per group, rng(2205)):
%   'main'          main simulation and figure; saves per-agent results res_*.mat
%   'sweep'         lesion-parameter robustness sweep (Fig. S1), rng reset at each sweep point
%   'vanilla'       side-by-side check vs vanilla RL
%   'main_vanilla'  main protocol with the default policy removed in every group (Fig. S2);
%                   outputs (incl. res_*.mat) go to vanilla_run/
% cheshta bhatia, may 1 2026

% Castañé et al. (2010) serial spatial reversal — final version, aligned
% with the policy-compression framework (Lai & Gershman 2021; Fox, Pakman & Tishby 2016):


% Task structure:
%   Phase 1 - Training        a* = 1 (left lever rewarded). 
%   Phase 2 - Surgery + retention  Apply lesion.
%   Phase 3 - 3 serial reversals  correct a flips each reversal. 

% State/action:
%   S = {s_1} (single state, both levers always available).
%   A = {1=left, 2=right, 3=no-press}.

function sim_castane_reversal(mode)

addpath(genpath(fullfile(fileparts(mfilename('fullpath')), 'helper_functions')));
if ~exist('figures_supp', 'dir'); mkdir('figures_supp'); end
if nargin < 1; mode = 'main'; end
rng(2205);

% Fig. S2: whole main protocol with the default policy removed in every group
% (tau = 0, vanilla soft-Q). Run with: sim_castane_reversal('main_vanilla')
if strcmp(mode, 'main_vanilla')
    if ~exist('vanilla_run', 'dir'); mkdir('vanilla_run'); end
    here = pwd; cd('vanilla_run'); setappdata(0, 'NO_PI0', true);
    cleanup = onCleanup(@() restore_after_vanilla(here));
    mode = 'main';
end

% Robustness sweep over the chosen lesion magnitudes (tau, alpha_Q).
% Run with: sim_castane_reversal('sweep')
if strcmp(mode, 'sweep')
    run_castane_sweep();
    return;
end

% Model comparison vs vanilla RL 
if strcmp(mode, 'vanilla')
    run_castane_compare();
    return;
end

% specify the Parameters
n_animals         = 25;   % N25 (was 10)
n_train_sess      = 50;    
n_trials_per_sess = 70;
block_size        = 10;
criterion_hits    = 9;        % 9/10 correct in a block = criterion (same as paper)
max_rev_sess      = 50;       %
max_ret_sess      = 5;        % 
max_between_rev_ret = 1;      % between-reversals retention: paper specifies 1 session 
r_correct         = 1;
n_reversals       = 3;

% classification (Castañé et al. 2010)
persev_rate = 44 / 70;  % same as Castañé paper

lesion_groups = {'no_lesion', 'DLS', 'DMS'};
group_labels  = {'Sham', 'DLS lesion', 'DMS lesion'};
n_groups      = length(lesion_groups);

all_trials = zeros(n_groups, n_reversals, n_animals);
all_errors = zeros(n_groups, n_reversals, n_animals);
all_persev = zeros(n_groups, n_reversals, n_animals);
all_learn  = zeros(n_groups, n_reversals, n_animals);
ret_trials = zeros(n_groups, n_reversals, n_animals);
ret_errors = zeros(n_groups, n_reversals, n_animals);

for animal = 1:n_animals

    % Phase 1: Training 
    correct_lever = 1; %left lever rewarded in ph 1 
    agent_sham    = make_agent('no_lesion');
    Q0     = zeros(1, 3);
    pi0_0  = ones(3, 3) / 3;          
    beta0  = agent_sham.beta0;
    prev_a0 = 1;
    [~, ~, ~, ~, Q0, pi0_0, beta0, prev_a0, ~] = run_to_criterion( ...
        agent_sham, Q0, pi0_0, beta0, prev_a0, correct_lever, ...
        n_train_sess, n_trials_per_sess, block_size, criterion_hits, ...
        r_correct, persev_rate);

    % lesion group 
    for g = 1:n_groups
        lesion = lesion_groups{g};

        Q      = Q0;
        pi0    = pi0_0;
        beta   = beta0;
        prev_a = prev_a0;

        % SURGERY
        agent       = make_agent(lesion);
        agent.beta0 = beta;

        % Phase 2: Post-surgery retention check phase 
        [~, ~, ~, ~, Q, pi0, beta, prev_a, ~] = run_to_criterion( ...
            agent, Q, pi0, beta, prev_a, correct_lever, max_ret_sess, ...
            n_trials_per_sess, block_size, criterion_hits, r_correct, ...
            persev_rate);

        % Slow pi0 after initial training -- once formed, consolidated behav update slowly
        agent.lrate_pi0 = agent.lrate_pi0/2;   % FINAL (paper /10)

        % Phase 3: Three serial reversals
        rev_correct = correct_lever;
        for rev = 1:n_reversals
            rev_correct = 3 - rev_correct;   % flip 1<->2 rewarded lever i.d. 

            [trials, errors, persev, learn, Q, pi0, beta, prev_a, ~] = run_to_criterion( ...
                agent, Q, pi0, beta, prev_a, rev_correct, max_rev_sess, ...
                n_trials_per_sess, block_size, criterion_hits, r_correct, ...
                persev_rate);
            all_trials(g, rev, animal) = trials;
            all_errors(g, rev, animal) = errors;
            all_persev(g, rev, animal) = persev;
            all_learn(g, rev, animal)  = learn;

            % Retention check (paper: exactly 1 session)
            [rt, re, ~, ~, Q, pi0, beta, prev_a, ~] = run_to_criterion( ...
                agent, Q, pi0, beta, prev_a, rev_correct, max_between_rev_ret, ...
                n_trials_per_sess, block_size, criterion_hits, r_correct, ...
                persev_rate);
            ret_trials(g, rev, animal) = rt;
            ret_errors(g, rev, animal) = re;
        end

        fprintf('=== %s animal %d ===\n', group_labels{g}, animal);
        for rev = 1:n_reversals
            fprintf('  Rev%d: trials=%3d errors=%3d persev=%3d learn=%3d\n', rev, ...
                all_trials(g,rev,animal), all_errors(g,rev,animal), ...
                all_persev(g,rev,animal), all_learn(g,rev,animal));
        end
    end
end


for g = 1:n_groups
    fprintf('\n=== %s — group means ===\n', group_labels{g});
    for rev = 1:n_reversals
        fprintf('  Rev%d: trials=%.1f errors=%.1f persev=%.1f learn=%.1f\n', rev, ...
            mean(all_trials(g,rev,:)), mean(all_errors(g,rev,:)), ...
            mean(all_persev(g,rev,:)), mean(all_learn(g,rev,:)));
    end
end

save(fullfile(pwd,'res_castane.mat'),'all_persev','all_learn','group_labels');   % per-agent results (Figs. S2, S7)
% Q and pi0 heatmaps (Sham, end of initial training) 
save_qpi0_castane(Q0, pi0_0);   % N25: heatmaps re-enabled (saved inside this folder)

% Stats: DMS vs Sham, DLS vs Sham 
sham_persev = squeeze(mean(all_persev(1,:,:), 2));
dls_persev  = squeeze(mean(all_persev(2,:,:), 2));
dms_persev  = squeeze(mean(all_persev(3,:,:), 2));
sham_learn  = squeeze(mean(all_learn(1,:,:), 2));
dls_learn   = squeeze(mean(all_learn(2,:,:), 2));
dms_learn   = squeeze(mean(all_learn(3,:,:), 2));
% Lesion first, Sham second -> t and d are positive when lesion exceeds Sham
[~, p_dms_p, ~, s_dms_p] = ttest2(dms_persev, sham_persev);
[~, p_dls_p, ~, s_dls_p] = ttest2(dls_persev, sham_persev);
[~, p_dms_l, ~, s_dms_l] = ttest2(dms_learn,  sham_learn);
[~, p_dls_l, ~, s_dls_l] = ttest2(dls_learn,  sham_learn);

fprintf('\n=== Stats: perseverative errors (collapsed) ===\n');
fprintf('  Sham=%.1f  DLS=%.1f  DMS=%.1f\n', mean(sham_persev), mean(dls_persev), mean(dms_persev));
fprintf('  DMS vs Sham: t(%d)=%.2f, p=%.3e, d=%.2f %s\n', s_dms_p.df, s_dms_p.tstat, p_dms_p, cohend(dms_persev, sham_persev), sig_str(p_dms_p));
fprintf('  DLS vs Sham: t(%d)=%.2f, p=%.3e, d=%.2f %s\n', s_dls_p.df, s_dls_p.tstat, p_dls_p, cohend(dls_persev, sham_persev), sig_str(p_dls_p));
fprintf('\n=== Stats: learning errors (collapsed) ===\n');
fprintf('  Sham=%.1f  DLS=%.1f  DMS=%.1f\n', mean(sham_learn), mean(dls_learn), mean(dms_learn));
fprintf('  DMS vs Sham: t(%d)=%.2f, p=%.3e, d=%.2f %s\n', s_dms_l.df, s_dms_l.tstat, p_dms_l, cohend(dms_learn, sham_learn), sig_str(p_dms_l));
fprintf('  DLS vs Sham: t(%d)=%.2f, p=%.3e, d=%.2f %s\n', s_dls_l.df, s_dls_l.tstat, p_dls_l, cohend(dls_learn, sham_learn), sig_str(p_dls_l));

% Plotting (Castañé Fig 5/6 style)
colors = [1.0 1.0 1.0;   % Sham
          0.6 0.6 0.6;   % DLS
          0.0 0.0 0.0];  % DMS

figure('Position', [80 80 900 650]);
sgtitle('Castañé et al. (2010)', 'FontSize', 12);

datasets = {all_trials, all_errors; ret_trials, ret_errors};
row_labels = {'(A) Reversals', '(B) Retentions'};
col_ylabs = {'Trials', 'Errors'};
xlabs_rev = {'Rev1','Rev2','Rev3'};
xlabs_ret = {'Ret1','Ret2','Ret3'};

for row = 1:2
    xl = xlabs_rev; if row == 2; xl = xlabs_ret; end
    for col = 1:2
        subplot(2, 2, (row-1)*2 + col); hold on;
        dat = datasets{row, col};
        bdata = zeros(n_reversals, n_groups);
        edata = zeros(n_reversals, n_groups);
        for g = 1:n_groups
            bdata(:,g) = squeeze(mean(dat(g,:,:), 3));
            edata(:,g) = squeeze(std(dat(g,:,:), [], 3)) / sqrt(n_animals);
        end
        b = bar(bdata, 'grouped');
        for g = 1:n_groups
            b(g).FaceColor = colors(g,:);
            b(g).EdgeColor = 'k';
        end
        for g = 1:n_groups
            errorbar(b(g).XEndPoints, bdata(:,g)', edata(:,g)', 'k.', 'LineWidth', 1);
        end
        set(gca, 'XTick', 1:n_reversals, 'XTickLabel', xl, 'FontSize', 9);
        ylabel(col_ylabs{col}, 'FontSize', 9);
        if col == 1
            title(row_labels{row}, 'FontSize', 10, 'FontWeight', 'bold');
        end
        if row == 1 && col == 2
            legend(group_labels, 'Location', 'northeast', 'FontSize', 8);
        end
        ymax = max(bdata(:) + edata(:)) * 1.2;
        ylim([0 max(ymax, 1)]); hold off;
    end
end

if ~exist('figures_devaluation', 'dir'); mkdir('figures_devaluation'); end
saveas(gcf, 'figures_devaluation/fig5_castane_final.png'); print(gcf, 'figures_devaluation/fig5_castane_final.svg', '-dsvg', '-painters');   % SVG export
fprintf('\nSaved: figures_devaluation/fig5_castane_final.png\n');

figure('Position', [80 80 450 900]);
sgtitle('Castañé et al. (2010) — Perseverative & learning errors', 'FontSize', 12);

bdata_p = zeros(n_reversals, n_groups); edata_p = zeros(n_reversals, n_groups);
bdata_l = zeros(n_reversals, n_groups); edata_l = zeros(n_reversals, n_groups);
for g = 1:n_groups
    bdata_p(:,g) = squeeze(mean(all_persev(g,:,:), 3));
    edata_p(:,g) = squeeze(std(all_persev(g,:,:), [], 3)) / sqrt(n_animals);
    bdata_l(:,g) = squeeze(mean(all_learn(g,:,:), 3));
    edata_l(:,g) = squeeze(std(all_learn(g,:,:), [], 3)) / sqrt(n_animals);
end
shared_ymax = max([bdata_p(:) + edata_p(:); bdata_l(:) + edata_l(:)]) * 1.2;
shared_ymax = max(shared_ymax, 1);

% (A) Perseverative errors per reversal
subplot(3, 1, 1); hold on;
b = bar(bdata_p, 'grouped');
for g = 1:n_groups
    b(g).FaceColor = colors(g,:); b(g).EdgeColor = 'k';
end
for g = 1:n_groups
    errorbar(b(g).XEndPoints, bdata_p(:,g)', edata_p(:,g)', 'k.', 'LineWidth', 1.2);
end
set(gca, 'XTick', 1:3, 'XTickLabel', {'Rev1','Rev2','Rev3'}, 'FontSize', 11, 'LineWidth', 1.2);
ylabel('Number of errors', 'FontSize', 11);
title('(A) Perseverative errors', 'FontSize', 12, 'FontWeight', 'bold');
legend(group_labels, 'Location', 'northeast', 'FontSize', 9);
ylim([0 shared_ymax]); hold off;

% (B) Learning errors per reversal
subplot(3, 1, 2); hold on;
b = bar(bdata_l, 'grouped');
for g = 1:n_groups
    b(g).FaceColor = colors(g,:); b(g).EdgeColor = 'k';
end
for g = 1:n_groups
    errorbar(b(g).XEndPoints, bdata_l(:,g)', edata_l(:,g)', 'k.', 'LineWidth', 1.2);
end
set(gca, 'XTick', 1:3, 'XTickLabel', {'Rev1','Rev2','Rev3'}, 'FontSize', 11, 'LineWidth', 1.2);
ylabel('Number of errors', 'FontSize', 11);
title('(B) Learning errors', 'FontSize', 12, 'FontWeight', 'bold');
ylim([0 shared_ymax]); hold off;

% (C) Summed across the 3 reversals (Castane Fig 6C: accumulated across reversals)
save('figures_devaluation/castane_final_data.mat', 'all_persev', 'all_learn', 'all_trials', 'all_errors', 'group_labels');
subplot(3, 1, 3); hold on;
persev_mn = zeros(n_groups, 1); persev_se = zeros(n_groups, 1);
learn_mn  = zeros(n_groups, 1); learn_se  = zeros(n_groups, 1);
for g = 1:n_groups
    pm = squeeze(sum(all_persev(g,:,:), 2));  
    lm = squeeze(sum(all_learn(g,:,:),  2));
    persev_mn(g) = mean(pm); persev_se(g) = std(pm) / sqrt(n_animals);
    learn_mn(g)  = mean(lm); learn_se(g)  = std(lm) / sqrt(n_animals);
end
b = bar([persev_mn, learn_mn]', 'grouped');
for g = 1:n_groups
    b(g).FaceColor = colors(g,:); b(g).EdgeColor = 'k';
end
for g = 1:n_groups
    errorbar(b(g).XEndPoints, [persev_mn(g), learn_mn(g)], ...
             [persev_se(g),  learn_se(g)],  'k.', 'LineWidth', 1);
end
% Significance  —
ymax_p = max(persev_mn + persev_se);
ymax_l = max(learn_mn + learn_se);

% Perseverative errors 
draw_sig_marker(b(1).XEndPoints(1), b(2).XEndPoints(1), ymax_p + 15, p_dls_p);   % DLS vs Sham
draw_sig_marker(b(1).XEndPoints(1), b(3).XEndPoints(1), ymax_p + 35, p_dms_p);   % DMS vs Sham

% Learning errors 
draw_sig_marker(b(1).XEndPoints(2), b(2).XEndPoints(2), ymax_l + 15, p_dls_l);   % DLS vs Sham
draw_sig_marker(b(1).XEndPoints(2), b(3).XEndPoints(2), ymax_l + 35, p_dms_l);   % DMS vs Sham
set(gca, 'XTick', [1 2], 'XTickLabel', {'Perseverative', 'Learning'}, 'FontSize', 11, 'LineWidth', 1.2);
ylabel('Number of errors', 'FontSize', 11);
title('(C) Accumulated across reversals', 'FontSize', 12, 'FontWeight', 'bold');
ylim([0 max([persev_mn; learn_mn] + [persev_se; learn_se]) * 1.4]); hold off;

saveas(gcf, 'figures_devaluation/fig6_castane_final_sum.png'); print(gcf, 'figures_devaluation/fig6_castane_final_sum.svg', '-dsvg', '-painters');   % SVG export
fprintf('Saved: figures_devaluation/fig6_castane_final_sum.png\n');
fprintf('Summed: persev %s | learn %s\n', mat2str(persev_mn',3), mat2str(learn_mn',3));


line_colors = [0.55 0.55 0.55;   % Sham
               0.55 0.75 0.55;   % DLS
               0.25 0.45 0.75];  % DMS
mk = {'o', 's', '^'};

figure('Position', [80 80 1000 400]);
sgtitle('Castañé — line plots across reversals', 'FontSize', 11);

line_data  = {all_trials, all_errors, all_persev, all_learn};
line_ylabs = {'Trials to criterion', 'Errors to criterion', 'Perseverative errors', 'Learning errors'};
line_titles = {'Trials', 'Errors', 'Perseverative', 'Learning'};

for p = 1:4
    subplot(1, 4, p); hold on;
    dat = line_data{p};
    for g = 1:n_groups
        ym = squeeze(mean(dat(g,:,:), 3));
        ye = squeeze(std(dat(g,:,:), [], 3)) / sqrt(n_animals);
        errorbar(1:n_reversals, ym, ye, ['-' mk{g}], ...
            'Color', line_colors(g,:), 'LineWidth', 1.8, ...
            'MarkerFaceColor', line_colors(g,:), 'MarkerSize', 7, ...
            'DisplayName', group_labels{g});
    end
    set(gca, 'XTick', 1:3, 'XTickLabel', {'Rev1','Rev2','Rev3'}, 'FontSize', 9);
    ylabel(line_ylabs{p}, 'FontSize', 9);
    title(line_titles{p}, 'FontSize', 10);
    if p == 1; legend('Location','northeast','FontSize',8); end
    ym = squeeze(mean(dat, 3)); ye = squeeze(std(dat, [], 3)) / sqrt(n_animals);
    ylim([0 max(ym(:) + ye(:)) * 1.2]); hold off;
end

saveas(gcf, 'figures_devaluation/fig_line_castane_final.png'); print(gcf, 'figures_devaluation/fig_line_castane_final.svg', '-dsvg', '-painters');   % SVG export
fprintf('Saved: figures_devaluation/fig_line_castane_final.png\n');

end



% Run sessions until criterion 
function [trials_to_crit, errors_to_crit, persev_errors, learn_errors, ...
          Q_out, pi0_out, beta_out, prev_a_out, n_sess_used] = run_to_criterion( ...
          agent, Q_in, pi0_in, beta_in, prev_a_in, correct_lever, max_sess, ...
          n_trials, block_size, criterion_hits, r_correct, persev_rate)

Q      = Q_in;
pi0    = pi0_in;
beta   = beta_in;
prev_a = prev_a_in;

trials_to_crit = 0;
errors_to_crit = 0;
persev_errors  = 0;
learn_errors   = 0;
old_lever      = 3 - correct_lever;   

for sess = 1:max_sess
    sess_errors    = 0;
    sess_old_lever = 0;
    sess_trials    = 0;
    crit_met       = false;

    n_blocks = floor(n_trials / block_size);
    for blk = 1:n_blocks
        block_correct = 0;
        for t = 1:block_size
            [a, policy] = sample_action(Q, pi0(prev_a, :), beta, agent.lambda);

            r = r_correct * (a == correct_lever);
            if a ~= correct_lever
                sess_errors = sess_errors + 1;
                if a == old_lever
                    sess_old_lever = sess_old_lever + 1;
                end
            else
                block_correct = block_correct + 1;
            end

            Vstar = soft_value(Q, pi0(a, :), beta, agent.lambda);
            delta = r + agent.gamma * Vstar - Q(a);
            Q(a)  = Q(a) + agent.lrate_Q * delta;

           
            if agent.lrate_pi0 > 0
                pi0(prev_a, :) = pi0(prev_a, :) + agent.lrate_pi0 * (policy - pi0(prev_a, :));
                pi0(prev_a, :) = max(pi0(prev_a, :), 1e-12);
                pi0(prev_a, :) = pi0(prev_a, :) / sum(pi0(prev_a, :));
            end

            if agent.k > 0 && beta < agent.beta_max
                beta = beta + agent.k;
            end

            prev_a = a;
            sess_trials = sess_trials + 1;
        end

        if block_correct >= criterion_hits
            crit_met = true;
            break;
        end
    end

    trials_to_crit = trials_to_crit + sess_trials;
    errors_to_crit = errors_to_crit + sess_old_lever;   % CASTANE CRITERION: wrong-lever presses only (was sess_errors)

   
    % CASTANE CRITERION (Castañé et al. 2010, Methods 2.6):
    % errors = presses on the wrong (previously correct) lever; no-press is an
    % omission, not an error. Each session is classified by a two-tailed
    % binomial test vs chance: above chance -> perseverative errors;
    % below chance -> accurate (errors not counted as learning); chance -> learning.
    if sess_trials > 0
        kerr = sess_old_lever; N = sess_trials;
        p_hi = 1 - binocdf(kerr - 1, N, 0.5);   % P(X >= k)
        p_lo = binocdf(kerr, N, 0.5);           % P(X <= k)
        if 2 * p_hi < 0.05
            persev_errors = persev_errors + kerr;
        elseif 2 * p_lo < 0.05
            % accurate session
        else
            learn_errors = learn_errors + kerr;
        end
    end

    if crit_met; break; end
end

Q_out       = Q;
pi0_out     = pi0;
beta_out    = beta;
prev_a_out  = prev_a;
n_sess_used = sess;
end

% functions
function [a, policy] = sample_action(Q_row, pi0_row, beta, lambda)
if lambda == 0
    d = beta * Q_row;
else
    pi0_safe = max(pi0_row, 1e-12);
    d = beta * Q_row + lambda * log(pi0_safe);
end
log_policy = d - logsumexp(d);
policy     = exp(log_policy);
policy     = policy / sum(policy);
a          = fastrandsample(policy);
end


function V = soft_value(Q_row, pi0_row, beta, lambda)
% V*(s) = (1/beta) log sum_a [pi0(a|a_prev)^lambda * exp(beta * Q(s,a))]
if lambda == 0
    N = length(Q_row);
    log_terms = beta * Q_row - log(N);
else
    pi0_safe  = max(pi0_row, 1e-12);
    log_terms = beta * Q_row + lambda * log(pi0_safe);
end
V = logsumexp(log_terms) / beta;
end


function lse = logsumexp(x)
m = max(x);
if isinf(m)
    lse = m;
else
    lse = m + log(sum(exp(x - m)));
end
end


function s = sig_str(p)
if p < 0.001;     s = '(***)';
elseif p < 0.01;  s = '(**)';
elseif p < 0.05;  s = '(*)';
else;             s = '(n.s.)';
end
end


function d = cohend(a, b)
a = a(:); b = b(:);
na = numel(a); nb = numel(b);
sp = sqrt(((na-1)*var(a) + (nb-1)*var(b)) / (na+nb-2));
d  = (mean(a) - mean(b)) / sp;
end


function draw_sig_marker(x1, x2, y, p)
if p < 0.001
    label = '***';
elseif p < 0.01
    label = '**';
elseif p < 0.05
    label = '*';
else
    return;   %
end
line([x1 x2], [y y], 'Color', 'k', 'LineWidth', 1);
text(mean([x1 x2]), y + 2, label, 'FontSize', 13, 'HorizontalAlignment', 'center');
end


function agent = make_agent(lesion, ov)
if nargin < 2; ov = struct(); end
agent.lesion    = lesion;
agent.gamma     = 0.9;
agent.beta0     = 0.5;
agent.beta_max  = 10;
agent.lrate_Q   = 0.05;    % NEWPARAMS (was 0.005)
agent.lrate_pi0 = 0.005;
agent.k         = 0.003;    % FINAL (paper 0.001)
lambda_sd = 0.05;
agent.lambda = 1.0 + lambda_sd * randn();

if strcmp(lesion, 'DMS')
    agent.lrate_Q = 0.025;   % NEWPARAMS DMS (was 0.001)
    agent.lambda  = 1.05 + lambda_sd * randn();   % TAU105: DMS tau kept at paper value 1.05
elseif strcmp(lesion, 'DLS')
    agent.lambda  = max(0.0 + 0.05 * randn(), 0);
end

% sweeps
if isfield(ov, 'tau_mean')
    agent.lambda = max(ov.tau_mean + lambda_sd * randn(), 0);
end
if isfield(ov, 'alpha_div')
    agent.lrate_Q = 0.05 / ov.alpha_div;   % NEWPARAMS base (was 0.005)
end
% vanilla RL: (no pi0 in policy)
if (isfield(ov, 'vanilla') && ov.vanilla) || no_pi0()
    agent.lambda = 0;
end
end


% MODEL COMPARISON: policy-regularization model vs vanilla RL.
function run_castane_compare()
P.n_animals           = 25;
P.n_train_sess        = 50;
P.n_trials_per_sess   = 70;
P.block_size          = 10;
P.criterion_hits      = 9;
P.max_rev_sess        = 50;
P.max_ret_sess        = 5;
P.max_between_rev_ret  = 1;
P.r_correct           = 1;
P.n_reversals         = 3;
P.persev_rate         = 44 / 70;

lesion_groups = {'DLS', 'DMS', 'no_lesion'};
group_labels  = {'DLS', 'DMS', 'Sham'};
nG = numel(lesion_groups);

variants      = {struct(),  struct('vanilla', true)};
variant_names = {'Policy-regularization model', 'Vanilla RL (no \pi_0)'};

mean_p = zeros(nG, 2); sem_p = zeros(nG, 2);
for v = 1:numel(variants)
    for g = 1:nG
        [mean_p(g,v), sem_p(g,v)] = castane_group_persev(lesion_groups{g}, variants{v}, P);
        fprintf('[%s] %s: persev=%.1f +/- %.1f\n', variant_names{v}, group_labels{g}, mean_p(g,v), sem_p(g,v));
    end
end

fontsize_label = 14; fontsize_tick = 13; fontsize_title = 15; fontsize_sgt = 16;
colors = [0.5 0.5 0.5];   
y_hi = max(mean_p(:) + sem_p(:)) * 1.15;
figure('Position', [80 80 1000 430]);
for v = 1:2
    subplot(1, 2, v); hold on;
    b = bar(mean_p(:,v), 'FaceColor', 'flat');
    for g = 1:nG; b.CData(g,:) = colors; end
    errorbar(1:nG, mean_p(:,v), sem_p(:,v), 'k.', 'LineWidth', 1.2);
    set(gca, 'XTick', 1:nG, 'XTickLabel', group_labels, 'FontSize', fontsize_tick);
    ylabel('Perseverative errors (per reversal)', 'FontSize', fontsize_label);
    title(variant_names{v}, 'FontSize', fontsize_title);
    ylim([0 y_hi]);
end
sgtitle('Serial reversal: policy-regularization vs vanilla RL', 'FontSize', fontsize_sgt);
if ~exist('figures_devaluation', 'dir'); mkdir('figures_devaluation'); end
CMP = struct('m', mean_p, 's', sem_p); CMP.labels = group_labels; save('figures_supp/cmp_castane.mat', 'CMP');   % N25SUPP (per-reversal mean)
saveas(gcf, 'figures_supp/fig_castane_vanilla_compare.png'); print(gcf, 'figures_supp/fig_castane_vanilla_compare.svg', '-dsvg', '-painters');   % SVG export
fprintf('\nSaved: figures_devaluation/fig_castane_vanilla_compare.png\n');
if ~exist('paper_FIGS/Robustness&VanillaRL', 'dir'); mkdir('paper_FIGS/Robustness&VanillaRL'); end
set(gcf,'Units','inches'); fpos_=get(gcf,'Position');
set(gcf,'PaperUnits','inches','PaperPosition',[0 0 fpos_(3) fpos_(4)],'PaperSize',[fpos_(3) fpos_(4)]);
print(gcf, 'figures_supp/fig_castane_vanilla_compare.pdf', '-dpdf', '-painters');
fprintf('Saved: ../paper_FIGS/Robustness&VanillaRL/fig_castane_vanilla_compare.pdf\n');
end


% robustness sweep 
% Metric: perseverative errors, collapsed across the 3 reversals.
%   DMS  -> high perseveration; DLS / Sham -> low.
function run_castane_sweep()
P.n_animals           = 25;
P.n_train_sess        = 50;
P.n_trials_per_sess   = 70;
P.block_size          = 10;
P.criterion_hits      = 9;
P.max_rev_sess        = 50;
P.max_ret_sess        = 5;
P.max_between_rev_ret  = 1;
P.r_correct           = 1;
P.n_reversals         = 3;
P.persev_rate         = 44 / 70;

% Sham 
[persev_sham, sem_sham] = castane_group_persev('no_lesion', struct(), P);
fprintf('[SWEEP] Sham persev = %.1f +/- %.1f\n', persev_sham, sem_sham);

% DMS alpha_Q divisor sweep  (chosen = 5)  -- how pers errors change w
% stronger dms lesions (larger divisor)
dms_divs = [1 2 3 5 10];
persev_dms_alpha = zeros(size(dms_divs));
sem_dms_alpha    = zeros(size(dms_divs));
for i = 1:numel(dms_divs)
    [persev_dms_alpha(i), sem_dms_alpha(i)] = castane_group_persev('DMS', struct('alpha_div', dms_divs(i)), P);
    fprintf('[SWEEP DMS  alpha=0.05/%d] persev=%.1f +/- %.1f\n', dms_divs(i), persev_dms_alpha(i), sem_dms_alpha(i));
end

% (2) DMS tau sweep  (chosen = 1.05) 
dms_taus = [1.0 1.05 1.1 1.2 1.35 1.5];
persev_dms_tau = zeros(size(dms_taus));
sem_dms_tau    = zeros(size(dms_taus));
for i = 1:numel(dms_taus)
    [persev_dms_tau(i), sem_dms_tau(i)] = castane_group_persev('DMS', struct('tau_mean', dms_taus(i)), P);
    fprintf('[SWEEP DMS  tau=%.2f] persev=%.1f +/- %.1f\n', dms_taus(i), persev_dms_tau(i), sem_dms_tau(i));
end

% (3) DLS tau sweep  (chosen = 0)
dls_taus = [0 0.1 0.2 0.3 0.5];
persev_dls = zeros(size(dls_taus));
sem_dls    = zeros(size(dls_taus));
for i = 1:numel(dls_taus)
    [persev_dls(i), sem_dls(i)] = castane_group_persev('DLS', struct('tau_mean', dls_taus(i)), P);
    fprintf('[SWEEP DLS  tau=%.2f] persev=%.1f +/- %.1f\n', dls_taus(i), persev_dls(i), sem_dls(i));
end

% Plots
y_hi = max([persev_dms_alpha + sem_dms_alpha, persev_dms_tau + sem_dms_tau, ...
            persev_dls + sem_dls, persev_sham]) * 1.1;
yl   = [0 y_hi];

fontsize_label = 15; fontsize_tick = 13; fontsize_title = 16; fontsize_sgt = 17;

figure('Position', [80 80 1150 360]);

% Panel order : DMS tau, DMS alpha_Q, DLS tau
subplot(1,3,1); hold on;
errorbar(dms_taus, persev_dms_tau, sem_dms_tau, '-o', 'LineWidth', 1.8, 'Color', [0 0 0.8], 'MarkerFaceColor', [0 0 0.8], 'CapSize', 6);
yline(persev_sham, '--k', 'Sham');
xline(1.05, ':', 'chosen');   % TAU105
xlabel('DMS \tau', 'FontSize', fontsize_label);
ylabel('Perseverative errors (per reversal)', 'FontSize', fontsize_label);
title('DMS \tau sweep', 'FontSize', fontsize_title); box off; ylim(yl);
set(gca, 'FontSize', fontsize_tick);

subplot(1,3,2); hold on;
errorbar(dms_divs, persev_dms_alpha, sem_dms_alpha, '-o', 'LineWidth', 1.8, 'Color', [0 0 0.8], 'MarkerFaceColor', [0 0 0.8], 'CapSize', 6);
yline(persev_sham, '--k', 'Sham');
xline(2, ':', 'chosen');   % NEWPARAMS
xlabel('DMS \alpha_Q divisor  (\alpha_Q = 0.05 / div)', 'FontSize', fontsize_label);
ylabel('Perseverative errors (per reversal)', 'FontSize', fontsize_label);
title('DMS \alpha_Q sweep', 'FontSize', fontsize_title); box off; ylim(yl);
set(gca, 'FontSize', fontsize_tick);

subplot(1,3,3); hold on;
errorbar(dls_taus, persev_dls, sem_dls, '-o', 'LineWidth', 1.8, 'Color', [0.8 0 0], 'MarkerFaceColor', [0.8 0 0], 'CapSize', 6);
yline(persev_sham, '--k', 'Sham');
xline(0, ':', 'chosen');
xlabel('DLS \tau', 'FontSize', fontsize_label);
ylabel('Perseverative errors (per reversal)', 'FontSize', fontsize_label);
title('DLS \tau sweep', 'FontSize', fontsize_title); box off; ylim(yl);
set(gca, 'FontSize', fontsize_tick);

sgtitle('Castane reversal — robustness of the dissociation to lesion magnitudes', 'FontSize', fontsize_sgt);
if ~exist('figures_devaluation', 'dir'); mkdir('figures_devaluation'); end
saveas(gcf, 'figures_supp/fig_castane_sweep.png'); print(gcf, 'figures_supp/fig_castane_sweep.svg', '-dsvg', '-painters');   % SVG export
fprintf('\nSaved: figures_devaluation/fig_castane_sweep.png\n');
if ~exist('paper_FIGS/Robustness&VanillaRL', 'dir'); mkdir('paper_FIGS/Robustness&VanillaRL'); end
set(gcf,'Units','inches'); fpos_=get(gcf,'Position');
set(gcf,'PaperUnits','inches','PaperPosition',[0 0 fpos_(3) fpos_(4)],'PaperSize',[fpos_(3) fpos_(4)]);
print(gcf, 'figures_supp/fig_castane_sweep.pdf', '-dpdf', '-painters');
fprintf('Saved: ../paper_FIGS/Robustness&VanillaRL/fig_castane_sweep.pdf\n');
end


% return mean perseverative
% errors collapsed across the 3 reversals (mean over animals).
function [persev, persev_sem] = castane_group_persev(lesion, ov, P)
rng(2205);   % N25SUPP: same random draws at every sweep point / variant
persev_per_animal = zeros(1, P.n_animals);
for animal = 1:P.n_animals
    % Phase 1: train an intact agent to criterion
    correct_lever = 1;
    agent_sham    = make_agent('no_lesion');
    Q0    = zeros(1, 3);
    pi0_0 = ones(3, 3) / 3;
    beta0 = agent_sham.beta0;
    prev_a0 = 1;
    [~, ~, ~, ~, Q0, pi0_0, beta0, prev_a0, ~] = run_to_criterion( ...
        agent_sham, Q0, pi0_0, beta0, prev_a0, correct_lever, ...
        P.n_train_sess, P.n_trials_per_sess, P.block_size, P.criterion_hits, ...
        P.r_correct, P.persev_rate);

    % Surgery:lesion 
    Q = Q0; pi0 = pi0_0; beta = beta0; prev_a = prev_a0;
    agent = make_agent(lesion, ov);
    agent.beta0 = beta;

    % Phase 2: post-surgery retention 
    [~, ~, ~, ~, Q, pi0, beta, prev_a, ~] = run_to_criterion( ...
        agent, Q, pi0, beta, prev_a, correct_lever, P.max_ret_sess, ...
        P.n_trials_per_sess, P.block_size, P.criterion_hits, P.r_correct, ...
        P.persev_rate);

    % Slow pi0 once behaviour is consolidated - consolidated behav slow to
    % change 
    agent.lrate_pi0 = agent.lrate_pi0 / 2;   % FINAL (paper /10)

    % Phase 3: three serial reversals
    rev_correct = correct_lever;
    persev_revs = zeros(1, P.n_reversals);
    for rev = 1:P.n_reversals
        rev_correct = 3 - rev_correct;
        [~, ~, persev_r, ~, Q, pi0, beta, prev_a, ~] = run_to_criterion( ...
            agent, Q, pi0, beta, prev_a, rev_correct, P.max_rev_sess, ...
            P.n_trials_per_sess, P.block_size, P.criterion_hits, P.r_correct, ...
            P.persev_rate);
        persev_revs(rev) = persev_r;
        % between-reversal retention 
        [~, ~, ~, ~, Q, pi0, beta, prev_a, ~] = run_to_criterion( ...
            agent, Q, pi0, beta, prev_a, rev_correct, P.max_between_rev_ret, ...
            P.n_trials_per_sess, P.block_size, P.criterion_hits, P.r_correct, ...
            P.persev_rate);
    end
    persev_per_animal(animal) = mean(persev_revs);
end
persev     = mean(persev_per_animal);
persev_sem = std(persev_per_animal) / sqrt(P.n_animals);
end

% Q and default-policy (pi0) heatmaps
function save_qpi0_castane(Q, pi0)
save_qpi0_pair(Q, pi0, {'s_1'}, {'L','R','no'}, {'L','R','no'}, {'L','R','no'}, ...
    '\pi_0(a | a_{t-1})', 'castane_qpi0');
end

function save_qpi0_pair(Q, pi0, Qrows, Qcols, Prows, Pcols, Plab, fname)
Qn = Q / max(Q(:));
n = 256; c1 = [0.96 0.98 1.00]; c2 = [0.13 0.32 0.46];
cmap = [linspace(c1(1),c2(1),n)' linspace(c1(2),c2(2),n)' linspace(c1(3),c2(3),n)'];
f = figure('Position',[100 100 840 340],'Color','w');
axQ = axes('Position',[0.08 0.20 0.36 0.58]);
draw_hm_blue(axQ, Qn, Qrows, Qcols, 'Q(s,a)  (normalized)', cmap);
axP = axes('Position',[0.57 0.20 0.36 0.58]);
draw_hm_blue(axP, pi0, Prows, Pcols, Plab, cmap);
colormap(f, cmap);
here = fileparts(mfilename('fullpath'));
outdir = fullfile(pwd,'paper_FIGS','Paradigms');   % saved under the folder MATLAB is run from
if ~exist(outdir,'dir'); mkdir(outdir); end
set(f,'Units','inches'); pos = get(f,'Position');
set(f,'PaperUnits','inches','PaperSize',[pos(3) pos(4)],'PaperPosition',[0 0 pos(3) pos(4)]);
print(f, fullfile(outdir,fname), '-dpdf', '-painters');
print(f, fullfile(outdir,fname), '-dpng', '-r200'); print(f, fullfile(outdir,fname), '-dsvg', '-painters');   % SVG export
fprintf('Saved: paper_FIGS/Paradigms/%s.pdf (+ .png)\n', fname);
end

function draw_hm_blue(ax, M, rlab, clab, ttl, cmap)
imagesc(ax, M, [0 1]); axis(ax,'image'); colormap(ax, cmap);
set(ax,'XTick',1:size(M,2),'XTickLabel',clab,'YTick',1:size(M,1),'YTickLabel',rlab, ...
    'FontSize',9.5,'TickLength',[0 0]);
title(ax, ttl, 'FontSize',11,'FontWeight','normal'); xlabel(ax,'action','FontSize',10);
for r = 1:size(M,1)
    for c = 1:size(M,2)
        v = M(r,c); tc = 'k'; if v > 0.5, tc = 'w'; end
        text(ax, c, r, sprintf('%.2f', v), 'HorizontalAlignment','center', ...
            'Color', tc, 'FontSize', 9);
    end
end
end

% true while running in 'main_vanilla' mode: default policy removed in every run
function tf = no_pi0()
tf = isappdata(0, 'NO_PI0') && getappdata(0, 'NO_PI0');
end

function restore_after_vanilla(here)
if isappdata(0, 'NO_PI0'); rmappdata(0, 'NO_PI0'); end
cd(here);
end
