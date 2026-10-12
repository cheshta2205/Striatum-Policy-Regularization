% sim_yin_devaluation.m -- outcome devaluation (Yin et al., 2004), Fig. 2.
% Modes (n = 25 agents per group, rng(2205)):
%   'main'          main simulation and figure; saves per-agent results res_*.mat
%   'sweep'         lesion-parameter robustness sweep (Fig. S1), rng reset at each sweep point
%   'vanilla'       side-by-side check vs vanilla RL
%   'main_vanilla'  main protocol with the default policy removed in every group (Fig. S2);
%                   outputs (incl. res_*.mat) go to vanilla_run/
% sim_yin_devaluation.m
% cheshta bhatia, may 1 2026

% Yin et al. (2004) outcome devaluation — final version, aligned with the policy-compression framework (Lai & Gershman 2021; and Fox, Pakman & Tishby 2016):

%   Policy:        pi(a | s) is prop to pi0(a | a_prev) * exp(beta * Q(s, a))
%   Q update:      delta = r + gamma * V*(s') - Q(s, a)          
%                  V*(s) = (1/beta) log sum_a pi0(a|a_prev) exp(beta * Q(s, a))
%   pi0 update:    pi0(a|a_prev) <- pi0(a|a_prev) + alpha_pi0 * (pi(a|s) - pi0(a|a_prev)) - Lai-Gershman A.9

% Lesions:
%   Sham      tau=1, normal lrate_Q
%   DLS       tau=0  (no pi0 in policy, no compression)
%   DMS       lrate_Q reduced 2x  (slow value learning) and increased tau

% Motivational state framework (Niv, Joel & Dayan 2006):
%   m=1 valued (sucrose desirable);  m=2 devalued (LiCl-paired aversive).
%   m = motivational/internal states
%   Phase 1: training in m=1 only. Q(m=2, .) stays at initialization.
%   Phase 2: cohort assignment (no computation) — devalued cohort shifts to m=2.
%   Phase 3: extinction test (learning OFF, r=0).

% Action set: a=1 press, a=2 no-press.


function sim_yin_devaluation(mode)

addpath(genpath(fullfile(fileparts(mfilename('fullpath')), 'helper_functions')));
if ~exist('figures_supp', 'dir'); mkdir('figures_supp'); end
if nargin < 1; mode = 'main'; end
rng(2205);

% Fig. S2: whole main protocol with the default policy removed in every group
% (tau = 0, vanilla soft-Q). Run with: sim_yin_devaluation('main_vanilla')
if strcmp(mode, 'main_vanilla')
    if ~exist('vanilla_run', 'dir'); mkdir('vanilla_run'); end
    here = pwd; cd('vanilla_run'); setappdata(0, 'NO_PI0', true);
    cleanup = onCleanup(@() restore_after_vanilla(here));
    mode = 'main';
end

% Robustness sweep over the chosen lesion magnitudes (tau, alpha_Q).
% Run with: sim_yin_devaluation('sweep')
if strcmp(mode, 'sweep')
    run_yin_sweep();
    return;
end

% Model comparison vs vanilla RL 
if strcmp(mode, 'vanilla')
    run_yin_compare();
    return;
end


n_animals      = 25;   % N25 (was 10)
n_train_sess   = 40;
n_train_trials = 300;
n_test_trials  = 150;

lesion_groups  = {'DLS', 'DMS', 'no_lesion'};
group_labels   = {'DLS lesion', 'DMS lesion', 'Sham'};
n_groups       = length(lesion_groups);

press_valued   = zeros(n_groups, n_animals);
press_devalued = zeros(n_groups, n_animals);
press_train    = zeros(n_groups, n_animals);
pct_valued     = zeros(n_groups, n_animals);
pct_devalued   = zeros(n_groups, n_animals);

% Main
for g = 1:n_groups
    lesion = lesion_groups{g};

    for animal = 1:n_animals
        agent = make_agent(lesion);

        % Phase 1: Training (m=1 only - sucrose)
        [Q_tr, pi0_tr, beta_tr, pr_tr] = train_phase(agent, n_train_sess, n_train_trials);

        % Phase 3: Extinction 
        % Valued cohort: test in m=1 
        pr_val = test_phase(agent, Q_tr, pi0_tr, beta_tr, n_test_trials, 1);

        % Devalued cohort: test in m=2
        agent2 = make_agent(lesion);
        [Q_tr2, pi0_tr2, beta_tr2, pr_tr2] = train_phase(agent2, n_train_sess, n_train_trials);
        pr_dev = test_phase(agent2, Q_tr2, pi0_tr2, beta_tr2, n_test_trials, 2);

        press_train(g, animal)    = pr_tr;
        press_valued(g, animal)   = pr_val;
        press_devalued(g, animal) = pr_dev;
        pct_valued(g, animal)     = 100 * pr_val / max(pr_tr, eps);
        pct_devalued(g, animal)   = 100 * pr_dev / max(pr_tr2, eps);

        if animal == 1
            fprintf('  [DIAG] %s: Q(m1,press)=%.3f Q(m1,no)=%.3f Q(m2,press)=%.3f Q(m2,no)=%.3f | pi0(press|press)=%.3f\n', ...
                group_labels{g}, Q_tr(1,1), Q_tr(1,2), Q_tr(2,1), Q_tr(2,2), pi0_tr(1,1));
        end
    end

    fprintf('=== %s: train=%.2f  val_test=%.2f  dev_test=%.2f  (val=%.0f%%, dev=%.0f%% of train)\n', ...
        group_labels{g}, mean(press_train(g,:)), mean(press_valued(g,:)), ...
        mean(press_devalued(g,:)), mean(pct_valued(g,:)), mean(pct_devalued(g,:)));
end
fprintf('\n= STATS=\n');
for g = 1:n_groups
    report_ttest2(sprintf('%s: devalued vs valued', group_labels{g}), ...
        pct_devalued(g,:), pct_valued(g,:));
end
fprintf('=========================================\n');

% plot
figure('Position', [100 100 500 450]); hold on;
mean_dev = mean(pct_devalued, 2);
mean_val = mean(pct_valued,   2);
sem_dev  = std(pct_devalued, [], 2) / sqrt(n_animals);
sem_val  = std(pct_valued,   [], 2) / sqrt(n_animals);

bdata = [mean_dev, mean_val];
b = bar(bdata, 'grouped', 'BarWidth', 1);
b(1).FaceColor = [0 0 0];      b(1).EdgeColor = [0 0 0];
b(2).FaceColor = [1 1 1];      b(2).EdgeColor = [0 0 0];
b(1).LineWidth = 1; b(2).LineWidth = 1;

errorbar(b(1).XEndPoints, mean_dev, sem_dev, 'k.', 'LineWidth', 1.2);
errorbar(b(2).XEndPoints, mean_val, sem_val, 'k.', 'LineWidth', 1.2);

set(gca, 'XTick', 1:n_groups, 'XTickLabel', group_labels, 'FontSize', 11);
ylabel('% of final response rate', 'FontSize', 11);
title('Outcome devaluation — Yin et al. (2004), unified framework', 'FontSize', 12);
legend({'Devalued', 'Valued'}, 'Location', 'northeast', 'FontSize', 10);
ylim([0 max([mean_val + sem_val; mean_dev + sem_dev]) * 1.3]);

if ~exist('figures_devaluation', 'dir'); mkdir('figures_devaluation'); end
saveas(gcf, 'figures_devaluation/fig_yin_final.png'); print(gcf, 'figures_devaluation/fig_yin_final.svg', '-dsvg', '-painters');   % SVG export
fprintf('\nSaved: figures_devaluation/fig_yin_final.png\n');

save(fullfile(pwd,'res_yin.mat'),'pct_valued','pct_devalued','press_train','group_labels');   % per-agent results (Figs. S2, S7)
% Q and pi0 heatmaps (end of training) 
save_sham_qpi0_heatmaps();   % N25: heatmaps re-enabled (saved inside this folder)

end


% Phase 1: training in m=1 (valued); Q and pi0 update
function [Q, pi0, beta, press_rate] = train_phase(agent, n_sess, n_trials)
n_states  = 2;   
n_actions = 2;  

Q    = zeros(n_states, n_actions);
pi0  = ones(n_actions, n_actions) / n_actions;   
beta = agent.beta0;

prev_a = 1;
press_count = 0;
total_count = 0;

for sess = 1:n_sess
    sess_press = 0;
    for t = 1:n_trials
        s = 1;   % training only in m=1 (sucrose)
        [a, policy] = sample_action(Q(s,:), pi0(prev_a,:), beta, agent.lambda);

        % Rewar: r(m=1, press) = 1 and r(m=1, no-press) = 0
        r = double(a == 1);

        % Cost-insensitive Q update
        % V*(s_next): in single-state-per-trial Yin task, s_next = s
        Vstar = soft_value(Q(s,:), pi0(a,:), beta, agent.lambda);  
        delta = r + agent.gamma * Vstar - Q(s, a);
        Q(s, a) = Q(s, a) + agent.lrate_Q * delta;

        % Lai-Gershman pi0 update
        if agent.lrate_pi0 > 0
            pi0(prev_a, :) = pi0(prev_a, :) + agent.lrate_pi0 * (policy - pi0(prev_a, :));
            pi0(prev_a, :) = max(pi0(prev_a, :), 1e-12);
            pi0(prev_a, :) = pi0(prev_a, :) / sum(pi0(prev_a, :));
        end

        
        if agent.k > 0 && beta < agent.beta_max
            beta = beta + agent.k;
        end

        prev_a = a;
        sess_press = sess_press + (a == 1);
        total_count = total_count + 1;
    end
    press_count = press_count + sess_press;
end
press_rate = press_count / total_count;
end

% Phase 3: extinction test
function press_rate = test_phase(agent, Q, pi0, beta, n_trials, m_state)
press_count = 0;
prev_a = 1;
for t = 1:n_trials
    [a, ~] = sample_action(Q(m_state, :), pi0(prev_a, :), beta, agent.lambda);
    press_count = press_count + (a == 1);
    prev_a = a;
end
press_rate = press_count / n_trials;
end

%functions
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


% stats
function report_ttest2(name, x, y)
% Two-sample, two-sided t-test with full reporting + Cohen's d.
x = x(:); y = y(:);
[~, p, ~, st] = ttest2(x, y);
nx = numel(x); ny = numel(y);
sp = sqrt(((nx-1)*var(x) + (ny-1)*var(y)) / (nx+ny-2));   % pooled SD
d  = (mean(x) - mean(y)) / sp;
fprintf('%s: %.2f+/-%.2f vs %.2f+/-%.2f (M+/-SEM); t(%d)=%.2f, p=%s, d=%.2f\n', ...
    name, mean(x), std(x)/sqrt(nx), mean(y), std(y)/sqrt(ny), st.df, st.tstat, fmtp(p), d);
end

function s = fmtp(p)
if p < 0.001; s = '< 0.001'; else; s = sprintf('%.3f', p); end
end


function agent = make_agent(lesion, ov)
if nargin < 2; ov = struct(); end
agent.lesion    = lesion;
agent.gamma     = 0.9;
agent.beta0     = 0.5;
agent.beta_max  = 10;
agent.lrate_Q   = 0.05;    % NEWPARAMS (was 0.005)
agent.lrate_pi0 = 0.005;
agent.k         = 0.003;    % NEWPARAMS  (was 0.001)
% tau in Gershman 2020 eq -  weight of cached default policy (DLS contribution).
lambda_sd = 0.05;
agent.lambda = 1.0 + lambda_sd * randn();

if strcmp(lesion, 'DMS')
    agent.lrate_Q = 0.025;   % NEWPARAMS DMS (was 0.001)
    agent.lambda  = 1.05 + lambda_sd * randn();   % TAU105: DMS tau kept at paper value 1.05
elseif strcmp(lesion, 'DLS')
    agent.lambda  = max(0.0 + 0.05 * randn(), 0);
end

if isfield(ov, 'tau_mean')
    agent.lambda = max(ov.tau_mean + lambda_sd * randn(), 0);
end
if isfield(ov, 'alpha_div')
    agent.lrate_Q = 0.05 / ov.alpha_div;   % NEWPARAMS base (was 0.005)
end
%  vanilla RL:  (no pi0 in policy - simple Q learning)
if (isfield(ov, 'vanilla') && ov.vanilla) || no_pi0()
    agent.lambda = 0;
end
end

% MODEL COMPARISON: policy-regularization model vs vanilla RL.

function run_yin_compare()
n_animals      = 25;   % N25SUPP
n_train_sess   = 40;
n_train_trials = 300;
n_test_trials  = 150;

lesion_groups = {'DLS', 'DMS', 'no_lesion'};
group_labels  = {'DLS', 'DMS', 'Sham'};
nG = numel(lesion_groups);

variants      = {struct(),              struct('vanilla', true)};
variant_names = {'Policy-regularization model', 'Vanilla RL (no \pi_0)'};

fontsize_label = 14; fontsize_tick = 13; fontsize_title = 15; fontsize_sgt = 16;
figure('Position', [80 80 1000 430]);

for v = 1:numel(variants)
    ov = variants{v};
    mean_dev = zeros(nG,1); sem_dev = zeros(nG,1);
    mean_val = zeros(nG,1); sem_val = zeros(nG,1);
    for g = 1:nG
        rng(2205);   % N25SUPP: same random draws for each group / variant
        pv = zeros(1, n_animals); pd = zeros(1, n_animals);
        for a = 1:n_animals
            ag = make_agent(lesion_groups{g}, ov);
            [Q, pi0, bt, press_rate] = train_phase(ag, n_train_sess, n_train_trials);
            prval = test_phase(ag, Q, pi0, bt, n_test_trials, 1);

            ag2 = make_agent(lesion_groups{g}, ov);
            [Q2, pi02, bt2, press_rate2] = train_phase(ag2, n_train_sess, n_train_trials);
            prdev = test_phase(ag2, Q2, pi02, bt2, n_test_trials, 2);

            pv(a) = 100 * prval / max(press_rate,  eps);
            pd(a) = 100 * prdev / max(press_rate2, eps);
        end
        mean_val(g) = mean(pv); sem_val(g) = std(pv) / sqrt(n_animals);
        mean_dev(g) = mean(pd); sem_dev(g) = std(pd) / sqrt(n_animals);
        fprintf('[%s] %s: valued=%.1f  devalued=%.1f\n', variant_names{v}, group_labels{g}, mean_val(g), mean_dev(g));
    end
    CMP.val(:,v) = mean_val; CMP.sval(:,v) = sem_val; CMP.dev(:,v) = mean_dev; CMP.sdev(:,v) = sem_dev;   % N25SUPP

    subplot(1, 2, v); hold on;
    bdata = [mean_dev, mean_val];
    b = bar(bdata, 'grouped', 'BarWidth', 1);
    b(1).FaceColor = [0 0 0]; b(1).EdgeColor = 'k'; b(1).LineWidth = 1;
    b(2).FaceColor = [1 1 1]; b(2).EdgeColor = 'k'; b(2).LineWidth = 1;
    errorbar(b(1).XEndPoints, mean_dev, sem_dev, 'k.', 'LineWidth', 1.2);
    errorbar(b(2).XEndPoints, mean_val, sem_val, 'k.', 'LineWidth', 1.2);
    set(gca, 'XTick', 1:nG, 'XTickLabel', group_labels, 'FontSize', fontsize_tick);
    ylabel('% of training press rate', 'FontSize', fontsize_label);
    title(variant_names{v}, 'FontSize', fontsize_title);
    if v == 1; legend({'Devalued', 'Valued'}, 'Location', 'southwest', 'FontSize', 11); legend boxoff; end
    ylim([0 130]);
end

sgtitle('Outcome devaluation: policy-regularization vs vanilla RL', 'FontSize', fontsize_sgt);
if ~exist('figures_devaluation', 'dir'); mkdir('figures_devaluation'); end
CMP.labels = group_labels; save('figures_supp/cmp_yin.mat', 'CMP');   % N25SUPP
saveas(gcf, 'figures_supp/fig_yin_vanilla_compare.png'); print(gcf, 'figures_supp/fig_yin_vanilla_compare.svg', '-dsvg', '-painters');   % SVG export
fprintf('\nSaved: figures_devaluation/fig_yin_vanilla_compare.png\n');
if ~exist('paper_FIGS/Robustness&VanillaRL', 'dir'); mkdir('paper_FIGS/Robustness&VanillaRL'); end
set(gcf,'Units','inches'); fpos_=get(gcf,'Position');
set(gcf,'PaperUnits','inches','PaperPosition',[0 0 fpos_(3) fpos_(4)],'PaperSize',[fpos_(3) fpos_(4)]);
print(gcf, 'figures_supp/fig_yin_vanilla_compare.pdf', '-dpdf', '-painters');
fprintf('Saved: ../paper_FIGS/Robustness&VanillaRL/fig_yin_vanilla_compare.pdf\n');
end


% Robustness sweep test
function run_yin_sweep()
n_animals      = 25;   % N25SUPP
n_train_sess   = 40;
n_train_trials = 300;
n_test_trials  = 150;

% Sham reference 
gap_sham = yin_group_metric('no_lesion', struct(), n_animals, n_train_sess, n_train_trials, n_test_trials);
fprintf('[SWEEP] Sham gap = %.1f\n', gap_sham);

% (1) DLS tau sweep  
dls_taus = [0 0.1 0.2 0.3 0.5];
gap_dls  = zeros(size(dls_taus));
for i = 1:numel(dls_taus)
    gap_dls(i) = yin_group_metric('DLS', struct('tau_mean', dls_taus(i)), ...
        n_animals, n_train_sess, n_train_trials, n_test_trials);
    fprintf('[SWEEP DLS  tau=%.2f] gap=%.1f\n', dls_taus(i), gap_dls(i));
end

% (2) DMS tau sweep  (chosen = 1.05)
dms_taus = [1.0 1.05 1.1 1.2 1.35 1.5];
gap_dms_tau = zeros(size(dms_taus));
for i = 1:numel(dms_taus)
    gap_dms_tau(i) = yin_group_metric('DMS', struct('tau_mean', dms_taus(i)), ...
        n_animals, n_train_sess, n_train_trials, n_test_trials);
    fprintf('[SWEEP DMS  tau=%.2f] gap=%.1f\n', dms_taus(i), gap_dms_tau(i));
end

% (3) DMS alpha_Q divisor sweep  (chosen = 5)
dms_divs = [1 2 3 5 10];
gap_dms_alpha = zeros(size(dms_divs));
for i = 1:numel(dms_divs)
    gap_dms_alpha(i) = yin_group_metric('DMS', struct('alpha_div', dms_divs(i)), ...
        n_animals, n_train_sess, n_train_trials, n_test_trials);
    fprintf('[SWEEP DMS  alpha=0.05/%d] gap=%.1f\n', dms_divs(i), gap_dms_alpha(i));
end


y_hi = max(gap_dls) * 1.1;
y_lo = -5;
yl   = [y_lo y_hi];
fontsize_label = 15;   
fontsize_tick  = 13;    
fontsize_title = 16;   
fontsize_sgt   = 17;   

figure('Position', [80 80 1150 360]);

subplot(1,3,1); hold on;
plot(dms_taus, gap_dms_tau, '-o', 'LineWidth', 1.8, 'Color', [0 0 0.8], 'MarkerFaceColor', [0 0 0.8]);
yline(gap_sham, '--k', 'Sham');
xline(1.05, ':', 'chosen');   % TAU105
xlabel('DMS \tau', 'FontSize', fontsize_label);
ylabel('Devaluation gap: valued - devalued (%)', 'FontSize', fontsize_label);
title('DMS \tau sweep', 'FontSize', fontsize_title); box off; ylim(yl);
set(gca, 'FontSize', fontsize_tick);

subplot(1,3,2); hold on;
plot(dms_divs, gap_dms_alpha, '-o', 'LineWidth', 1.8, 'Color', [0 0 0.8], 'MarkerFaceColor', [0 0 0.8]);
yline(gap_sham, '--k', 'Sham');
xline(2, ':', 'chosen');   % NEWPARAMS
xlabel('DMS \alpha_Q divisor  (\alpha_Q = 0.05 / div)', 'FontSize', fontsize_label);
ylabel('Devaluation gap (%)', 'FontSize', fontsize_label);
title('DMS \alpha_Q sweep', 'FontSize', fontsize_title); box off; ylim(yl);
set(gca, 'FontSize', fontsize_tick);

subplot(1,3,3); hold on;
plot(dls_taus, gap_dls, '-o', 'LineWidth', 1.8, 'Color', [0.8 0 0], 'MarkerFaceColor', [0.8 0 0]);
yline(gap_sham, '--k', 'Sham');
xline(0, ':', 'chosen');
xlabel('DLS \tau', 'FontSize', fontsize_label);
ylabel('Devaluation gap (%)', 'FontSize', fontsize_label);
title('DLS \tau sweep', 'FontSize', fontsize_title); box off; ylim(yl);
set(gca, 'FontSize', fontsize_tick);

sgtitle('Yin devaluation — robustness of the dissociation to lesion magnitudes', 'FontSize', fontsize_sgt);
if ~exist('figures_devaluation', 'dir'); mkdir('figures_devaluation'); end
saveas(gcf, 'figures_supp/fig_yin_sweep.png'); print(gcf, 'figures_supp/fig_yin_sweep.svg', '-dsvg', '-painters');   % SVG export
fprintf('\nSaved: figures_devaluation/fig_yin_sweep.png\n');
if ~exist('paper_FIGS/Robustness&VanillaRL', 'dir'); mkdir('paper_FIGS/Robustness&VanillaRL'); end
set(gcf,'Units','inches'); fpos_=get(gcf,'Position');
set(gcf,'PaperUnits','inches','PaperPosition',[0 0 fpos_(3) fpos_(4)],'PaperSize',[fpos_(3) fpos_(4)]);
print(gcf, 'figures_supp/fig_yin_sweep.pdf', '-dpdf', '-painters');
fprintf('Saved: ../paper_FIGS/Robustness&VanillaRL/fig_yin_sweep.pdf\n');
end


% Run one lesion group at given magnitude overrides; return mean devaluation gap.
function [gap, mval, mdev] = yin_group_metric(lesion, ov, n_animals, n_train_sess, n_train_trials, n_test_trials)
rng(2205);   % N25SUPP: same random draws at every sweep point / variant
pv = zeros(1, n_animals);
pd = zeros(1, n_animals);
for a = 1:n_animals
    ag = make_agent(lesion, ov);
    [Q, pi0, bt, press_rate] = train_phase(ag, n_train_sess, n_train_trials);
    stats_v = test_phase(ag, Q, pi0, bt, n_test_trials, 1);   % valued cohort, m=1

    ag2 = make_agent(lesion, ov);
    [Q2, pi02, bt2, press_rate2] = train_phase(ag2, n_train_sess, n_train_trials);
    stats_d = test_phase(ag2, Q2, pi02, bt2, n_test_trials, 2); % devalued cohort, m=2

    pv(a) = 100 * stats_v / max(press_rate,  eps);
    pd(a) = 100 * stats_d / max(press_rate2, eps);
end
mval = mean(pv);
mdev = mean(pd);
gap  = mval - mdev;
end

% Q and default-policy (pi0) heatmaps for the Sham agent at end of
% training. 

function save_sham_qpi0_heatmaps()
rng(2205);
agent = make_agent('no_lesion');
[Q, pi0] = train_phase(agent, 40, 300);     % Sham, end of training
Qn = Q / max(Q(:));                         

n = 256; c1 = [0.96 0.98 1.00]; c2 = [0.13 0.32 0.46];   % white -> dark teal as color scheme 
cmap = [linspace(c1(1),c2(1),n)' linspace(c1(2),c2(2),n)' linspace(c1(3),c2(3),n)'];

f = figure('Position',[100 100 780 340],'Color','w');
axQ = axes('Position',[0.09 0.20 0.34 0.60]);
draw_hm_blue(axQ, Qn, {'valued (m_1)','devalued (m_2)'}, {'press','no-press'}, ...
    'Q(s,a)  (normalized)', cmap);
axP = axes('Position',[0.57 0.20 0.34 0.60]);
draw_hm_blue(axP, pi0, {'press','no-press'}, {'press','no-press'}, ...
    '\pi_0(a | a_{t-1})', cmap);
colormap(f, cmap);

here = fileparts(mfilename('fullpath'));
outdir = fullfile(pwd,'paper_FIGS','Paradigms');   % saved under the folder MATLAB is run from
if ~exist(outdir,'dir'); mkdir(outdir); end
set(f,'Units','inches'); pos = get(f,'Position');
set(f,'PaperUnits','inches','PaperSize',[pos(3) pos(4)],'PaperPosition',[0 0 pos(3) pos(4)]);
print(f, fullfile(outdir,'yin_qpi0'), '-dpdf', '-painters');
print(f, fullfile(outdir,'yin_qpi0'), '-dpng', '-r200'); print(f, fullfile(outdir,'yin_qpi0'), '-dsvg', '-painters');   % SVG export
fprintf('Saved: figs_cheshta/paradigms/yin_qpi0.pdf (+ .png)\n');
end

function draw_hm_blue(ax, M, rlab, clab, ttl, cmap)
imagesc(ax, M, [0 1]); axis(ax,'image'); colormap(ax, cmap);
set(ax,'XTick',1:size(M,2),'XTickLabel',clab,'YTick',1:size(M,1),'YTickLabel',rlab, ...
    'FontSize',10,'TickLength',[0 0]);
title(ax, ttl, 'FontSize',11,'FontWeight','normal'); xlabel(ax,'action','FontSize',10);
for r = 1:size(M,1)
    for c = 1:size(M,2)
        v = M(r,c); tc = 'k'; if v > 0.5, tc = 'w'; end
        text(ax, c, r, sprintf('%.2f', v), 'HorizontalAlignment','center', ...
            'Color', tc, 'FontSize', 10);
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
