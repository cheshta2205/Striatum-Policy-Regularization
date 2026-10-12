% sim_turner_sequencing.m -- skilled action sequencing (Turner et al., 2022), Fig. 4;
% Sham circle, DLS triangle, DMS square markers as in Turner et al. Fig. 2E.
% Modes (n = 25 agents per group, rng(2205)):
%   'main'          main simulation and figure; saves per-agent results res_*.mat
%   'sweep'         lesion-parameter robustness sweep (Fig. S1), rng reset at each sweep point
%   'vanilla'       side-by-side check vs vanilla RL
%   'main_vanilla'  main protocol with the default policy removed in every group (Fig. S2);
%                   outputs (incl. res_*.mat) go to vanilla_run/
%   'dlstau'        extended DLS tau sweep, tau = 0 ... 1 (Fig. S8); saves figures_supp/turner_dls_tau_extended.mat
% sim_turner_sequencing.m
% cheshta bhatia, may 1 2026
%
% Turner et al. (2022) 5-step heterogeneous nose-poke task -- final version
% aligned with the unified policy-compression framework AND the paper's
% three-phase training protocol (Stages 3, 4, 5):
%
%   PHASE 1 -- Cued training (Stage 1)
%       Each step k presents cue s=k. Q learns cue->action mappings.
%       terminal reward  bonus on full 5-step completion.
%     
%
%   PHASE 2 -- Uncued lenient (Stage 2)
%       Cues removed, s latent. Errors recorded but DO NOT abort the trial.
%       Reward only on full 5-step completion 
%       Q is frozen (as uncued, s latent, no s-index). pi0 still updates.
%
%   PHASE 3 -- Uncued punished (Stage 3)
%       Same as Phase 2 but errors ABORT the trial: r=0 + reset.
%       Only perfect 5-step sequences earn reward.
%
% State:  s in {1,2,3,4,5} when cued; s = 0 if uncued (belief-state Q used).
% Action: a in {1,2,3,4,5} (poke holes 1/2/3/4/5).
% pi0:    [5 x 5] indexed by previous action a_{t-1}.

function sim_turner_sequencing(mode)

addpath(genpath(fullfile(fileparts(mfilename('fullpath')), 'helper_functions')));
if ~exist('figures_supp', 'dir'); mkdir('figures_supp'); end
if nargin < 1; mode = 'main'; end
rng(2205);

% Fig. S2: whole main protocol with the default policy removed in every group
% (tau = 0, vanilla soft-Q). Run with: sim_turner_sequencing('main_vanilla')
if strcmp(mode, 'main_vanilla')
    if ~exist('vanilla_run', 'dir'); mkdir('vanilla_run'); end
    here = pwd; cd('vanilla_run'); setappdata(0, 'NO_PI0', true);
    cleanup = onCleanup(@() restore_after_vanilla(here));
    mode = 'main';
end

% Robustness sweep over the chosen lesion magnitudes (tau, alpha_Q).
% Run with: sim_turner_sequencing('sweep')
if strcmp(mode, 'dlstau')   % N25SUPP: extended DLS tau sweep up to 1 (= Sham)
    run_turner_dlstau();
    return;
end
if strcmp(mode, 'sweep')
    run_turner_sweep();
    return;
end

% Model comparison vs vanilla RL 
if strcmp(mode, 'vanilla')
    run_turner_compare();
    return;
end

% Parameters
n_animals       = 25;   % N25 (was 10)
n_steps         = 5;
n_actions       = 5;
correct_seq     = 1:5;          

% Phase 1 (cued)
p1_sessions     = 50;           
p1_trials       = 100;
r_step_cued     = 0.0;          
r_term_cued     = 1.0;

% Phase 2 (uncued lenient, no abortion on trial on error)
p2_sessions     = 1;            
p2_trials       = 200;

% Phase 3 (uncued punished)
p3_sessions     = 15;
p3_trials       = 200;
sess_per_block  = 3;
n_blocks        = p3_sessions / sess_per_block;   
r_term_uncued   = 1.0;          

lesion_groups   = {'no_lesion', 'DLS', 'DMS'};
group_labels    = {'Sham', 'DLS lesion', 'DMS lesion'};
n_groups        = length(lesion_groups);
colors          = [0 0 0; 0.8 0 0; 0 0 0.8];

p1_attempts_per_trial = zeros(n_groups, n_animals);  
correct_blocks  = zeros(n_groups, n_blocks, n_animals);  % Fig 2E
incorrect_blocks = zeros(n_groups, n_blocks, n_animals);

for g = 1:n_groups
    lesion = lesion_groups{g};
    fprintf('\n=== %s ===\n', group_labels{g});

    for animal = 1:n_animals
        agent = make_agent(lesion);
        Q     = zeros(n_steps, n_actions);
        pi0   = ones(n_actions, n_actions) / n_actions;
        beta  = agent.beta0;
        prev_a = correct_seq(end);

        % PHASE 1 (cued training)
        total_attempts_last_sess = 0;
        for sess = 1:p1_sessions
            sess_attempts = 0;
            for trial = 1:p1_trials
                [Q, pi0, beta, n_att] = run_trial_cued(agent, Q, pi0, beta, ...
                    prev_a, correct_seq, r_step_cued, r_term_cued);
                sess_attempts = sess_attempts + n_att;
                prev_a = correct_seq(end);
            end
            if sess == p1_sessions
                total_attempts_last_sess = sess_attempts;
            end
        end
        p1_attempts_per_trial(g, animal) = total_attempts_last_sess / p1_trials;

        % (heatmap Phase-3 entry -- see capture after the
        %  pi0 0.70-chain init below;)

        
        if animal == 1
            fprintf('  [DIAG] %s end-of-P1: pi0 chain (5->1, 1->2, 2->3, 3->4, 4->5) = ', lesion);
            chain_targets = [5 1; 1 2; 2 3; 3 4; 4 5];
            for kk = 1:size(chain_targets, 1)
                fprintf('%.3f ', pi0(chain_targets(kk,1), chain_targets(kk,2)));
            end
            fprintf(' | beta=%.2f\n', beta);
            fprintf('  [DIAG] %s end-of-P1: Q diag (Q(k,k) for k=1..5) = ', lesion);
            for kk = 1:n_actions
                fprintf('%.2f ', Q(kk, kk));
            end
            fprintf('\n');
            fprintf('  [DIAG] %s end-of-P1: pi0(5,:) = [%.3f %.3f %.3f %.3f %.3f]\n', lesion, pi0(5,:));
            fprintf('  [DIAG] %s end-of-P1: pi0(1,:) = [%.3f %.3f %.3f %.3f %.3f]\n', lesion, pi0(1,:));
        end

        % PHASE 2 (uncued lenient: errors don't abort)
        % beta carries over from end of Phase 1 and decays with k_uncued
        % (as DA unpredictable without cues) 
        
        for sess = 1:p2_sessions
            for trial = 1:p2_trials
                [Q, pi0, beta] = run_trial_uncued_lenient(agent, Q, pi0, beta, ...
                    prev_a, correct_seq, r_term_uncued);
                prev_a = correct_seq(end);
            end
        end

        if animal == 1
            fprintf('  [DIAG] %s end-of-P2: pi0(5,:)=[%.3f %.3f %.3f %.3f %.3f] pi0(1,:)=[%.3f %.3f %.3f %.3f %.3f]\n', lesion, pi0(5,:), pi0(1,:));
            fprintf('  [DIAG] %s end-of-P2: pi0(2,:)=[%.3f %.3f %.3f %.3f %.3f] pi0(3,:)=[%.3f %.3f %.3f %.3f %.3f] pi0(4,:)=[%.3f %.3f %.3f %.3f %.3f]\n', lesion, pi0(2,:), pi0(3,:), pi0(4,:));
        end

        % pi0 chain hardcoding at start of Phase 3
        % Models motor-habit consolidation across prev stages (following
        % Lucy's sim for Mizes)
        c_chain  = 0.7;
        c_other  = (1 - c_chain) / (n_actions - 1);
        pi0_init = c_other * ones(n_actions, n_actions);
        chain_pairs = [5 1; 1 2; 2 3; 3 4; 4 5];
        for cp = 1:size(chain_pairs, 1)
            pi0_init(chain_pairs(cp,1), chain_pairs(cp,2)) = c_chain;
        end
        pi0 = pi0_init;

        % Heatmap snapshot: sham Q & pi0 ENTERING Phase 3 -- the partially
        % consolidated 0.70 cache that actually drives the uncued test
        % (previously captured at end-of-Phase-1, where pi0 had saturated to 1.0).
        if strcmp(lesion, 'no_lesion') && animal == 1
            Q_sham_p1 = Q; pi0_sham_p1 = pi0;
        end

        % PHASE 3 (uncued punished: error -> abort, only perfect 5 step gets reward)
        per_sess_correct   = zeros(p3_sessions, 1);
        per_sess_incorrect = zeros(p3_sessions, 1);
        for sess = 1:p3_sessions
            n_correct = 0; n_incorrect = 0;
            for trial = 1:p3_trials
                trace = (animal == 1 && sess == 1 && trial == 1);
                if trace
                    fprintf('  [TRACE] %s Phase3 trial 1 (prev_a=%d):\n', lesion, prev_a);
                end
                [Q, pi0, beta, ok] = run_trial_uncued_punished_traced(agent, Q, pi0, beta, ...
                    prev_a, correct_seq, r_term_uncued, trace);
                if ok; n_correct = n_correct + 1; else; n_incorrect = n_incorrect + 1; end
                prev_a = correct_seq(end);
            end
            per_sess_correct(sess)   = n_correct;
            per_sess_incorrect(sess) = n_incorrect;
        end

       
        for block = 1:n_blocks
            idx = (block-1)*sess_per_block + (1:sess_per_block);
            correct_blocks(g, block, animal)   = sum(per_sess_correct(idx));
            incorrect_blocks(g, block, animal) = sum(per_sess_incorrect(idx));
        end

        fprintf('  animal %d: P1 attempts/trial=%.2f, P3 correct/block=[%s]\n', ...
            animal, p1_attempts_per_trial(g, animal), sprintf('%d ', squeeze(correct_blocks(g,:,animal))));
    end
end

save(fullfile(pwd,'res_turner.mat'),'correct_blocks','group_labels');   % per-agent results (Figs. S2, S7)
% Q and pi0 heatmaps (Sham, end of Phase-1 cued training) -> paper_FIGS/Paradigms
save_qpi0_turner(Q_sham_p1, pi0_sham_p1);   % N25: heatmaps re-enabled (saved inside this folder)

% Stats for Fig 2 (Phase-3 acquisition): correct sequences / block,
% lesion vs Sham, two-sample two-sided t-tests (df = 18).
% Lesion first, Sham second -> positive t/d means lesion exceeds Sham.
% Phase 3 correct sequences — first and last block
sham_first = squeeze(correct_blocks(1, 1,   :));
dls_first  = squeeze(correct_blocks(2, 1,   :));
dms_first  = squeeze(correct_blocks(3, 1,   :));
sham_last  = squeeze(correct_blocks(1, end, :));
dls_last   = squeeze(correct_blocks(2, end, :));
dms_last   = squeeze(correct_blocks(3, end, :));
[~, p_dms_f,   ~, s_dms_f]   = ttest2(dms_first, sham_first);
[~, p_dls_f,   ~, s_dls_f]   = ttest2(dls_first, sham_first);
[~, p_dms_lst, ~, s_dms_lst] = ttest2(dms_last,  sham_last);
[~, p_dls_lst, ~, s_dls_lst] = ttest2(dls_last,  sham_last);

fprintf('\n=== Stats: correct sequences / block — FIRST block ===\n');
fprintf('  Sham=%.1f  DLS=%.1f  DMS=%.1f\n', mean(sham_first), mean(dls_first), mean(dms_first));
fprintf('  DMS vs Sham: t(%d)=%.2f, p=%.3e, d=%.2f %s\n', s_dms_f.df, s_dms_f.tstat, p_dms_f, cohend(dms_first, sham_first), sig_str(p_dms_f));
fprintf('  DLS vs Sham: t(%d)=%.2f, p=%.3e, d=%.2f %s\n', s_dls_f.df, s_dls_f.tstat, p_dls_f, cohend(dls_first, sham_first), sig_str(p_dls_f));

fprintf('\n=== Stats: correct sequences / block — LAST block ===\n');
fprintf('  Sham=%.1f  DLS=%.1f  DMS=%.1f\n', mean(sham_last), mean(dls_last), mean(dms_last));
fprintf('  DMS vs Sham: t(%d)=%.2f, p=%.3e, d=%.2f %s\n', s_dms_lst.df, s_dms_lst.tstat, p_dms_lst, cohend(dms_last, sham_last), sig_str(p_dms_lst));
fprintf('  DLS vs Sham: t(%d)=%.2f, p=%.3e, d=%.2f %s\n', s_dls_lst.df, s_dls_lst.tstat, p_dls_lst, cohend(dls_last, sham_last), sig_str(p_dls_lst));

% Plot
if ~exist('figures_devaluation', 'dir'); mkdir('figures_devaluation'); end


figure('Position', [80 80 500 400]); hold on;
mb = mean(p1_attempts_per_trial, 2);
sb = std(p1_attempts_per_trial, [], 2) / sqrt(n_animals);
b = bar(mb, 'FaceColor', 'flat'); for g = 1:n_groups; b.CData(g,:) = colors(g,:); end
errorbar(1:n_groups, mb, sb, 'k.', 'LineWidth', 1.2);
yline(5, '--k', 'Perfect = 5');
set(gca, 'XTick', 1:n_groups, 'XTickLabel', group_labels, 'FontSize', 11);
ylabel('Attempts per trial (last Phase 1 session)', 'FontSize', 11);
title('Phase 1 efficiency (lower = better)', 'FontSize', 12);
ylim([0 max(mb+sb)*1.3]);
save('figures_devaluation/turner_final_blocks_data.mat', 'correct_blocks', 'incorrect_blocks', 'group_labels', 'colors');
saveas(gcf, 'figures_devaluation/fig_turner_v3_phase1.png'); print(gcf, 'figures_devaluation/fig_turner_v3_phase1.svg', '-dsvg', '-painters');   % SVG export

% Fig 2E of paper -- correct sequences per block 
mk = {'o', '^', 's'};   % Sham circle, DLS triangle, DMS square (as Turner Fig 2E in paper)
figure('Position', [80 80 900 400]);
subplot(1,2,1); hold on;
for g = 1:n_groups
    ym = squeeze(mean(correct_blocks(g,:,:), 3));
    ye = squeeze(std(correct_blocks(g,:,:), [], 3)) / sqrt(n_animals);
    errorbar(1:n_blocks, ym, ye, ['-' mk{g}], 'Color', colors(g,:), 'LineWidth', 1.5, 'MarkerSize', 7, ...
        'MarkerFaceColor', colors(g,:));
end
legend(group_labels, 'Location', 'southeast'); legend boxoff;
xlabel('Block (3 sessions)'); ylabel('Correct sequences / block');
title('Fig 2E -- Punished acquisition (Stage 5)', 'FontSize', 11);
grid off; box off;

subplot(1,2,2); hold on;
for g = 1:n_groups
    ym = squeeze(mean(incorrect_blocks(g,:,:), 3));
    ye = squeeze(std(incorrect_blocks(g,:,:), [], 3)) / sqrt(n_animals);
    errorbar(1:n_blocks, ym, ye, ['-' mk{g}], 'Color', colors(g,:), 'LineWidth', 1.5, 'MarkerSize', 7, ...
        'MarkerFaceColor', colors(g,:));
end
legend(group_labels, 'Location', 'northeast'); legend boxoff;
xlabel('Block (3 sessions)'); ylabel('Incorrect (aborted) sequences / block');
title('Fig 2F analog -- Aborts under punishment', 'FontSize', 11);
grid off; box off;
sgtitle('Turner Fig 2E/F -- Stage 5 punished acquisition', 'FontSize', 12);
saveas(gcf, 'figures_devaluation/fig_turner_v3_fig2e_markers.png'); print(gcf, 'figures_devaluation/fig_turner_v3_fig2e_markers.svg', '-dsvg', '-painters');   % SVG export

% First vs Last block bar plot (match pub. fig style/color)
plot_order   = [1, 3, 2];
plot_labels  = {'Sham', 'DMS lesion', 'DLS lesion'};
plot_colors  = [1 1 1; 0 0 0.8; 0.8 0 0];  

first_mean = squeeze(mean(correct_blocks(plot_order, 1,   :), 3));
last_mean  = squeeze(mean(correct_blocks(plot_order, end, :), 3));
first_sem  = squeeze(std(correct_blocks(plot_order, 1,   :), [], 3)) / sqrt(n_animals);
last_sem   = squeeze(std(correct_blocks(plot_order, end, :), [], 3)) / sqrt(n_animals);

figure('Position', [80 80 400 420]); hold on;
bdata = [first_mean, last_mean]';   
b = bar(bdata, 'grouped', 'BarWidth', 0.9);
for g = 1:3
    b(g).FaceColor = plot_colors(g,:);
    b(g).EdgeColor = [0 0 0];
    b(g).LineWidth = 1.2;
end
for g = 1:3
    errorbar(b(g).XEndPoints, [first_mean(g), last_mean(g)], ...
             [first_sem(g),   last_sem(g)],   'k.', 'LineWidth', 1.2, 'CapSize', 8);
end

% Pairwise significance tests (two-sample t-test) on each block.
%
y_max  = max([first_mean+first_sem; last_mean+last_sem]);
y_step = y_max * 0.08;
pair_idx = [1 2; 1 3; 2 3];   
for block_i = 1:2   
    if block_i == 1; block_data = squeeze(correct_blocks(plot_order, 1,   :));
    else;          block_data = squeeze(correct_blocks(plot_order, end, :)); end
    y_tier = y_max * 1.10;
    for p_i = 1:size(pair_idx, 1)
        gA = pair_idx(p_i, 1); gB = pair_idx(p_i, 2);
        [~, p_val] = ttest2(block_data(gA, :), block_data(gB, :));
        if p_val < 0.001;     stars = '***';
        elseif p_val < 0.01;  stars = '**';
        elseif p_val < 0.05;  stars = '*';
        else;                 stars = '';
        end
        if ~isempty(stars)
            xA = b(gA).XEndPoints(block_i);
            xB = b(gB).XEndPoints(block_i);
            line([xA xB], [y_tier y_tier], 'Color', 'k', 'LineWidth', 1);
            text((xA+xB)/2, y_tier + y_step*0.3, stars, ...
                'HorizontalAlignment', 'center', 'FontSize', 14, 'FontWeight', 'bold');
            y_tier = y_tier + y_step;
        end
    end
end

set(gca, 'XTick', 1:2, 'XTickLabel', {'First', 'Last'}, 'FontSize', 12);
xlabel('Block', 'FontSize', 12);
ylabel('Correct sequences / block', 'FontSize', 12);
legend(plot_labels, 'Location', 'northwest'); legend boxoff;
ylim([0 y_max * 1.45]);
title('Phase 3: First vs Last block', 'FontSize', 12);
box off;
saveas(gcf, 'figures_devaluation/fig_turner_v3_firstlast.png'); print(gcf, 'figures_devaluation/fig_turner_v3_firstlast.svg', '-dsvg', '-painters');   % SVG export

end


% PHASE 1 -- cued trial 
function [Q, pi0, beta, total_attempts] = run_trial_cued(agent, Q, pi0, beta, prev_a, target, r_step, r_term)
max_attempts = 100;   
total_attempts = 0;
for k = 1:length(target)
    s_t = target(k);
    n_attempts = 0;
    correct = false;
    while ~correct && n_attempts < max_attempts
        n_attempts = n_attempts + 1;
        [a, policy] = sample_action(Q(s_t,:), pi0(prev_a,:), beta, agent.lambda);

        correct = (a == target(k));
        is_terminal = correct && (k == length(target));
        if correct
            r = r_step + (is_terminal * r_term);
        else
            r = 0;
        end

      
        if correct && k < length(target)
            s_next = target(k+1);
            Vstar = soft_value(Q(s_next,:), pi0(a,:), beta, agent.lambda);
        else
            Vstar = 0;
        end

       
        delta = r + agent.gamma * Vstar - Q(s_t, a);
        Q(s_t, a) = Q(s_t, a) + agent.lrate_Q * delta;

        
        pi0 = update_pi0(pi0, prev_a, policy, agent.lrate_pi0);

      
        if agent.k > 0 && beta < agent.beta_max; beta = beta + agent.k; end

        prev_a = a;
    end
    total_attempts = total_attempts + n_attempts;
end
end



% PHASE 2 -- uncued lenient 
function [Q, pi0, beta] = run_trial_uncued_lenient(agent, Q, pi0, beta, prev_a, target, r_term)
% Phase 2 uncued lenient: Q frozen, pi0 KEEPS updating 
beta_floor = 0.05;
max_attempts = 100;
for k = 1:length(target)
    n_attempts = 0;
    correct = false;
    while ~correct && n_attempts < max_attempts
        n_attempts = n_attempts + 1;
        Qbel = mean(Q, 1);
        [a, policy] = sample_action(Qbel, pi0(prev_a,:), beta, agent.lambda);
        correct = (a == target(k));
        pi0 = update_pi0(pi0, prev_a, policy, agent.lrate_pi0);
        beta = max(beta + agent.k_uncued, beta_floor);
        prev_a = a;
    end
end
end


% PHASE 3 -- uncued punished: error -> trial aborts immediately, no reward.
% Reward only on PERFECT 5-step completion.
function [Q, pi0, beta, ok] = run_trial_uncued_punished(agent, Q, pi0, beta, prev_a, target, r_term)
beta_floor = 0.05;
ok = false;
for k = 1:length(target)
    Qbel = mean(Q, 1);
    [a, policy] = sample_action(Qbel, pi0(prev_a,:), beta, agent.lambda);
    pi0 = update_pi0(pi0, prev_a, policy, agent.lrate_pi0);
    beta = max(beta + agent.k_uncued, beta_floor);
    prev_a = a;
    if a ~= target(k); return; end
end
ok = true;
end


function [Q, pi0, beta, ok] = run_trial_uncued_punished_traced(agent, Q, pi0, beta, prev_a, target, r_term, trace)
beta_floor = 0.05;
ok = false;
for k = 1:length(target)
    Qbel = mean(Q, 1);
    [a, policy] = sample_action(Qbel, pi0(prev_a,:), beta, agent.lambda);
    if trace
        fprintf('    step %d (target=%d prev_a=%d): Qbel=[%.2f %.2f %.2f %.2f %.2f] pi0(p,:)=[%.3f %.3f %.3f %.3f %.3f] pol=[%.3f %.3f %.3f %.3f %.3f] beta=%.2f -> a=%d\n', ...
            k, target(k), prev_a, Qbel, pi0(prev_a,:), policy, beta, a);
    end
    pi0 = update_pi0(pi0, prev_a, policy, agent.lrate_pi0);
    beta = max(beta + agent.k_uncued, beta_floor);
    prev_a = a;
    if a ~= target(k)
        if trace; fprintf('    --> ABORT (a=%d != target=%d)\n', a, target(k)); end
        return;
    end
end
ok = true;
if trace; fprintf('    --> SUCCESS\n'); end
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
if lambda == 0
    log_terms = beta * Q_row;
else
    pi0_safe  = max(pi0_row, 1e-12);
    log_terms = beta * Q_row + lambda * log(pi0_safe);
end
V = logsumexp(log_terms) / beta;
end


function pi0 = update_pi0(pi0, prev_a, policy, lrate)
if lrate <= 0; return; end
pi0(prev_a, :) = pi0(prev_a, :) + lrate * (policy - pi0(prev_a, :));
pi0(prev_a, :) = max(pi0(prev_a, :), 1e-12);
pi0(prev_a, :) = pi0(prev_a, :) / sum(pi0(prev_a, :));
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


function agent = make_agent(lesion, ov)
if nargin < 2; ov = struct(); end
agent.lesion    = lesion;
agent.gamma     = 0.9;
agent.beta0     = 0.5;
agent.beta_max  = 10;
agent.lrate_Q   = 0.05;    % NEWPARAMS (was 0.005)
agent.lrate_pi0 = 0.005;
agent.k         = 0.003;    % FINAL (paper 0.001)     % beta grows in cued (Phase 1)
agent.k_uncued  = -0.01;     % beta decays in uncued (Phase 2 + 3)
%
lambda_sd = 0.05;
agent.lambda = 1.0 + lambda_sd * randn();

if strcmp(lesion, 'DMS')
    agent.lrate_Q = 0.025;   % NEWPARAMS DMS (was 0.001)
    agent.lambda  = 1.05 + lambda_sd * randn();   % TAU105: DMS tau kept at paper value 1.05
elseif strcmp(lesion, 'DLS')
    agent.lambda  = 0 + 0.05 * randn();
    agent.lambda  = max(agent.lambda, 0);
end

% sweep tests for robustness
if isfield(ov, 'tau_mean')
    agent.lambda = max(ov.tau_mean + lambda_sd * randn(), 0);
end
if isfield(ov, 'alpha_div')
    agent.lrate_Q = 0.05 / ov.alpha_div;   % NEWPARAMS base (was 0.005)
end
% vanilla RL: 
if (isfield(ov, 'vanilla') && ov.vanilla) || no_pi0()
    agent.lambda = 0;
end
end


% MODEL COMPARISON: policy-regularization model vs vanilla RL.
% Vanilla RL =  (no pi0).
function run_turner_compare()
P.n_animals      = 25;   % N25SUPP
P.n_steps        = 5;
P.n_actions      = 5;
P.correct_seq    = 1:5;
P.p1_sessions    = 50;
P.p1_trials      = 100;
P.r_step_cued    = 0.0;
P.r_term_cued    = 1.0;
P.p2_sessions    = 1;
P.p2_trials      = 200;
P.p3_sessions    = 15;
P.p3_trials      = 200;
P.sess_per_block = 3;
P.r_term_uncued  = 1.0;

lesion_groups = {'DLS', 'DMS', 'no_lesion'};
group_labels  = {'DLS', 'DMS', 'Sham'};
nG = numel(lesion_groups);

variants      = {struct(),  struct('vanilla', true)};
variant_names = {'Policy-regularization model', 'Vanilla RL (no \pi_0)'};

mean_s = zeros(nG, 2); sem_s = zeros(nG, 2);
for v = 1:numel(variants)
    for g = 1:nG
        [mean_s(g,v), sem_s(g,v)] = turner_group_lastblock(lesion_groups{g}, variants{v}, P);
        fprintf('[%s] %s: correct=%.1f +/- %.1f\n', variant_names{v}, group_labels{g}, mean_s(g,v), sem_s(g,v));
    end
end

fontsize_label = 14; fontsize_tick = 13; fontsize_title = 15; fontsize_sgt = 16;
colors = [0.5 0.5 0.5];


y_hi = max(mean_s(:) + sem_s(:)) * 1.2;
figure('Position', [80 80 1000 430]);
for v = 1:2
    subplot(1, 2, v); hold on;
    b = bar(mean_s(:,v), 'FaceColor', 'flat');
    for g = 1:nG; b.CData(g,:) = colors; end
    errorbar(1:nG, mean_s(:,v), sem_s(:,v), 'k.', 'LineWidth', 1.2);
    set(gca, 'XTick', 1:nG, 'XTickLabel', group_labels, 'FontSize', fontsize_tick);
    ylabel('Correct sequences (last block)', 'FontSize', fontsize_label);
    title(variant_names{v}, 'FontSize', fontsize_title);
    ylim([0 y_hi]);
    if v == 2
        text(2, y_hi*0.55, {'\approx 0 for all groups', '(no group executes', 'the uncued sequence)'}, ...
            'HorizontalAlignment', 'center', 'FontSize', 12, 'FontAngle', 'italic');
    end
end
sgtitle('Heterogeneous sequencing: policy-regularization vs vanilla RL', 'FontSize', fontsize_sgt);
if ~exist('figures_devaluation', 'dir'); mkdir('figures_devaluation'); end
CMP = struct('m', mean_s, 's', sem_s); CMP.labels = group_labels; save('figures_supp/cmp_turner.mat', 'CMP');   % N25SUPP
saveas(gcf, 'figures_supp/fig_turner_vanilla_compare.png'); print(gcf, 'figures_supp/fig_turner_vanilla_compare.svg', '-dsvg', '-painters');   % SVG export
fprintf('\nSaved: figures_devaluation/fig_turner_vanilla_compare.png\n');
if ~exist('paper_FIGS/Robustness&VanillaRL', 'dir'); mkdir('paper_FIGS/Robustness&VanillaRL'); end
set(gcf,'Units','inches'); fpos_=get(gcf,'Position');
set(gcf,'PaperUnits','inches','PaperPosition',[0 0 fpos_(3) fpos_(4)],'PaperSize',[fpos_(3) fpos_(4)]);
print(gcf, 'figures_supp/fig_turner_vanilla_compare.pdf', '-dpdf', '-painters');
fprintf('Saved: ../paper_FIGS/Robustness&VanillaRL/fig_turner_vanilla_compare.pdf\n');
end



% ROBUSTNESS SWEEP (tau, alpha_Q).
function run_turner_sweep()
% shared task params 
P.n_animals      = 25;   % N25SUPP
P.n_steps        = 5;
P.n_actions      = 5;
P.correct_seq    = 1:5;
P.p1_sessions    = 50;
P.p1_trials      = 100;
P.r_step_cued    = 0.0;
P.r_term_cued    = 1.0;
P.p2_sessions    = 1;
P.p2_trials      = 200;
P.p3_sessions    = 15;
P.p3_trials      = 200;
P.sess_per_block = 3;
P.r_term_uncued  = 1.0;

% Sham
[seq_sham, sem_sham] = turner_group_lastblock('no_lesion', struct(), P);
fprintf('[SWEEP] Sham last-block correct = %.1f +/- %.1f\n', seq_sham, sem_sham);

% (1) DMS tau sweep  (chosen = 1.05) 
dms_taus = [1.0 1.05 1.1 1.2 1.35 1.5];
seq_dms_tau = zeros(size(dms_taus)); sem_dms_tau = zeros(size(dms_taus));
for i = 1:numel(dms_taus)
    [seq_dms_tau(i), sem_dms_tau(i)] = turner_group_lastblock('DMS', struct('tau_mean', dms_taus(i)), P);
    fprintf('[SWEEP DMS  tau=%.2f] correct=%.1f +/- %.1f\n', dms_taus(i), seq_dms_tau(i), sem_dms_tau(i));
end

% (2) DMS alpha_Q divisor sweep  (chosen = 2)
dms_divs = [1 2 3 5 10];
seq_dms_alpha = zeros(size(dms_divs)); sem_dms_alpha = zeros(size(dms_divs));
for i = 1:numel(dms_divs)
    [seq_dms_alpha(i), sem_dms_alpha(i)] = turner_group_lastblock('DMS', struct('alpha_div', dms_divs(i)), P);
    fprintf('[SWEEP DMS  alpha=0.05/%d] correct=%.1f +/- %.1f\n', dms_divs(i), seq_dms_alpha(i), sem_dms_alpha(i));
end

% (3) DLS tau sweep  (chosen = 0)
dls_taus = [0 0.1 0.2 0.3 0.5];
seq_dls = zeros(size(dls_taus)); sem_dls = zeros(size(dls_taus));
for i = 1:numel(dls_taus)
    [seq_dls(i), sem_dls(i)] = turner_group_lastblock('DLS', struct('tau_mean', dls_taus(i)), P);
    fprintf('[SWEEP DLS  tau=%.2f] correct=%.1f +/- %.1f\n', dls_taus(i), seq_dls(i), sem_dls(i));
end

% Plots
y_hi = max([seq_dms_tau + sem_dms_tau, seq_dms_alpha + sem_dms_alpha, ...
            seq_dls + sem_dls, seq_sham]) * 1.15;
yl   = [0 y_hi];

fontsize_label = 15; fontsize_tick = 13; fontsize_title = 16; fontsize_sgt = 17;

figure('Position', [80 80 1150 360]);

subplot(1,3,1); hold on;
errorbar(dms_taus, seq_dms_tau, sem_dms_tau, '-o', 'LineWidth', 1.8, 'Color', [0 0 0.8], 'MarkerFaceColor', [0 0 0.8], 'CapSize', 6);
yline(seq_sham, '--k', 'Sham');
xline(1.05, ':', 'chosen');   % TAU105
xlabel('DMS \tau', 'FontSize', fontsize_label);
ylabel('Correct sequences (last block)', 'FontSize', fontsize_label);
title('DMS \tau sweep', 'FontSize', fontsize_title); box off; ylim(yl);
set(gca, 'FontSize', fontsize_tick);

subplot(1,3,2); hold on;
errorbar(dms_divs, seq_dms_alpha, sem_dms_alpha, '-o', 'LineWidth', 1.8, 'Color', [0 0 0.8], 'MarkerFaceColor', [0 0 0.8], 'CapSize', 6);
yline(seq_sham, '--k', 'Sham');
xline(2, ':', 'chosen');   % NEWPARAMS
xlabel('DMS \alpha_Q divisor  (\alpha_Q = 0.05 / div)', 'FontSize', fontsize_label);
ylabel('Correct sequences (last block)', 'FontSize', fontsize_label);
title('DMS \alpha_Q sweep', 'FontSize', fontsize_title); box off; ylim(yl);
set(gca, 'FontSize', fontsize_tick);

subplot(1,3,3); hold on;
errorbar(dls_taus, seq_dls, sem_dls, '-o', 'LineWidth', 1.8, 'Color', [0.8 0 0], 'MarkerFaceColor', [0.8 0 0], 'CapSize', 6);
yline(seq_sham, '--k', 'Sham');
xline(0, ':', 'chosen');
xlabel('DLS \tau', 'FontSize', fontsize_label);
ylabel('Correct sequences (last block)', 'FontSize', fontsize_label);
title('DLS \tau sweep', 'FontSize', fontsize_title); box off; ylim(yl);
set(gca, 'FontSize', fontsize_tick);

sgtitle('Turner sequencing — robustness of the dissociation to lesion magnitudes', 'FontSize', fontsize_sgt);
if ~exist('figures_devaluation', 'dir'); mkdir('figures_devaluation'); end
saveas(gcf, 'figures_supp/fig_turner_sweep.png'); print(gcf, 'figures_supp/fig_turner_sweep.svg', '-dsvg', '-painters');   % SVG export
fprintf('\nSaved: figures_devaluation/fig_turner_sweep.png\n');
if ~exist('paper_FIGS/Robustness&VanillaRL', 'dir'); mkdir('paper_FIGS/Robustness&VanillaRL'); end
set(gcf,'Units','inches'); fpos_=get(gcf,'Position');
set(gcf,'PaperUnits','inches','PaperPosition',[0 0 fpos_(3) fpos_(4)],'PaperSize',[fpos_(3) fpos_(4)]);
print(gcf, 'figures_supp/fig_turner_sweep.pdf', '-dpdf', '-painters');
fprintf('Saved: ../paper_FIGS/Robustness&VanillaRL/fig_turner_sweep.pdf\n');
end


% Extended DLS tau sweep (R1 point 4): where does a partial DLS lesion leave the floor?
function run_turner_dlstau()
P.n_animals = 25; P.n_steps = 5; P.n_actions = 5; P.correct_seq = 1:5;
P.p1_sessions = 50; P.p1_trials = 100; P.r_step_cued = 0.0; P.r_term_cued = 1.0;
P.p2_sessions = 1; P.p2_trials = 200; P.p3_sessions = 15; P.p3_trials = 200;
P.sess_per_block = 3; P.r_term_uncued = 1.0;
[m_sham, s_sham] = turner_group_lastblock('no_lesion', struct(), P);
fprintf('[DLSTAU] Sham = %.1f +/- %.1f\n', m_sham, s_sham);
taus = [0 0.25 0.5 0.6 0.7 0.8 0.9 0.925 0.95 0.975 1.0];
m = zeros(size(taus)); s = zeros(size(taus));
for i = 1:numel(taus)
    [m(i), s(i)] = turner_group_lastblock('DLS', struct('tau_mean', taus(i)), P);
    fprintf('[DLSTAU tau=%.2f] correct = %.1f +/- %.1f\n', taus(i), m(i), s(i));
end
save('figures_supp/turner_dls_tau_extended.mat', 'taus', 'm', 's', 'm_sham', 's_sham');
% (A) block curves: Sham, DMS, DLS at several tau
ct = [0 0.5 0.9 0.95 0.975];
Bs = turner_group_blocks('no_lesion', struct(), P); Bd = turner_group_blocks('DMS', struct(), P);
Bl = cell(1, numel(ct));
for i = 1:numel(ct); Bl{i} = turner_group_blocks('DLS', struct('tau_mean', ct(i)), P); end
save('figures_supp/turner_dls_tau_extended.mat', 'taus', 'm', 's', 'm_sham', 's_sham', 'ct', 'Bs', 'Bd', 'Bl');
set(groot, 'defaultAxesFontName', 'Palatino', 'defaultTextFontName', 'Palatino', 'defaultLegendFontName', 'Palatino');
f = figure('Position', [80 80 1050 420], 'Color', 'w');
sem = @(X) std(X, [], 2) / sqrt(size(X, 2)); nb = size(Bs, 1);
subplot(1, 2, 1); hold on;
h = gobjects(1, 2 + numel(ct));
h(1) = errorbar(1:nb, mean(Bs, 2), sem(Bs), '-o', 'Color', 'k', 'MarkerFaceColor', 'k', 'LineWidth', 1.5, 'MarkerSize', 6);
h(2) = errorbar(1:nb, mean(Bd, 2), sem(Bd), '-s', 'Color', [0 0 0.8], 'MarkerFaceColor', [0 0 0.8], 'LineWidth', 1.5, 'MarkerSize', 6);
rc = [0.8 0 0] .* linspace(1, 0.45, numel(ct))' + [1 0.75 0.75] .* linspace(0, 0.55, numel(ct))';   % dark red (tau 0) -> pale red
for i = 1:numel(ct)
    h(2 + i) = errorbar(1:nb, mean(Bl{i}, 2), sem(Bl{i}), '-^', 'Color', rc(i,:), 'MarkerFaceColor', rc(i,:), 'LineWidth', 1.5, 'MarkerSize', 6);
end
set(gca, 'XTick', 1:nb, 'FontSize', 12); xlim([0.7 nb + 0.3]); box off;
xlabel('Block (3 sessions)'); ylabel('Correct sequences / block'); title('A. Partial DLS lesions across blocks', 'FontSize', 13);
legend(h, [{'Sham', 'DMS lesion'}, arrayfun(@(t) sprintf('DLS, \\tau = %g', t), ct, 'UniformOutput', false)], 'Location', 'northwest'); legend boxoff;
subplot(1, 2, 2); hold on;
fill([0 1.05 1.05 0], [m_sham - s_sham, m_sham - s_sham, m_sham + s_sham, m_sham + s_sham], [0.88 0.88 0.88], 'EdgeColor', 'none');
yline(m_sham, 'k--', 'Sham', 'LabelHorizontalAlignment', 'left');
errorbar(taus, m, s, '-^', 'Color', [0.8 0 0], 'MarkerFaceColor', [0.8 0 0], 'LineWidth', 1.6, 'MarkerSize', 6);
xlim([-0.03 1.05]); ylim([0 max([m + s, m_sham + s_sham]) * 1.15]); box off; set(gca, 'FontSize', 12);
xlabel('DLS \tau (0 = full lesion, 1 = intact)'); ylabel('Correct sequences (last block)');
title('B. Last block vs DLS \tau', 'FontSize', 13);
base = 'figures_supp/fig_turner_dls_tau_extended';
saveas(f, [base '.png']); print(f, [base '.svg'], '-dsvg', '-painters');
exportgraphics(f, [base '.pdf'], 'ContentType', 'vector');
end

function [seq_mean, seq_sem] = turner_group_lastblock(lesion, ov, P)
rng(2205);   % N25SUPP: same random draws at every sweep point / variant
n_blocks = P.p3_sessions / P.sess_per_block;
lastblock_per_animal = zeros(1, P.n_animals);

for animal = 1:P.n_animals
    agent  = make_agent(lesion, ov);
    Q      = zeros(P.n_steps, P.n_actions);
    pi0    = ones(P.n_actions, P.n_actions) / P.n_actions;
    beta   = agent.beta0;
    prev_a = P.correct_seq(end);

    % PHASE 1 (cued training)
    for sess = 1:P.p1_sessions
        for trial = 1:P.p1_trials
            [Q, pi0, beta, ~] = run_trial_cued(agent, Q, pi0, beta, ...
                prev_a, P.correct_seq, P.r_step_cued, P.r_term_cued);
            prev_a = P.correct_seq(end);
        end
    end

    % PHASE 2 (uncued lenient)
    for sess = 1:P.p2_sessions
        for trial = 1:P.p2_trials
            [Q, pi0, beta] = run_trial_uncued_lenient(agent, Q, pi0, beta, ...
                prev_a, P.correct_seq, P.r_term_uncued);
            prev_a = P.correct_seq(end);
        end
    end

    % pi0 chain hardcoding at start of Phase 3 (matches main sim)
    c_chain  = 0.7;
    c_other  = (1 - c_chain) / (P.n_actions - 1);
    pi0_init = c_other * ones(P.n_actions, P.n_actions);
    chain_pairs = [5 1; 1 2; 2 3; 3 4; 4 5];
    for cp = 1:size(chain_pairs, 1)
        pi0_init(chain_pairs(cp,1), chain_pairs(cp,2)) = c_chain;
    end
    pi0 = pi0_init;

    % PHASE 3 
    per_sess_correct = zeros(P.p3_sessions, 1);
    for sess = 1:P.p3_sessions
        n_correct = 0;
        for trial = 1:P.p3_trials
            [Q, pi0, beta, ok] = run_trial_uncued_punished(agent, Q, pi0, beta, ...
                prev_a, P.correct_seq, P.r_term_uncued);
            if ok; n_correct = n_correct + 1; end
            prev_a = P.correct_seq(end);
        end
        per_sess_correct(sess) = n_correct;
    end

    idx = (n_blocks-1)*P.sess_per_block + (1:P.sess_per_block);
    lastblock_per_animal(animal) = sum(per_sess_correct(idx));
end

seq_mean = mean(lastblock_per_animal);
seq_sem  = std(lastblock_per_animal) / sqrt(P.n_animals);
end

function B = turner_group_blocks(lesion, ov, P)   % N25SUPP: blocks x animals
rng(2205);   % N25SUPP: same random draws at every sweep point / variant
n_blocks = P.p3_sessions / P.sess_per_block;
B = zeros(n_blocks, P.n_animals);

for animal = 1:P.n_animals
    agent  = make_agent(lesion, ov);
    Q      = zeros(P.n_steps, P.n_actions);
    pi0    = ones(P.n_actions, P.n_actions) / P.n_actions;
    beta   = agent.beta0;
    prev_a = P.correct_seq(end);

    % PHASE 1 (cued training)
    for sess = 1:P.p1_sessions
        for trial = 1:P.p1_trials
            [Q, pi0, beta, ~] = run_trial_cued(agent, Q, pi0, beta, ...
                prev_a, P.correct_seq, P.r_step_cued, P.r_term_cued);
            prev_a = P.correct_seq(end);
        end
    end

    % PHASE 2 (uncued lenient)
    for sess = 1:P.p2_sessions
        for trial = 1:P.p2_trials
            [Q, pi0, beta] = run_trial_uncued_lenient(agent, Q, pi0, beta, ...
                prev_a, P.correct_seq, P.r_term_uncued);
            prev_a = P.correct_seq(end);
        end
    end

    % pi0 chain hardcoding at start of Phase 3 (matches main sim)
    c_chain  = 0.7;
    c_other  = (1 - c_chain) / (P.n_actions - 1);
    pi0_init = c_other * ones(P.n_actions, P.n_actions);
    chain_pairs = [5 1; 1 2; 2 3; 3 4; 4 5];
    for cp = 1:size(chain_pairs, 1)
        pi0_init(chain_pairs(cp,1), chain_pairs(cp,2)) = c_chain;
    end
    pi0 = pi0_init;

    % PHASE 3 
    per_sess_correct = zeros(P.p3_sessions, 1);
    for sess = 1:P.p3_sessions
        n_correct = 0;
        for trial = 1:P.p3_trials
            [Q, pi0, beta, ok] = run_trial_uncued_punished(agent, Q, pi0, beta, ...
                prev_a, P.correct_seq, P.r_term_uncued);
            if ok; n_correct = n_correct + 1; end
            prev_a = P.correct_seq(end);
        end
        per_sess_correct(sess) = n_correct;
    end

    B(:, animal) = sum(reshape(per_sess_correct, P.sess_per_block, n_blocks), 1)';
end
end

% Q and default-policy heatmaps, Sham at end of Phase-1 training.

function save_qpi0_turner(Q, pi0)
lab = {'1','2','3','4','5'};
save_qpi0_pair(Q, pi0, lab, lab, lab, lab, '\pi_0(a | a_{t-1})', 'turner_qpi0');
end

function save_qpi0_pair(Q, pi0, Qrows, Qcols, Prows, Pcols, Plab, fname)
Qn = Q / max(Q(:));
n = 256; c1 = [0.96 0.98 1.00]; c2 = [0.13 0.32 0.46];
cmap = [linspace(c1(1),c2(1),n)' linspace(c1(2),c2(2),n)' linspace(c1(3),c2(3),n)'];
f = figure('Position',[100 100 900 380],'Color','w');
axQ = axes('Position',[0.08 0.16 0.37 0.66]);
draw_hm_blue(axQ, Qn, Qrows, Qcols, 'Q(s,a)  (normalized)', cmap);
axP = axes('Position',[0.57 0.16 0.37 0.66]);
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
            'Color', tc, 'FontSize', 8);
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
