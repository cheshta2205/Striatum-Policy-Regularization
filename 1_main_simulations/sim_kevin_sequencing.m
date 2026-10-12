% sim_kevin_sequencing.m -- cued vs. automatic sequence execution (Mizes et al., 2023), Fig. 5;
% bars are mean +/- SEM.
% Modes (n = 25 agents per group, rng(2205)):
%   'main'          main simulation and figure; saves per-agent results res_*.mat
%   'sweep'         lesion-parameter robustness sweep (Fig. S1), rng reset at each sweep point
%   'vanilla'       side-by-side check vs vanilla RL
%   'main_vanilla'  main protocol with the default policy removed in every group (Fig. S2);
%                   outputs (incl. res_*.mat) go to vanilla_run/
% cheshta bhatia, may 1 2026 - built on top of Lucy's actor_critic_sim_auto
% script. 
%
% Mizes et al. (2023) piano sequence task -- final version.
% Two measurement tracks share similar early-training protocol, then diverge:
%
%   SHARED TRAINING 
%     Stage 1: 1-cue, 1-press, per-press reward
%     Stage 2: random 2-cue, 2-press, sequence-end reward
%
%   BRANCH A -- CUED
%     Stage 3a: random 3-cue, 3-press, sequence-end gives reward (if all 3
%     correct)
%     -> autopreply lesion + measure on random 3-cue task(this is kevin's cued
%     task) 
%
%   BRANCH B -- AUTO (tests pi0-driven habit)
%     Stage 3b: fixed 3 step: 2->1->3 cued, sequence-end reward 
%     Stage 4b: uncued 2->1->3, sequence-end reward
%     -> autopreply lesion + measure on uncued task (kevin's auto)
%
%
% State:  s in {1,2,3} (cue L/C/R); s = 0 if uncued.
% Action: a in {1,2,3} (press L/C/R).
% mu:     [3 x 3] row index h in {a_prev=1, a_prev=2, a_prev=3}.

function sim_kevin_sequencing(mode)

addpath(genpath(fullfile(fileparts(mfilename('fullpath')), 'helper_functions')));
if ~exist('figures_supp', 'dir'); mkdir('figures_supp'); end
if nargin < 1; mode = 'main'; end
rng(2205);

% Fig. S2: whole main protocol with the default policy removed in every group
% (tau = 0, vanilla soft-Q). Run with: sim_kevin_sequencing('main_vanilla')
if strcmp(mode, 'main_vanilla')
    if ~exist('vanilla_run', 'dir'); mkdir('vanilla_run'); end
    here = pwd; cd('vanilla_run'); setappdata(0, 'NO_PI0', true);
    cleanup = onCleanup(@() restore_after_vanilla(here));
    mode = 'main';
end

% Robustness sweep over the chosen lesion magnitudes (tau, alpha_Q).
% Run with: sim_kevin_sequencing('sweep') %for supplementary fig
if strcmp(mode, 'sweep')
    run_kevin_sweep();
    return;
end

% Model comparison vs vanilla RL 
% Run with: sim_kevin_sequencing('vanilla')
if strcmp(mode, 'vanilla')
    run_kevin_compare();
    return;
end

n_animals     = 25;   % N25 (was 10)
lesion_groups = {'DLS', 'DMS'};
group_labels  = {'DLS lesion', 'DMS lesion'};
nG = numel(lesion_groups);

%cued, random 3-cue
cue_pre  = zeros(nG, n_animals);
cue_post = zeros(nG, n_animals);

%auto, uncued 2-1-3- fixed seq 
aut_pre  = zeros(nG, n_animals);
aut_post = zeros(nG, n_animals);
seq_pre  = zeros(nG, n_animals);
seq_post = zeros(nG, n_animals);

for g = 1:nG
    lesion = lesion_groups{g};
    fprintf('\n=== %s ===\n', group_labels{g});
    for ai = 1:n_animals
        [cuepre, cuepost, autopre, autopost, seqpreacc, seqpostacc, Qa, mua] = run_animal(lesion);
        if g == 1 && ai == 1; Q_auto = Qa; mu_auto = mua; end   
        cue_pre(g, ai) = cuepre;  cue_post(g, ai) = cuepost;
        aut_pre(g, ai) = autopre;  aut_post(g, ai) = autopost;
        seq_pre(g, ai) = seqpreacc;  seq_post(g, ai) = seqpostacc;
        fprintf('  animal %d: CUE pre=%.2f post=%.2f | AUTO pre=%.2f post=%.2f | SEQ pre=%.2f post=%.2f\n', ...
            ai, cuepre, cuepost, autopre, autopost, seqpreacc, seqpostacc);
    end
end


% Stats: pre vs post lesion, within-animal 
for g = 1:nG
    fprintf('\n=== Stats: %s — pre vs post (Wilcoxon signed-rank, n=%d) ===\n', ...
        group_labels{g}, n_animals);
    % CUE branch: random 3-cue accuracy
    [p_cue, ~, st_cue] = signrank(cue_pre(g,:), cue_post(g,:));
    fprintf('  CUE : median pre=%.2f post=%.2f | W=%g, p=%.3e %s\n', ...
        median(cue_pre(g,:)), median(cue_post(g,:)), st_cue.signedrank, p_cue, sig_str(p_cue));
    % AUTO branch: uncued 2-1-3 sequence accuracy
    [p_aut, ~, st_aut] = signrank(seq_pre(g,:), seq_post(g,:));
    fprintf('  AUTO: median pre=%.2f post=%.2f | W=%g, p=%.3e %s\n', ...
        median(seq_pre(g,:)), median(seq_post(g,:)), st_aut.signedrank, p_aut, sig_str(p_aut));
end

% plot-  Reward-delivery accuracy for both branches
% (fraction of trials where the full 3 press sequence was correct => reward delivered)

save('figures_devaluation/kevin_final_reward_data.mat', 'cue_pre', 'cue_post', 'seq_pre', 'seq_post', 'group_labels');
for g = 1:nG
    fprintf('%s mean: CUE pre=%.3f post=%.3f | AUTO pre=%.3f post=%.3f\n', group_labels{g}, ...
        mean(cue_pre(g,:)), mean(cue_post(g,:)), mean(seq_pre(g,:)), mean(seq_post(g,:)));
end

% bars = mean across agents, error bars = s.e.m. (as in Yin/Castane/Turner figs)
figure('Position', [80 80 900 400]);
for g = 1:nG
    subplot(1, nG, g); hold on;
    bdata = [mean(cue_pre(g,:)),  mean(cue_post(g,:));  ...
             mean(seq_pre(g,:)),  mean(seq_post(g,:))];
    sem = @(x) std(x) / sqrt(numel(x));
    edata = [sem(cue_pre(g,:)),  sem(cue_post(g,:));  ...
             sem(seq_pre(g,:)),  sem(seq_post(g,:))];
    b = bar(bdata, 'grouped');
    b(1).FaceColor = [0.3 0.3 0.3];    b(1).EdgeColor = 'k';
    b(2).FaceColor = [0.85 0.85 0.85]; b(2).EdgeColor = 'k';
    for i = 1:2
        errorbar(b(i).XEndPoints, bdata(:,i), edata(:,i), 'k.', 'LineWidth', 1.2);
    end
    set(gca, 'XTick', 1:2, 'XTickLabel', {'CUE (Branch A)', 'AUTO (Branch B)'}, 'FontSize', 11);
    ylabel('Fraction of rewarded trials', 'FontSize', 11);
    title(group_labels{g}, 'FontSize', 12);
    if g == 1; legend(b, {'Pre','Post'}, 'Location','southwest'); end
    ylim([0 1]);
end
sgtitle('Branched piano sim: Pre vs Post -- Reward-delivery accuracy', 'FontSize', 13);
if ~exist('figures_devaluation', 'dir'); mkdir('figures_devaluation'); end
saveas(gcf, 'figures_devaluation/fig_kevin_final_reward_mean.png'); print(gcf, 'figures_devaluation/fig_kevin_final_reward_mean.svg', '-dsvg', '-painters');   % SVG export

save(fullfile(pwd,'res_mizes.mat'),'cue_pre','cue_post','seq_pre','seq_post','group_labels');   % per-agent results (Figs. S2, S7)
% Q and default-policy (mu/pi0) heatmaps) 
save_qpi0_kevin(Q_auto, mu_auto);   % N25: heatmaps re-enabled (saved inside this folder)
end


function [cuepre, cuepost, autopre, autopost, seqpreacc, seqpostacc, Q_auto, mu_auto] = run_animal(lesion, ov)
%ov = overrides for vanilla RL comparison..
if nargin < 2; ov = struct(); end
agent.gamma    = 0.9;
agent.beta_max = 10;
agent.beta0    = 0.5;
agent.lrate_Q  = 0.05;    % NEWPARAMS (was 0.005)
agent.lrate_mu = 0.005;
agent.k          = 0.003;       % FINAL (paper 0.001) beta grows in cued
agent.k_uncued   = -0.01;       % beta decays in uncued 
agent.beta_floor = 0.05;
agent.lambda   = 1.0 + 0.05 * randn();
agent.lesion   = 'no_lesion';
% vanilla RL
if (isfield(ov, 'vanilla') && ov.vanilla) || no_pi0(); agent.lambda = 0; end

% Initial state
Q    = zeros(3, 3);
mu   = ones(4, 3) / 3;
beta = agent.beta0;


% Stage 1: 1-cue, 1-press, per-press reward
cfg1 = struct('seq_length', 1, ...
              'fixed_seq', [], ...
              'reward_mode', 'per_press', ...
              'cued', true, ...
              'trials_per_session', 300);
[Q, mu, beta] = train_stage(agent, Q, mu, beta, 20, cfg1);

% Stage 2: random 2-cue, 2-press, sequence-end reward
cfg2 = struct('seq_length', 2, ...
              'fixed_seq', [], ...
              'reward_mode', 'sequence_end', ...
              'cued', true, ...
              'trials_per_session', 100);
[Q, mu, beta] = train_stage(agent, Q, mu, beta, 20, cfg2);

Q_trunk    = Q;
mu_trunk   = mu;
beta_trunk = beta;

% BRANCH A -- cued track 
%
cfg_3a = struct('seq_length', 3, ...
                'fixed_seq', [], ...
                'reward_mode', 'sequence_end', ...
                'cued', true, ...
                'trials_per_session', 100);
[Q_A, mu_A, beta_A] = train_stage(agent, Q_trunk, mu_trunk, beta_trunk, 30, cfg_3a);

% Measure on the random 3-cue task - CUED 
agent_les = autopreply_lesion(agent, lesion, ov);
[~, cuepre]  = measure_stage(agent,     Q_A, mu_A, beta_A, cfg_3a);
[~, cuepost] = measure_stage(agent_les, Q_A, mu_A, beta_A, cfg_3a);

% BRANCH B -- AUTO track 
% Stage 3b: fixed cued 2-1-3, sequence-end reward
cfg_3b = struct('seq_length', 3, ...
                'fixed_seq', [2 1 3], ...
                'reward_mode', 'sequence_end', ...
                'cued', true, ...
                'trials_per_session', 100);
[Q_B, mu_B, beta_B] = train_stage(agent, Q_trunk, mu_trunk, beta_trunk, 500, cfg_3b);   % longer training to push mu chain closer to saturation across animals

% Stage 4b: uncued 2-1-3, sequence-end reward (AUTO)
cfg_4b = struct('seq_length', 3, ...
                'fixed_seq', [2 1 3], ...
                'reward_mode', 'sequence_end', ...
                'cued', false, ...
                'trials_per_session', 100);
[Q_B, mu_B, beta_B] = train_stage(agent, Q_B, mu_B, beta_B, 30, cfg_4b);

% Measure on the uncued task (AUTO)
[autopre, seqpreacc]   = measure_stage(agent,     Q_B, mu_B, beta_B, cfg_4b);
[autopost, seqpostacc] = measure_stage(agent_les, Q_B, mu_B, beta_B, cfg_4b);

% intact trained Q and default policy (mu) from the automatic track, for the heatmautopre
Q_auto = Q_B; mu_auto = mu_B;
end


function agent = autopreply_lesion(agent, lesion, ov)
if nargin < 3; ov = struct(); end
agent.lesion = lesion;
lambda_sd = 0.05;
if strcmp(lesion, 'DMS')
    agent.lrate_Q = 0.025;   % NEWPARAMS DMS (was 0.001)
    agent.lambda  = 1.05 + lambda_sd * randn();   % TAU105: DMS tau kept at paper value 1.05
elseif strcmp(lesion, 'DLS')
    agent.lambda  = max(0.0 + 0.05 * randn(), 0);
end

%  sweep for robustness analysis 
if isfield(ov, 'tau_mean')
    agent.lambda = max(ov.tau_mean + lambda_sd * randn(), 0);
end
if isfield(ov, 'alpha_div')
    agent.lrate_Q = 0.05 / ov.alpha_div;   % NEWPARAMS base (was 0.005)
end
% vanilla RL: force lambda = 0 (no pi0)
if (isfield(ov, 'vanilla') && ov.vanilla) || no_pi0()
    agent.lambda = 0;
end
end


% MODEL COMPARISON: policy-regularization model vs vanilla RL.
% Vanilla RL = tau=0 limit (no pi0), throughout training and readout.

function run_kevin_compare()
P.n_animals = 25;   % N25SUPP

lesion_groups = {'DLS', 'DMS'};
group_labels  = {'DLS', 'DMS'};
nG = numel(lesion_groups);

variants      = {struct(),  struct('vanilla', true)};
variant_names = {'Policy-regularization model', 'Vanilla RL (no \pi_0)'};

cue = zeros(nG, 2); scue = zeros(nG, 2);
aut = zeros(nG, 2); saut = zeros(nG, 2);
for v = 1:numel(variants)
    for g = 1:nG
        [cue(g,v), scue(g,v), aut(g,v), saut(g,v)] = kevin_group_postacc(lesion_groups{g}, variants{v}, P);
        fprintf('[%s] %s: CUE=%.2f+/-%.2f AUTO=%.2f+/-%.2f\n', variant_names{v}, group_labels{g}, cue(g,v), scue(g,v), aut(g,v), saut(g,v));
    end
end

fontsize_label = 14; fontsize_tick = 13; fontsize_title = 15; fontsize_sgt = 16;
cCUE = [0.3 0.3 0.3]; cAUT = [0.8 0.8 0.8];

figure('Position', [80 80 1000 430]);
for v = 1:2
    subplot(1, 2, v); hold on;
    bdata = [cue(:,v), aut(:,v)];
    b = bar(bdata, 'grouped');
    b(1).FaceColor = cCUE; b(1).EdgeColor = 'k';
    b(2).FaceColor = cAUT; b(2).EdgeColor = 'k';
    errorbar(b(1).XEndPoints, cue(:,v), scue(:,v), 'k.', 'LineWidth', 1.2);
    errorbar(b(2).XEndPoints, aut(:,v), saut(:,v), 'k.', 'LineWidth', 1.2);
    set(gca, 'XTick', 1:nG, 'XTickLabel', group_labels, 'FontSize', fontsize_tick);
    ylabel('Post-lesion sequence accuracy', 'FontSize', fontsize_label);
    title(variant_names{v}, 'FontSize', fontsize_title); ylim([0 1.05]);
    if v == 1; legend({'CUE','AUTO'}, 'Location', 'southwest', 'FontSize', 11); legend boxoff; end
end
sgtitle('Cued vs automatic: policy-regularization vs vanilla RL', 'FontSize', fontsize_sgt);
if ~exist('figures_devaluation', 'dir'); mkdir('figures_devaluation'); end
CMP = struct('cue', cue, 'scue', scue, 'aut', aut, 'saut', saut); CMP.labels = group_labels; save('figures_supp/cmp_kevin.mat', 'CMP');   % N25SUPP
saveas(gcf, 'figures_supp/fig_kevin_vanilla_compare.png'); print(gcf, 'figures_supp/fig_kevin_vanilla_compare.svg', '-dsvg', '-painters');   % SVG export
fprintf('\nSaved: figures_devaluation/fig_kevin_vanilla_compare.png\n');
if ~exist('paper_FIGS/Robustness&VanillaRL', 'dir'); mkdir('paper_FIGS/Robustness&VanillaRL'); end
set(gcf,'Units','inches'); fpos_=get(gcf,'Position');
set(gcf,'PaperUnits','inches','PaperPosition',[0 0 fpos_(3) fpos_(4)],'PaperSize',[fpos_(3) fpos_(4)]);
print(gcf, 'figures_supp/fig_kevin_vanilla_compare.pdf', '-dpdf', '-painters');
fprintf('Saved: ../paper_FIGS/Robustness&VanillaRL/fig_kevin_vanilla_compare.pdf\n');
end

% ROBUSTNESS SWEEP over the chosen lesion magnitudes (tau, alpha_Q).

function run_kevin_sweep()
P.n_animals = 25;   % N25SUPP

% (1) DMS tau sweep (chosen 1.05)
dms_taus = [1.0 1.05 1.1 1.2 1.35 1.5];
[cue_dt, scue_dt, aut_dt, saut_dt] = deal(zeros(size(dms_taus)));
for i = 1:numel(dms_taus)
    [cue_dt(i), scue_dt(i), aut_dt(i), saut_dt(i)] = kevin_group_postacc('DMS', struct('tau_mean', dms_taus(i)), P);
    fprintf('[SWEEP DMS  tau=%.2f] CUE=%.2f+/-%.2f AUTO=%.2f+/-%.2f\n', dms_taus(i), cue_dt(i), scue_dt(i), aut_dt(i), saut_dt(i));
end

% (2) DMS alpha_Q divisor sweep (chosen 5)
dms_divs = [1 2 3 5 10];
[cue_da, scue_da, aut_da, saut_da] = deal(zeros(size(dms_divs)));
for i = 1:numel(dms_divs)
    [cue_da(i), scue_da(i), aut_da(i), saut_da(i)] = kevin_group_postacc('DMS', struct('alpha_div', dms_divs(i)), P);
    fprintf('[SWEEP DMS  alpha=0.05/%d] CUE=%.2f+/-%.2f AUTO=%.2f+/-%.2f\n', dms_divs(i), cue_da(i), scue_da(i), aut_da(i), saut_da(i));
end

% (3) DLS tau sweep (chosen 0)
dls_taus = [0 0.1 0.2 0.3 0.5];
[cue_dl, scue_dl, aut_dl, saut_dl] = deal(zeros(size(dls_taus)));
for i = 1:numel(dls_taus)
    [cue_dl(i), scue_dl(i), aut_dl(i), saut_dl(i)] = kevin_group_postacc('DLS', struct('tau_mean', dls_taus(i)), P);
    fprintf('[SWEEP DLS  tau=%.2f] CUE=%.2f+/-%.2f AUTO=%.2f+/-%.2f\n', dls_taus(i), cue_dl(i), scue_dl(i), aut_dl(i), saut_dl(i));
end

% Plot: CUE vs AUTO -- post-lesion accuracy
fontsize_label = 15; fontsize_tick = 13; fontsize_title = 16; fontsize_sgt = 17;
cCUE = [0 0 0.8]; cAUT = [0.8 0 0];

figure('Position', [80 80 1150 360]);

subplot(1,3,1); hold on;
errorbar(dms_taus, cue_dt, scue_dt, '-o', 'Color', cCUE, 'MarkerFaceColor', cCUE, 'LineWidth', 1.8, 'CapSize', 6);
errorbar(dms_taus, aut_dt, saut_dt, '-s', 'Color', cAUT, 'MarkerFaceColor', cAUT, 'LineWidth', 1.8, 'CapSize', 6);
xline(1.05, ':', 'chosen');   % TAU105
xlabel('DMS \tau', 'FontSize', fontsize_label);
ylabel('Post-lesion sequence accuracy', 'FontSize', fontsize_label);
title('DMS \tau sweep', 'FontSize', fontsize_title); ylim([0 1.05]); box off; set(gca, 'FontSize', fontsize_tick);
legend({'CUE', 'AUTO'}, 'Location', 'southwest', 'FontSize', 12); legend boxoff;

subplot(1,3,2); hold on;
errorbar(dms_divs, cue_da, scue_da, '-o', 'Color', cCUE, 'MarkerFaceColor', cCUE, 'LineWidth', 1.8, 'CapSize', 6);
errorbar(dms_divs, aut_da, saut_da, '-s', 'Color', cAUT, 'MarkerFaceColor', cAUT, 'LineWidth', 1.8, 'CapSize', 6);
xline(2, ':', 'chosen');   % NEWPARAMS
xlabel('DMS \alpha_Q divisor  (\alpha_Q = 0.05 / div)', 'FontSize', fontsize_label);
ylabel('Post-lesion sequence accuracy', 'FontSize', fontsize_label);
title('DMS \alpha_Q sweep', 'FontSize', fontsize_title); ylim([0 1.05]); box off; set(gca, 'FontSize', fontsize_tick);

subplot(1,3,3); hold on;
errorbar(dls_taus, cue_dl, scue_dl, '-o', 'Color', cCUE, 'MarkerFaceColor', cCUE, 'LineWidth', 1.8, 'CapSize', 6);
errorbar(dls_taus, aut_dl, saut_dl, '-s', 'Color', cAUT, 'MarkerFaceColor', cAUT, 'LineWidth', 1.8, 'CapSize', 6);
xline(0, ':', 'chosen');
xlabel('DLS \tau', 'FontSize', fontsize_label);
ylabel('Post-lesion sequence accuracy', 'FontSize', fontsize_label);
title('DLS \tau sweep', 'FontSize', fontsize_title); ylim([0 1.05]); box off; set(gca, 'FontSize', fontsize_tick);

sgtitle('Mizes cued-vs-automatic — robustness of the dissociation to lesion magnitudes', 'FontSize', fontsize_sgt);
if ~exist('figures_devaluation', 'dir'); mkdir('figures_devaluation'); end
saveas(gcf, 'figures_supp/fig_kevin_sweep.png'); print(gcf, 'figures_supp/fig_kevin_sweep.svg', '-dsvg', '-painters');   % SVG export
fprintf('\nSaved: figures_devaluation/fig_kevin_sweep.png\n');
if ~exist('paper_FIGS/Robustness&VanillaRL', 'dir'); mkdir('paper_FIGS/Robustness&VanillaRL'); end
set(gcf,'Units','inches'); fpos_=get(gcf,'Position');
set(gcf,'PaperUnits','inches','PaperPosition',[0 0 fpos_(3) fpos_(4)],'PaperSize',[fpos_(3) fpos_(4)]);
print(gcf, 'figures_supp/fig_kevin_sweep.pdf', '-dpdf', '-painters');
fprintf('Saved: ../paper_FIGS/Robustness&VanillaRL/fig_kevin_sweep.pdf\n');
end


% return post-lesion full-sequence
% accurac for CUE and AUTO tasks.
function [cue_m, cue_s, aut_m, aut_s] = kevin_group_postacc(lesion, ov, P)
rng(2205);   % N25SUPP: same random draws at every sweep point / variant
cue = zeros(1, P.n_animals);
aut = zeros(1, P.n_animals);
for a = 1:P.n_animals
    [~, cuepost, ~, ~, ~, seqpostacc] = run_animal(lesion, ov);
    cue(a) = cuepost;   % CUE post-lesion full-sequence accuracy
    aut(a) = seqpostacc;   % AUTO post-lesion full-sequence accuracy
end
cue_m = mean(cue); cue_s = std(cue) / sqrt(P.n_animals);
aut_m = mean(aut); aut_s = std(aut) / sqrt(P.n_animals);
end


function [Q, mu, beta] = train_stage(agent, Q, mu, beta, n_sess, cfg)

for sess = 1:n_sess
    for trial = 1:cfg.trials_per_session
        if isempty(cfg.fixed_seq)
            target = randperm(3);
            target = target(1:cfg.seq_length);
        else
            target = cfg.fixed_seq(1:cfg.seq_length);
        end

        actions = zeros(cfg.seq_length, 1);
        % a_prev_idx = 1;  
        a_prev_idx = target(end) + 1;   % cyclic: prev action to next a 

        for k = 1:cfg.seq_length
            if cfg.cued
                s_t = target(k);
            else
                s_t = 0;
            end

           
            mu_row = renorm(mu(a_prev_idx, :));
            if s_t == 0
                Q_eff = mean(Q, 1);   % uncued: belief-state Q under uniform prior over latent state (as no cues)
            else
                Q_eff = Q(s_t, :);
            end
            d      = beta * Q_eff + agent.lambda * log(mu_row);
            policy = renorm(exp(d - logsumexp(d)));

           
            a_t = fastrandsample(policy);
            actions(k) = a_t;

    
            if strcmp(cfg.reward_mode, 'per_press')
                r = double(a_t == target(k));
            else
                if k == cfg.seq_length
                    r = double(all(actions(:) == target(:)));
                else
                    r = 0;
                end
            end

            % V_soft of next state for Q bootstrap
            if k < cfg.seq_length && s_t ~= 0
                if cfg.cued
                    s_next = target(k + 1);
                else
                    s_next = 0;
                end
                if s_next == 0
                    Q_next = mean(Q, 1);
                else
                    Q_next = Q(s_next, :);
                end
                mu_next = renorm(mu(a_t + 1, :));
                v_soft  = soft_V(Q_next, mu_next, beta, agent.lambda);
            else
                v_soft = 0;
            end

            % Q update --> only on cued stage 
            if s_t ~= 0
                delta = r + agent.gamma * v_soft - Q(s_t, a_t);
                Q(s_t, a_t) = Q(s_t, a_t) + agent.lrate_Q * delta;
            end

          
            mu(a_prev_idx, :) = mu(a_prev_idx, :) + ...
                                agent.lrate_mu * (policy - mu(a_prev_idx, :));
            mu(a_prev_idx, :) = renorm(mu(a_prev_idx, :));

            % Beta grows in cued, decays in uncued 
            if cfg.cued
                beta = min(beta + agent.k, agent.beta_max);
            else
                beta = max(beta + agent.k_uncued, agent.beta_floor);
            end

            a_prev_idx = a_t + 1;
        end
    end
end
end

function [step_acc, seq_acc] = measure_stage(agent, Q, mu, beta, cfg)

n_trials = cfg.trials_per_session;
correct_presses   = 0;
total_presses     = 0;
correct_sequences = 0;

for trial = 1:n_trials
    if isempty(cfg.fixed_seq)
        target = randperm(3);
        target = target(1:cfg.seq_length);
    else
        target = cfg.fixed_seq(1:cfg.seq_length);
    end

    actions = zeros(cfg.seq_length, 1);
    % a_prev_idx = 1;   
    a_prev_idx = target(end) + 1;   % cyclic 

    for k = 1:cfg.seq_length
        if cfg.cued
            s_t = target(k);
        else
            s_t = 0;
        end

        mu_row = renorm(mu(a_prev_idx, :));
        if s_t == 0
            Q_eff = mean(Q, 1);   
        else
            Q_eff = Q(s_t, :);
        end
        d      = beta * Q_eff + agent.lambda * log(mu_row);
        policy = renorm(exp(d - logsumexp(d)));

        a_t = fastrandsample(policy);
        actions(k) = a_t;

        correct_presses = correct_presses + double(a_t == target(k));
        total_presses   = total_presses + 1;

        a_prev_idx = a_t + 1;
    end

    if all(actions(:) == target(:))
        correct_sequences = correct_sequences + 1;
    end
end

step_acc = correct_presses / total_presses;
seq_acc  = correct_sequences / n_trials;
end


% HELPER functions a
function vs = soft_V(Q_row, mu_row, beta, lambda)

mu_safe   = renorm(mu_row);
log_terms = beta * Q_row + lambda * log(mu_safe);
vs        = logsumexp(log_terms) / beta;
end


function lse = logsumexp(x)
m = max(x);
if isinf(m)
    lse = m;
else
    lse = m + log(sum(exp(x - m)));
end
end


function p = renorm(p)
p = max(p, 1e-12);
p = p / sum(p);
end


function s = sig_str(p)
if p < 0.001;     s = '(***)';
elseif p < 0.01;  s = '(**)';
elseif p < 0.05;  s = '(*)';
else;             s = '(n.s.)';
end
end

% Q and default-policy (mu/pi0) heatmap, intact agent on the automatic

function save_qpi0_kevin(Q, mu)
save_qpi0_pair(Q, mu(2:4,:), {'L','C','R'}, {'L','C','R'}, {'L','C','R'}, ...
    {'L','C','R'}, '\pi_0(a | a_{t-1})', 'mizes_qpi0');
end

function save_qpi0_pair(Q, pi0, Qrows, Qcols, Prows, Pcols, Plab, fname)
Qn = Q / max(Q(:));
n = 256; c1 = [0.96 0.98 1.00]; c2 = [0.13 0.32 0.46];
cmautopre = [linspace(c1(1),c2(1),n)' linspace(c1(2),c2(2),n)' linspace(c1(3),c2(3),n)'];
f = figure('Position',[100 100 860 360],'Color','w');
axQ = axes('Position',[0.08 0.18 0.36 0.62]);
draw_hm_blue(axQ, Qn, Qrows, Qcols, 'Q(s,a)  (normalized)', cmautopre);
axP = axes('Position',[0.57 0.18 0.36 0.62]);
draw_hm_blue(axP, pi0, Prows, Pcols, Plab, cmautopre);
colormap(f, cmautopre);
here = fileparts(mfilename('fullpath'));
outdir = fullfile(pwd,'paper_FIGS','Paradigms');   % saved under the folder MATLAB is run from
if ~exist(outdir,'dir'); mkdir(outdir); end
set(f,'Units','inches'); pos = get(f,'Position');
set(f,'PaperUnits','inches','PaperSize',[pos(3) pos(4)],'PaperPosition',[0 0 pos(3) pos(4)]);
print(f, fullfile(outdir,fname), '-dpdf', '-painters');
print(f, fullfile(outdir,fname), '-dpng', '-r200'); print(f, fullfile(outdir,fname), '-dsvg', '-painters');   % SVG export
fprintf('Saved: pautopreer_FIGS/Paradigms/%s.pdf (+ .png)\n', fname);
end

function draw_hm_blue(ax, M, rlab, clab, ttl, cmautopre)
imagesc(ax, M, [0 1]); axis(ax,'image'); colormap(ax, cmautopre);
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
