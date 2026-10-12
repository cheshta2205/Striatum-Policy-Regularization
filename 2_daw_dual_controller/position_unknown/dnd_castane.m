% dnd_castane.m
% Castañé et al. (2010) serial spatial reversal with the Daw et al. (2005) model.
% Task representation follows Daw et al. Fig 1a (lever -> food delivered ->
% magazine -> food obtained):
%   S0 (levers available):  correct lever (A1 or A2, depending on phase) -> S1 (food delivered)
%                           other lever or magazine (A3)                  -> S2 (no reward, terminal)
%   S1 (food delivered):    magazine (A3) -> S3 (food obtained, terminal, r = 1)
%                           either lever (A1/A2) -> S2
% Actions: A1 = left lever, A2 = right lever, A3 = magazine (no lever press).

% Protocol from sim_castane_reversal.m (compare/main parameters): intact
% training to criterion, post-training lesion, retention, 3 serial reversals
% each followed by a 1-session retention check. Errors scored with the
% Castañé et al. (2010) criterion, as for the policy-regularization model:
% errors = presses on the wrong lever at S0; sessions classified by a two-tailed
% binomial test (perseverative / learning / accurate).
% Returns per-reversal mean perseverative (R.persev) and learning (R.learn)
% errors, groups {'DLS','DMS','no_lesion'}.

function R = dnd_castane(ov, n_animals)
if nargin < 1; ov = struct(); end
if nargin < 2; n_animals = 25; end
P = dnd_params(ov);
T.n_train_sess = 50; T.n_trials = 70; T.block = 10; T.crit = 9;
T.max_rev_sess = 50; T.max_ret_sess = 5; T.max_between = 1; T.n_rev = 3;

R.groups = {'DLS', 'DMS', 'no_lesion'}; R.labels = {'DLS', 'DMS', 'Sham'};
R.persev = zeros(3, n_animals); R.learn = zeros(3, n_animals);
mdp.nS = 4; mdp.A = 3; mdp.term = [0 0 1 1];

for an = 1:n_animals
    L0 = dnd_init(mdp, P);
    [~, ~, L0] = run_to_criterion(L0, dnd_agent('no_lesion'), P, T, 1, T.n_train_sess);
    for g = 1:3
        ag = dnd_agent(R.groups{g});                 % surgery
        [~, ~, L] = run_to_criterion(L0, ag, P, T, 1, T.max_ret_sess);
        rc = 1; pr = zeros(1, T.n_rev); lr = zeros(1, T.n_rev);
        for rev = 1:T.n_rev
            rc = 3 - rc;
            [pr(rev), lr(rev), L] = run_to_criterion(L, ag, P, T, rc, T.max_rev_sess);
            [~, ~, L] = run_to_criterion(L, ag, P, T, rc, T.max_between);
        end
        R.persev(g, an) = mean(pr); R.learn(g, an) = mean(lr);
    end
end
end


function [persev, learn, L] = run_to_criterion(L, ag, P, T, correct, max_sess)
persev = 0; learn = 0; old = 3 - correct;
for sess = 1:max_sess
    n_old = 0; n_tr = 0; crit_met = false;
    for blk = 1:floor(T.n_trials / T.block)
        n_corr = 0;
        for t = 1:T.block
            s = 1;
            while true
                q = dnd_values(L, ag, s, []);
                a = dnd_choose(q, P.beta);
                if s == 1
                    n_tr = n_tr + 1;
                    n_old = n_old + (a == old);
                    n_corr = n_corr + (a == correct);
                    if a == correct; sn = 2; else; sn = 3; end
                else
                    if a == 3; sn = 4; else; sn = 3; end
                end
                r = double(sn == 4);
                L = dnd_learn(L, P, s, a, sn, r);
                if L.mdp.term(sn); break; end
                s = sn;
            end
        end
        if n_corr >= T.crit; crit_met = true; break; end
    end
    % Castañé et al. 2010 error classification (binomial test vs chance)
    if n_tr > 0
        if 2 * (1 - binocdf(n_old - 1, n_tr, 0.5)) < 0.05
            persev = persev + n_old;
        elseif 2 * binocdf(n_old, n_tr, 0.5) >= 0.05
            learn = learn + n_old;
        end
    end
    if crit_met; break; end
end
end
