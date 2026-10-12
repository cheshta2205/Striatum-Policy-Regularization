% dnd_yin.m
% Yin et al. (2004) outcome devaluation with the Daw et al. (2005) model.
% Task representation = Daw et al. Fig 1a (S = state, A = action). 
%in Yin et al. (2004) the outcome is 20% sucrose solution delivered
% into the magazine. 

%   S0 (before pressing):      press lever (A1)    -> S1 (sucrose delivered to magazine)
%                              enter magazine (A2) -> S2 (no reward, terminal r = 0)
%   S1 (suc delivered/post press state):       enter magazine (A2) -> S3 (consume sucrose, terminal, r = 1)
%                              press lever (A1)    -> S2 (no reward, terminal)

% Code indices (MATLAB, 1-based): S0 = 1, S1 = 2, S2 = 3, S3 = 4. 

% Protocol from sim_yin_devaluation.m: pre-training lesions, 40 x 300 training
% trials, extinction test (learning off, 150 trials). Devaluation as in Daw
% Supp. Methods: the devalued outcome's reward distribution becomes Beta(1,15)
% in the tree (propagates immediately) and in the cache's terminal state only
% (cached values of other states unchanged absent further learning).
% Measure: lever-press probability at S0 at test, % of training press rate.

function R = dnd_yin(ov, n_animals)
if nargin < 1; ov = struct(); end
if nargin < 2; n_animals = 25; end
P = dnd_params(ov);
n_sess = 40; n_trials = 300; n_test = 150;

R.groups = {'DLS', 'DMS', 'no_lesion'}; R.labels = {'DLS', 'DMS', 'Sham'};
nG = 3;
R.pct_val = zeros(nG, n_animals); R.pct_dev = zeros(nG, n_animals);
R.tree_press_sess = zeros(nG, n_animals, n_sess);   % arbitration time course (S0, press)

for g = 1:nG
    ag = dnd_agent(R.groups{g});
    for an = 1:n_animals
        [L, pr_tr, tps] = train(ag, P, n_sess, n_trials);
        R.tree_press_sess(g, an, :) = tps;
        pr_val = test(L, ag, P, n_test, false);
        [L2, pr_tr2] = train(ag, P, n_sess, n_trials);
        pr_dev = test(L2, ag, P, n_test, true);
        R.pct_val(g, an) = 100 * pr_val / max(pr_tr,  eps);
        R.pct_dev(g, an) = 100 * pr_dev / max(pr_tr2, eps);
    end
end
end


function mdp = yin_mdp()
mdp.nS = 4; mdp.A = 2; mdp.term = [0 0 1 1];   % S0, S1, S2 (no reward), S3 (food)
end

function sn = step(s, a)
if s == 1; sn = 2 * (a == 1) + 3 * (a == 2);     % press -> S1, magazine -> S2
else;      sn = 3 * (a == 1) + 4 * (a == 2);     % press -> S2, magazine -> S3
end
end

function [L, press_rate, tree_press_sess] = train(ag, P, n_sess, n_trials)
L = dnd_init(yin_mdp(), P);
n_press = 0; n_tot = 0;
tree_press_sess = zeros(1, n_sess);
for sess = 1:n_sess
    for t = 1:n_trials
        s = 1;
        while true
            [q, ~] = dnd_values(L, ag, s, []);
            if s == 1
                tree_press_sess(sess) = tree_press_sess(sess) + ...
                    (ag.use_tree && (~ag.use_cache || L.Tv(1, 1) < cache_var(L, 1, 1))) / n_trials;
            end
            a = dnd_choose(q, P.beta);
            if s == 1; n_press = n_press + (a == 1); n_tot = n_tot + 1; end
            sn = step(s, a);
            r = double(sn == 4);
            L = dnd_learn(L, P, s, a, sn, r);
            if L.mdp.term(sn); break; end
            s = sn;
        end
    end
end
press_rate = n_press / n_tot;
end

function press_rate = test(L, ag, P, n_test, devalue)
if devalue
    L.R(4, :) = P.dev;                    % tree: devalued outcome
    [L.Tm, L.Tv] = dnd_tree(L, P, L.Tm, L.Tv);
    L.TA(4) = P.dev(1); L.TB(4) = P.dev(2);   % cache: terminal value only
end
n_press = 0;
for t = 1:n_test                          % extinction, learning off: choice at S0
    q = dnd_values(L, ag, 1, []);
    n_press = n_press + (dnd_choose(q, P.beta) == 1);
end
press_rate = n_press / n_test;
end

function v = cache_var(L, s, a)
al = L.CA(s, a); be = L.CB(s, a);
v = al * be / ((al + be)^2 * (al + be + 1));
end
