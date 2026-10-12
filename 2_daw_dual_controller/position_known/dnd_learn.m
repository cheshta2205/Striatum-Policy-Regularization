% dnd_learn.m
% One timestep of learning in the Daw et al. (2005) model (both controllers
% learn; lesions only remove a controller from action selection).
%   s, a : nonterminal state and action taken
%   sn   : successor state; r : reward (0/1, only nonzero at terminal states)
%
% 1) Forgetting: all parameters decay toward their priors
%    with factor gf at each timestep 
% 2) Tree: count the transition (Dirichlet) and the reward at sn (Beta; for a
%    nonterminal sn, "conditioning on the absence of reward each time the state
%    is visited").
% 3) Cache: Bayesian Q-learning (Dearden et al. 1998) with beta posteriors.
%    Terminal sn: Beta(a + r, b + 1 - r). Then (s,a) is updated with the
%    mixture update (Eq 2), moment-matched to a beta (Eqs 3-4), using the
%    successor value distribution: terminal -> Q(sn), nonterminal -> Q(sn, a*)
%    for the action a* with the highest mean.
% 4) Tree values recomputed by iterating Eqs 5-6 (warm-started).

function L = dnd_learn(L, P, s, a, sn, r)
g = P.gf;
L.C  = g * L.C  + (1 - g) * L.C0;
L.R  = g * L.R  + (1 - g) * L.R0;
L.CA = g * L.CA + (1 - g) * L.CA0;  L.CB = g * L.CB + (1 - g) * L.CB0;
L.TA = g * L.TA + (1 - g) * L.TA0;  L.TB = g * L.TB + (1 - g) * L.TB0;

term = L.mdp.term;

% tree learning - model based - dms
L.C(s, a, sn) = L.C(s, a, sn) + 1;
L.R(sn, :) = L.R(sn, :) + [r, 1 - r];

% cache learning - DLS 
if term(sn)
    L.TA(sn) = L.TA(sn) + r;  L.TB(sn) = L.TB(sn) + 1 - r;
    [q1, q2] = beta_moments(L.TA(sn), L.TB(sn));
else
    mn = L.CA(sn, :) ./ (L.CA(sn, :) + L.CB(sn, :));
    [~, ab] = max(mn);
    [q1, q2] = beta_moments(L.CA(sn, ab), L.CB(sn, ab));
end
al = L.CA(s, a); n = L.CA(s, a) + L.CB(s, a);
mu  = (al + q1) / (n + 1);                                                    % Eq 3
var = (al^2 + al + q2 + (2 * al + 1) * q1) / ((n + 2) * (n + 1)) - mu^2;      % Eq 4
var = min(max(var, 1e-12), max(mu * (1 - mu) - 1e-12, 1e-12));
nn = max(mu * (1 - mu) / var - 1, 1e-6);
L.CA(s, a) = mu * nn;  L.CB(s, a) = (1 - mu) * nn;

% tree search
[L.Tm, L.Tv] = dnd_tree(L, P, L.Tm, L.Tv);
end

function [m1, m2] = beta_moments(a, b)
m1 = a / (a + b);
m2 = a * b / ((a + b)^2 * (a + b + 1)) + m1^2;
end
