% dnd_init.m
% Learner state for the Daw et al. (2005) model on an MDP with known states
% and terminal/nonterminal status (their assumption). mdp fields:
%   nS (number of states), A (actions per nonterminal state),
%   term (1 x nS logical; reward is delivered only at terminal states).
%
% Tree (DMS): Dirichlet counts C(s,a,s') (prior 1) and reward Beta counts R(s,:)
%             (prior Beta(0.1,0.1)).
% Cache (DLS): Beta(CA,CB) for each nonterminal (s,a) and Beta(TA,TB) for each
%              terminal state. Priors "matched": terminal Beta(0.1,0.1);
%              nonterminal = the beta implied by tree search on the tree prior.

function L = dnd_init(mdp, P)
nS = mdp.nS; A = mdp.A; term = logical(mdp.term(:));
L.mdp = mdp; L.mdp.term = term;

L.C0 = zeros(nS, A, nS);
L.C0(~term, :, :) = P.dir0;
L.R0 = repmat(P.R0, nS, 1);
L.C = L.C0; L.R = L.R0;

[L.Tm, L.Tv] = dnd_tree(L, P);

% cache priors
L.TA0 = P.R0(1) * ones(nS, 1); L.TB0 = P.R0(2) * ones(nS, 1);
[L.CA0, L.CB0] = moments_to_beta(L.Tm, L.Tv);
L.CA0(term, :) = NaN; L.CB0(term, :) = NaN;
L.TA = L.TA0; L.TB = L.TB0; L.CA = L.CA0; L.CB = L.CB0;
end

function [a, b] = moments_to_beta(m, v)
n = m .* (1 - m) ./ v - 1;
n = max(n, 1e-6);
a = m .* n; b = (1 - m) .* n;
end
