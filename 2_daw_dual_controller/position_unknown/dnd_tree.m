% dnd_tree.m
% Tree-search (model-based, DMS/PFC) value distributions, Daw et al. 2005
% Supplementary Methods, Eqs 5-6. Each Q(s,a) is summarized by its mean and
% variance (beta-distribution moments). Transition counts C(s,a,:) define a
% Dirichlet; reward counts R(s,:) define Beta(R(s,1), R(s,2)).
%
%   0-step:  Q(s,a) ~ R(s)                         (all states)
%   k-step:  mu  = sum_i <t_i><q_i>                                     (Eq 5)
%            var = sum_{i~=j}<t_i t_j><q_i><q_j> + sum_i <t_i^2><q_i^2> - mu^2   (Eq 6)
%                  + nu * P(successor nonterminal)        (computational noise)
%   q_i: moments of the successor's value -- R(s_i) if terminal, else
%        Q(s_i, a*) for its apparently best action a* (highest mean).
% Iterated to convergence (warm-started from m0, v0 if given).

function [m, v] = dnd_tree(L, P, m0, v0)
term = L.mdp.term(:);
nS = numel(term); A = L.mdp.A;
NT = find(~term);

a = L.R(:, 1); b = L.R(:, 2);
mR = a ./ (a + b);
vR = a .* b ./ ((a + b).^2 .* (a + b + 1));
m2R = vR + mR.^2;

if nargin < 3 || isempty(m0)
    m = repmat(mR, 1, A); v = repmat(vR, 1, A);
else
    m = m0; v = v0;
end

Cr = reshape(L.C(NT, :, :), numel(NT) * A, nS);   % rows = (s,a) pairs over NT
c0 = sum(Cr, 2);
Et = Cr ./ c0;
den = c0 .* (c0 + 1);
pNT = Et * double(~term);                          % P(successor nonterminal)
Cr2 = Cr .^ 2;
CrC = Cr .* (Cr + 1);

for it = 1:P.tree_maxit
    q1 = mR; q2 = m2R;
    [best, ib] = max(m(NT, :), [], 2);
    q1(NT) = best;
    q2(NT) = v(sub2ind([nS A], NT, ib)) + best.^2;

    mu  = Et * q1;
    off = ((Cr * q1).^2 - Cr2 * (q1.^2)) ./ den;   % sum_{i~=j} <t_i t_j> q_i q_j
    dg  = (CrC * q2) ./ den;                        % sum_i <t_i^2> <q_i^2>
    var = off + dg - mu.^2 + P.nu * pNT;
    var = min(max(var, 1e-12), max(mu .* (1 - mu) - 1e-12, 1e-12));

    mnew = m; vnew = v;
    mnew(NT, :) = reshape(mu,  numel(NT), A);
    vnew(NT, :) = reshape(var, numel(NT), A);
    dmax = max(abs(mnew(:) - m(:))) + max(abs(vnew(:) - v(:)));
    m = mnew; v = vnew;
    if dmax < P.tree_tol; break; end
end
end
