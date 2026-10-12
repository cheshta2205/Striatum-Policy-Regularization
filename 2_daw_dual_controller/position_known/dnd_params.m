% dnd_params.m
% Parameters of the Daw, Niv & Dayan (2005) dual-controller model, same as
% reported in their Supplementary Methods ("Noise model, priors, and parameters").
%
%   beta      softmax inverse temperature                     5
%   nu        tree-search step penalty (computational noise)  0.005
%   gf        exponential forgetting factor toward priors     0.98
%   dir0      tree prior over transitions: symmetric Dirichlet 1.0
%   R0        prior over reward probability: Beta             (0.1, 0.1)
%   dev       reward distribution of a devalued outcome       Beta(1, 15)
% Cache priors are matched to the tree (computed in dnd_init.m).

function P = dnd_params(ov)
if nargin < 1; ov = struct(); end
P.beta = 5;
P.nu   = 0.005;
P.gf   = 0.98;
P.dir0 = 1.0;
P.R0   = [0.1 0.1];
P.dev  = [1 15];
P.tree_tol   = 1e-9;     % convergence of the tree-search iteration
P.tree_maxit = 200;
f = fieldnames(ov);
for i = 1:numel(f); P.(f{i}) = ov.(f{i}); end
end
