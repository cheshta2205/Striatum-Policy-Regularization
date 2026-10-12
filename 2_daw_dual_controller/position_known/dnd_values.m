% dnd_values.m
%  (Daw et al. 2005, Methods): for each action, the winning value is
% the mean of the controller whose distribution has the smaller variance.
%   s > 0      : observed state s
%   s == 0     : latent state (uncued) -> uniform belief over the states in
%                bel (the same belief-state treatment as the policy-
%                regularization model); each controller's value distribution
%                is the mixture over those states (mixture mean and variance).
% ag.use_tree / ag.use_cache implement lesions (remove a controller).

function [q, frac_tree] = dnd_values(L, ag, s, bel)
if s > 0
    tm = L.Tm(s, :); tv = L.Tv(s, :);
    [cm, cv] = cache_mv(L.CA(s, :), L.CB(s, :));
else
    tmS = L.Tm(bel, :); tvS = L.Tv(bel, :);
    [cmS, cvS] = cache_mv(L.CA(bel, :), L.CB(bel, :));
    tm = mean(tmS, 1); tv = mean(tvS + tmS.^2, 1) - tm.^2;
    cm = mean(cmS, 1); cv = mean(cvS + cmS.^2, 1) - cm.^2;
end

%pick the controller w less variance/more reliability
if ag.use_tree && ag.use_cache
    pick = tv < cv;
    q = cm; q(pick) = tm(pick);
    frac_tree = mean(pick);
elseif ag.use_tree %if only tree available pick that 
    q = tm; frac_tree = 1;
else %if only cache available pick that 
    q = cm; frac_tree = 0;
end
end

function [m, v] = cache_mv(a, b)
m = a ./ (a + b);
v = a .* b ./ ((a + b).^2 .* (a + b + 1));
end
