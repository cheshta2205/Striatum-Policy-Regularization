% dnd_turner.m
% Turner et al. (2022) 5-step sequence task with the Daw et al. (2005) model.

% MDP: cue states 1..5 (nonterminal), 6 = reward (terminal, r = 1),
% 7 = error (terminal, r = 0). At cue k: correct poke (a == k) -> cue k+1
% (or reward after step 5); wrong poke -> error, then the agent retries at the
% same cue (as in sim_turner_sequencing.m, where a wrong poke bootstraps 0).
% Protocol from sim_turner_sequencing.m: pre-training lesions; Phase 1 cued
% (50 x 100), Phase 2 uncued lenient (200), Phase 3 uncued punished (15 x 200).
% Uncued: the cue state is latent -> uniform belief over cue states 1..5 (same
% treatment as the policy-regularization model); values are not updated.
% Returns R.lastblock (correct sequences in the last 3-session block) and
% R.blocks (correct sequences per 3-session block of Phase 3).

function R = dnd_turner(ov, n_animals)
if nargin < 1; ov = struct(); end
if nargin < 2; n_animals = 25; end
P = dnd_params(ov);
mdp.nS = 7; mdp.A = 5; mdp.term = [0 0 0 0 0 1 1];
bel = 1:5;

R.groups = {'DLS', 'DMS', 'no_lesion'}; R.labels = {'DLS', 'DMS', 'Sham'};
R.lastblock = zeros(3, n_animals); R.p1_first_try = zeros(3, n_animals);
R.blocks = zeros(3, 5, n_animals);
for g = 1:3
    ag = dnd_agent(R.groups{g});
    for an = 1:n_animals
        L = dnd_init(mdp, P);
        for sess = 1:50                                   % Phase 1, cued
            n_first = 0;
            for trial = 1:100
                [L, ft] = cued_trial(L, ag, P); n_first = n_first + ft;
            end
        end
        R.p1_first_try(g, an) = n_first / 100;
        for trial = 1:200                                 % Phase 2, uncued lenient
            for k = 1:5
                ok = false; n = 0;
                while ~ok && n < 100
                    n = n + 1;
                    ok = (dnd_choose(dnd_values(L, ag, 0, bel), P.beta) == k);
                end
            end
        end
        per = zeros(15, 1);                               % Phase 3, uncued punished, end the trial if mistake
        for sess = 1:15
            for trial = 1:200
                ok = true;
                for k = 1:5
                    if dnd_choose(dnd_values(L, ag, 0, bel), P.beta) ~= k; ok = false; break; end
                end
                per(sess) = per(sess) + ok;
            end
        end
        R.lastblock(g, an) = sum(per(13:15));
        R.blocks(g, :, an) = sum(reshape(per, 3, 5), 1);
    end
end
end


function [L, first_try_all] = cued_trial(L, ag, P)
first_try_all = true;
for k = 1:5
    ok = false; n = 0;
    while ~ok && n < 100
        n = n + 1;
        a = dnd_choose(dnd_values(L, ag, k, []), P.beta);
        ok = (a == k);
        if ok && k == 5; sn = 6; elseif ok; sn = k + 1; else; sn = 7; end
        L = dnd_learn(L, P, k, a, sn, double(sn == 6));
    end
    if n > 1; first_try_all = false; end
end
end
