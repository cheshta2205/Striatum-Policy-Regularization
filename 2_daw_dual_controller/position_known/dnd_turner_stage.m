% dnd_turner_stage.m
% Turner et al. (2022) 5-step sequence task with the Daw et al. (2005) model,
% STAGE-STATE version: as in Daw's own MDP (S0 -press-> S1 ...), the state is
% the animal's position in the trial, which follows from its own actions and
% does not need a cue.
%
% MDP: position states 1..5 (k = "done with pokes 1..k-1"), 6 = reward
% (terminal, r = 1), 7 = error (terminal, r = 0). At position k: correct poke
% (a == k) -> position k+1 (or reward after poke 5); wrong poke -> error.
% The correct sequence is always 1-2-3-4-5, so the cue at position k is always
% port k: cued and uncued trials share the same states (cued learning carries
% over). Both controllers see these states and learn in every phase.
% Protocol as in dnd_turner.m / sim_turner_sequencing.m: pre-training lesions;
% Phase 1 cued (50 x 100), Phase 2 uncued lenient (200; retry after a wrong
% poke), Phase 3 uncued punished (15 x 200; a wrong poke ends the trial).
% Returns R.lastblock (correct sequences in the last 3-session block) and
% R.blocks (correct sequences per 3-session block of Phase 3).

function R = dnd_turner_stage(ov, n_animals)
if nargin < 1; ov = struct(); end
if nargin < 2; n_animals = 25; end
P = dnd_params(ov);
mdp.nS = 7; mdp.A = 5; mdp.term = [0 0 0 0 0 1 1];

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
                [L, ft] = lenient_trial(L, ag, P); n_first = n_first + ft;
            end
        end
        R.p1_first_try(g, an) = n_first / 100;
        for trial = 1:200                                 % Phase 2, uncued lenient
            L = lenient_trial(L, ag, P);                  % same states: position k
        end
        per = zeros(15, 1);                               % Phase 3, uncued punished
        for sess = 1:15
            for trial = 1:200
                ok = true;
                for k = 1:5
                    a = dnd_choose(dnd_values(L, ag, k, []), P.beta);
                    if a ~= k; sn = 7; elseif k == 5; sn = 6; else; sn = k + 1; end
                    L = dnd_learn(L, P, k, a, sn, double(sn == 6));
                    if a ~= k; ok = false; break; end     % mistake ends the trial
                end
                per(sess) = per(sess) + ok;
            end
        end
        R.lastblock(g, an) = sum(per(13:15));
        R.blocks(g, :, an) = sum(reshape(per, 3, 5), 1);
    end
end
end


% one trial in which a wrong poke is followed by a retry at the same position
% (cued Phase 1 and uncued lenient Phase 2)
function [L, first_try_all] = lenient_trial(L, ag, P)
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
