% dnd_mizes_stage.m
% Mizes et al. (2023) cued vs automatic sequences with the Daw et al. (2005)
% model, STAGE-STATE version: as in Daw's own MDP, the state is where the
% animal is in the trial, i.e. its position (presses left) plus the cue when
% one is shown.
%
% MDP: nonterminal state (r, c) = r presses left (1..3), cue c (1..3),
% index (r-1)*3 + c; 10 = reward (terminal, r = 1), 11 = no reward (terminal,
% r = 0). A wrong press ends the trial (-> 11); a correct press -> the next
% position (r-1, next cue), or reward after the last press. The last press of
% every stage is the same state (r = 1, c), so the Stage 1 rule carries over.
% Uncued (AUTO, fixed 2-1-3): the state is the position alone; since the
% sequence is fixed, position r always comes with the same cue, so the uncued
% state is the cued state (r, target) of the fixed-sequence phase (cued learning
% carries over). Both controllers see these states and learn in every phase.
% Protocol as in dnd_mizes.m / sim_kevin_sequencing.m: Stage 1 (1-cue), Stage 2
% (random 2-cue), Branch A random 3-cue (CUE), Branch B fixed 2-1-3 cued then
% uncued (AUTO); post-training lesion applied at readout.

function R = dnd_mizes_stage(ov, n_animals)
if nargin < 1; ov = struct(); end
if nargin < 2; n_animals = 25; end
P = dnd_params(ov);
mdp.nS = 11; mdp.A = 3; mdp.term = [zeros(1, 9) 1 1];

R.groups = {'DLS', 'DMS'}; R.labels = {'DLS', 'DMS'};
[R.cue_pre, R.cue_post, R.aut_pre, R.aut_post] = deal(zeros(2, n_animals));
for g = 1:2
    for an = 1:n_animals
        ag = dnd_agent('no_lesion'); agl = dnd_agent(R.groups{g});
        L = dnd_init(mdp, P);
        L = train(L, ag, P, 20, cfg(1, [], true, 300));
        L = train(L, ag, P, 20, cfg(2, [], true, 100));
        c3a = cfg(3, [], true, 100);
        LA = train(L, ag, P, 30, c3a);
        R.cue_pre(g, an)  = measure(LA, ag,  P, c3a);
        R.cue_post(g, an) = measure(LA, agl, P, c3a);
        LB = train(L,  ag, P, 500, cfg(3, [2 1 3], true,  100));
        c4b = cfg(3, [2 1 3], false, 100);
        LB = train(LB, ag, P, 30, c4b);
        R.aut_pre(g, an)  = measure(LB, ag,  P, c4b);
        R.aut_post(g, an) = measure(LB, agl, P, c4b);
    end
end
end

function c = cfg(len, fixed, cued, tps)
c = struct('seq_length', len, 'fixed_seq', fixed, 'cued', cued, 'trials_per_session', tps);
end

function target = get_target(c)
if isempty(c.fixed_seq); target = randperm(3); target = target(1:c.seq_length);
else; target = c.fixed_seq(1:c.seq_length); end
end

% state for position k of a length-n sequence: (presses left, cue); uncued
% trials only occur with the fixed sequence, where position k <-> cue target(k)
function s = sidx(k, n, target)
s = (n - k) * 3 + target(k);
end

function L = train(L, ag, P, n_sess, c)
n = c.seq_length;
for sess = 1:n_sess
    for trial = 1:c.trials_per_session
        target = get_target(c);
        for k = 1:n
            s = sidx(k, n, target);
            a = dnd_choose(dnd_values(L, ag, s, []), P.beta);
            if a ~= target(k); sn = 11; elseif k == n; sn = 10; else; sn = sidx(k + 1, n, target); end
            L = dnd_learn(L, P, s, a, sn, double(sn == 10));
            if a ~= target(k); break; end                 % mistake ends the trial
        end
    end
end
end

function acc = measure(L, ag, P, c)
n = c.seq_length; n_ok = 0;
for trial = 1:c.trials_per_session
    target = get_target(c); ok = true;
    for k = 1:n
        if dnd_choose(dnd_values(L, ag, sidx(k, n, target), []), P.beta) ~= target(k); ok = false; break; end
    end
    n_ok = n_ok + ok;
end
acc = n_ok / c.trials_per_session;
end
