% dnd_mizes.m
% Mizes et al. (2023) cued vs automatic sequences with the Daw et al. (2005) model.
% MDP: cue states 1..3 (nonterminal), 4 = reward (terminal, r = 1),
% 5 = no reward (terminal, r = 0). Single-press stages: cue -> reward if correct
% else no reward. Sequence stages: cue k -> cue k+1 regardless of correctness;
% after the last press -> reward only if the whole sequence was correct
% (same contingencies as sim_kevin_sequencing.m).
% Protocol from sim_kevin_sequencing.m: Stage 1 (1-cue), Stage 2 (random 2-cue),
% Branch A random 3-cue (CUE), Branch B fixed 2-1-3 cued then uncued (AUTO);
% post-training lesion applied at readout. Uncued: uniform belief over cue
% states 1..3, values not updated (as the policy-regularization model).

function R = dnd_mizes(ov, n_animals)
if nargin < 1; ov = struct(); end
if nargin < 2; n_animals = 25; end
P = dnd_params(ov);
mdp.nS = 5; mdp.A = 3; mdp.term = [0 0 0 1 1];

R.groups = {'DLS', 'DMS'}; R.labels = {'DLS', 'DMS'};
[R.cue_pre, R.cue_post, R.aut_pre, R.aut_post] = deal(zeros(2, n_animals));
for g = 1:2
    for an = 1:n_animals
        ag = dnd_agent('no_lesion'); agl = dnd_agent(R.groups{g});
        L = dnd_init(mdp, P);
        L = train(L, ag, P, 20, cfg(1, [], 'per_press', true, 300));
        L = train(L, ag, P, 20, cfg(2, [], 'sequence_end', true, 100));
        c3a = cfg(3, [], 'sequence_end', true, 100);
        LA = train(L, ag, P, 30, c3a);
        R.cue_pre(g, an)  = measure(LA, ag,  P, c3a);
        R.cue_post(g, an) = measure(LA, agl, P, c3a);
        LB = train(L,  ag, P, 500, cfg(3, [2 1 3], 'sequence_end', true,  100));
        c4b = cfg(3, [2 1 3], 'sequence_end', false, 100);
        LB = train(LB, ag, P, 30, c4b);
        R.aut_pre(g, an)  = measure(LB, ag,  P, c4b);
        R.aut_post(g, an) = measure(LB, agl, P, c4b);
    end
end
end


function c = cfg(len, fixed, mode, cued, tps)
c = struct('seq_length', len, 'fixed_seq', fixed, 'reward_mode', mode, 'cued', cued, 'trials_per_session', tps);
end

function target = get_target(c)
if isempty(c.fixed_seq); target = randperm(3); target = target(1:c.seq_length);
else; target = c.fixed_seq(1:c.seq_length); end
end

function L = train(L, ag, P, n_sess, c)
for sess = 1:n_sess
    for trial = 1:c.trials_per_session
        target = get_target(c); acts = zeros(1, c.seq_length);
        for k = 1:c.seq_length
            if c.cued; s = target(k); q = dnd_values(L, ag, s, []);
            else;      s = 0;         q = dnd_values(L, ag, 0, 1:3); end
            a = dnd_choose(q, P.beta); acts(k) = a;
            if ~c.cued; continue; end                 % no learning when uncued
            if strcmp(c.reward_mode, 'per_press')
                sn = 4 * (a == target(k)) + 5 * (a ~= target(k));
            elseif k < c.seq_length
                sn = target(k + 1);
            else
                sn = 4 * all(acts == target) + 5 * ~all(acts == target);
            end
            L = dnd_learn(L, P, s, a, sn, double(sn == 4));
        end
    end
end
end

function acc = measure(L, ag, P, c)
n_ok = 0;
for trial = 1:c.trials_per_session
    target = get_target(c); acts = zeros(1, c.seq_length);
    for k = 1:c.seq_length
        if c.cued; q = dnd_values(L, ag, target(k), []); else; q = dnd_values(L, ag, 0, 1:3); end
        acts(k) = dnd_choose(q, P.beta);
    end
    n_ok = n_ok + all(acts == target);
end
acc = n_ok / c.trials_per_session;
end
