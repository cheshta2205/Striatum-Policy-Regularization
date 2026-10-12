% run_fixed_beta.m
% Fixed-beta control (R2 3e): no beta schedule. Each subfolder betaB holds
% copies of the main simulation code with beta held constant at B for the
% whole run (beta0 = B, k = 0, k_uncued = 0); everything else identical to
% the final parameters. Runs the 4 main simulations (n = 25); logs and
% figures (PNG/SVG) are written inside betaB/.
%
%   cd 3_fixed_beta; run_fixed_beta(3)
% The beta-schedule reference uses the main runs (1_main_simulations). Each run
% also saves per-animal results (res_*.mat) for make_fixed_beta_summary.m.

function run_fixed_beta(B)
here = fileparts(mfilename('fullpath'));
if ischar(B); d = fullfile(here, B); else; d = fullfile(here, sprintf('beta%d', B)); end
cd(d); addpath(fullfile(d, 'code'));
diary('log_fixed_beta.txt');
if ischar(B); fprintf('=== BETA SCHEDULE (final params) ===\n');
else; fprintf('=== FIXED BETA = %g (k = 0, k_uncued = 0), final params ===\n', B); end
sim_yin_devaluation('main');   close all;
sim_castane_reversal('main');  close all;
sim_turner_sequencing('main'); close all;
sim_kevin_sequencing('main');  close all;
diary off;
end
