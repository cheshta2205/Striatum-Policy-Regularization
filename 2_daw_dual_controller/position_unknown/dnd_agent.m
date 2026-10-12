% dnd_agent.m
% Lesion rule (Daw et al. 2005): a lesion removes that controller, so the
% other one alone determines behavior.
%   DLS lesion -> no cache (model-free) controller
%   DMS lesion -> no tree-search (model-based) controller

function ag = dnd_agent(lesion)
ag.lesion = lesion;
ag.use_tree  = ~strcmp(lesion, 'DMS');
ag.use_cache = ~strcmp(lesion, 'DLS');
end
