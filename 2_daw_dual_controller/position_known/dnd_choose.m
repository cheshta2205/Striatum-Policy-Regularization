% dnd_choose.m
% Softmax over the winning value estimates: P(a) proportional to exp(beta Q(s,a)).

function a = dnd_choose(q, beta)
x = beta * q;
p = exp(x - max(x));
p = p / sum(p);
a = fastrandsample(p);
end
