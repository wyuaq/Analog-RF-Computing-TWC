function c = arc_cohorts()
%ARC_COHORTS Recreate the MNIST calibration and test splits, using 1-based IDs.
% The calibration set for each experiment excludes its evaluation images.
previous = rng;
restore = onCleanup(@()rng(previous));

rng(12,'twister');
c.fig5index = randperm(10000,3000);
c.fig6index = c.fig5index(1:2000);
rng(11,'twister');
candidates = randperm(10000,2000);
available = candidates(~ismember(candidates,c.fig5index));
c.fig5cal = available(1:1000);

% Figs. 7–9 share the same split and ordering.
rng(260903,'twister');
order = randperm(10000);
c.fig7cal = order(1:1000);
c.fig7index = order(1001:4000);
end
