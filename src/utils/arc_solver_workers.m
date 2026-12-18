function n = arc_solver_workers()
%ARC_SOLVER_WORKERS Run independent designs in separate CVX processes.
% A zero worker limit runs parfor locally.
n = 0;
if exist('gcp','file') && license('test','Distrib_Computing_Toolbox')
    pool = gcp('nocreate');
    if isa(pool,'parallel.ProcessPool'), n = pool.NumWorkers; end
end
end
