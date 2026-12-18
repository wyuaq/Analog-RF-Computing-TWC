function [f_opt, beta_opt, info] = solve_layer_mm_sca_reduced(H, p)
%SOLVE_LAYER_MM_SCA_REDUCED Apply Algorithm 1 in the channel subspace.
%   [f_opt,beta_opt,info] = solve_layer_mm_sca_reduced(H,p) uses CVX to
%   solve each P2-SCA subproblem (27) in r = rank(H) complex coordinates.
%   H = [h_1,...,h_K] is N_t-by-K. Hred(:,k) is tilde h_k in (30).
%   Both solvers return the full f_opt (N_t-by-1) and beta_opt (K-by-1).
%   See solve_layer_mm_sca_full for the common input fields and units.
%
%   The layer index ell is implicit. The code stores the common constants
%   kappa and c in K-vectors p.kappa_k and p.c_k. The latter is the cost
%   in joules from (20). In P2, chi(k) abbreviates c*u_k^2, and Eue
%   denotes the sum of waveform energies across clients in (23).
%   Fig. 4(a) plots info.objHist, the sequence of P2 values F(U*b).

[Nt, K] = size(H);

% Fig. 4(b) times accepted updates only. info.runtime also includes setup.
tStart = tic;

% P2 assigns weight lambda to the BS and 1-lambda to client waveforms.
lambda = 0.5;
if isfield(p,'lambda') && ~isempty(p.lambda)
    lambda = min(max(real(p.lambda), 0), 1);
end

% Pw_ref is P_{w,0} in W. p.Pw_max already contains P_{w,max}/P_{w,0}.
Pw_ref = 1;
if isfield(p,'Pw_ref') && ~isempty(p.Pw_ref)
    Pw_ref = real(p.Pw_ref);
end

% Algorithm 1, line 2. Expand a common root NMSE target to K clients,
% then use (19) to find the minimum end-to-end gain u(k) = u_k.
epsIn = p.epsilon;
if isscalar(epsIn)
    eps_k = real(epsIn) * ones(K,1);
else
    eps_k = real(epsIn(:));
    if numel(eps_k) ~= K
        error('solve_layer_mm_sca_reduced:BadEpsilonSize', ...
            'p.epsilon must be a scalar or a Kx1 vector (got %d).', numel(eps_k));
    end
end

if any(eps_k <= 0)
    error('solve_layer_mm_sca_reduced:BadEpsilon', 'All epsilon values must be positive.');
end

u = zeros(K,1);
for k = 1:K
    u(k) = sqrt(1 / max(p.kappa_k(k) * (eps_k(k)^2), 1e-30));
end

% Eliminating beta_k in (23) leaves chi(k)/|a_k|^2 per client.
chi = p.c_k(:) .* (u.^2);

% Algorithm 1, line 3. Use pivoted QR to identify the numerical rank
% before forming the orthonormal basis U of Lemma 2.
if norm(H,'fro') < 1e-18
    f_opt = nan(Nt,1);
    beta_opt = nan(K,1);
    info = struct('status','infeasible','objHist',[],'u',u,'method','reduced','Nt',Nt,'K',K,'rankH',0,'runtime',toc(tStart));
    return;
end

% Pivoting reorders the columns of H during QR. Use Q(:,1:r) for U
% and project the original H to keep clients in their input order.
[Q, R, ~] = qr(H, 0);

% Numerical rank selection
absDiagR = abs(diag(R));
if isempty(absDiagR)
    r = 0;
else
    tolRank = max(size(H)) * eps(max(absDiagR));
    r = sum(absDiagR > tolRank);
end

if r <= 0
    f_opt = nan(Nt,1);
    beta_opt = nan(K,1);
    info = struct('status','infeasible','objHist',[],'u',u,'method','reduced','Nt',Nt,'K',K,'rankH',0,'runtime',toc(tStart));
    return;
end

U = Q(:, 1:r);                 % Nt x r
Hred = U' * H;                 % r x K, columns are \tilde h_k

% Algorithm 1, line 4. The MRT direction b_ref is the sum of tilde h_k.
% sca_feasible_start below recomputes and verifies the actual starting point.
hsum = sum(Hred, 2);
if norm(hsum) < 1e-12
    hsum = randn(r,1) + 1j*randn(r,1);
end
b = hsum / norm(hsum);

% Since U has orthonormal columns, C2 becomes ||b||^2 <= p.Pw_max.
b = sqrt(p.Pw_max) * b;

% Scale down if needed to enforce |tilde h_k^H b| <= a_max in C3.
if isfield(p,'a_max') && isfinite(p.a_max)
    ak0 = Hred' * b;
    maxAk = max(abs(ak0));
    if maxAk > p.a_max
        b = (p.a_max / maxAk) * b;
    end
end

% C1, C3 and C4 require u_k <= a_max*beta_max for every client.
if isfinite(p.beta_max) && isfield(p,'a_max') && isfinite(p.a_max)
    reqMinAk = max(u ./ p.beta_max);
    if reqMinAk > p.a_max
        if isfield(p,'verbose') && p.verbose
		    fprintf('[solve_layer_mm_sca_reduced] Infeasible: required min |a_k|=%.3e exceeds a_max=%.3e\n', ...
	                reqMinAk, p.a_max);
        end
        f_opt = nan(Nt,1);
        beta_opt = nan(K,1);
        info = struct('status','infeasible','objHist',[],'u',u,'method','reduced','Nt',Nt,'K',K,'rankH',r,'runtime',toc(tStart));
        return;
    end
end

% If the scaled MRT beam misses a lower gain bound, the shared helper
% tries a Phase I feasibility search. Project its full f0 back to b^(0).
[f0, phaseInfo] = sca_feasible_start(H, p);
if ~strcmpi(phaseInfo.status,'feasible')
    f_opt = nan(Nt,1); beta_opt = nan(K,1);
    info = struct('status','phase1_failed','phase1',phaseInfo,'objHist',[], ...
        'u',u,'method','reduced','Nt',Nt,'K',K,'rankH',r,'runtime',toc(tStart));
    return;
end
% Fig. 6 uses the reduced MRT starting point above, with Phase I as
% a fallback. For its precision sweeps, stop on the relative objective
% change. At small objective scales, a single upward step due to solver
% tolerance can otherwise terminate the sweep prematurely.
precisionSweep = isfield(p,'precisionSweep') && p.precisionSweep;
if ~precisionSweep || phaseInfo.usedPhase1
    b = U' * f0;
end

% Fig. 4(a) starts at i = 0. Record F from (24) at the feasible seed.
% Eue is the variable client energy summed over K clients, in joules.
ak_init = Hred' * b;
Ebs_init = (p.Tw/p.etaBS) * (Pw_ref * (norm(b)^2));
Eue_init = sum( chi ./ (abs(ak_init).^2 + 1e-18) );
obj_init = lambda * Ebs_init + (1-lambda) * Eue_init;
termination = 'iteration_limit';

objHist = obj_init;
EbsHist = Ebs_init;
EueHist = Eue_init;
timeHist = 0;           % cumulative iteration-only wall-clock, with t=0 at 0 s
iterTimeHist = [];      % per-iteration wall-clock time for Algorithm-1 loop
cvxTimeHist = [];       % CVX-solve-only time (subset of iterTimeHist)
solvedOnce = false;

% Algorithm 1 gives an absolute tolerance tau on the change in F. The
% implementation uses relative changes for comparisons across energy scales.
% 'objective' tests F, 'ak' tests the gain magnitudes, and 'hybrid' needs
% both. Fig. 4 sets 'off' to run a fixed number of iterations.
[stopRule, tolObj, tolAk, minIters] = local_parse_stop_settings(p);
relObjHist = [];
relAkHist  = [];

% At the start of loop pass t, the paper's current iterate is i = t-1.
% zt(k) holds a_k^(i). The CVX variable bvar is the proposed next iterate.
for t = 1:p.Tmax

    tIter = tic;
    zt = Hred' * b;  % Kx1

    % P2-SCA (27) minimizes Q^(i) by replacing |a_k|^2 in the denominator
    % with its affine lower bound u_aff(k), written as underlined u_k^(i)
    % in (31). The required gain u(k) stays fixed throughout the loop.
    tCvx = tic;
    cvx_begin quiet
        variable bvar(r,1) complex
        expressions u_aff(K,1)

        for k = 1:K
            % u_aff(k) = 2 Re{ zt(k)^* \tilde h_k^H b } - |zt(k)|^2
            u_aff(k) = 2*real( conj(zt(k)) * (Hred(:,k)' * bvar) ) - abs(zt(k))^2;
        end

        % inv_pos(u_aff) evaluates 1./u_aff on its positive domain.
        % By (26), this bounds the reciprocal squared gain from above.
        minimize( lambda * (p.Tw/p.etaBS) * (Pw_ref * sum_square_abs(bvar)) + ...
                  (1-lambda) * sum( chi .* inv_pos(u_aff) ) )

        % C2 limits transmit power and C3 limits each mixer gain. The
        % last two bounds keep inv_pos finite and enforce the inner
        % approximation of |a_k|^2 >= (u_k/beta_max)^2.
        subject to
            sum_square_abs(bvar) <= p.Pw_max;
            for k = 1:K
                if isfield(p,'a_max') && isfinite(p.a_max)
                    abs(Hred(:,k)' * bvar) <= p.a_max;
                end
                u_aff(k) >= p.u_min;
                if isfinite(p.beta_max)
                    u_aff(k) >= (u(k)^2) / (p.beta_max^2);
                end
            end
    cvx_end
    cvxSolveTime = toc(tCvx);

    if ~(strcmpi(cvx_status,'Solved') || strcmpi(cvx_status,'Inaccurate/Solved'))
        if isfield(p,'verbose') && p.verbose
            fprintf('[solve_layer_mm_sca_reduced] CVX status at iter %d: %s\n', t, cvx_status);
        end

        if ~solvedOnce
            f_opt = nan(Nt,1);
            beta_opt = nan(K,1);
            info = struct('status','sca_failed','phase1',phaseInfo,'objHist',objHist,'u',u,'method','reduced','Nt',Nt,'K',K,'rankH',r,'runtime',toc(tStart));
            return;
        end

        termination = ['cvx_',lower(strrep(cvx_status,'/','_'))];
        % Keep last feasible iterate and stop.
        break;
    end

    solvedOnce = true;
    cvxTimeHist(end+1,1) = cvxSolveTime; %#ok<AGROW>
    bPrevious = b;
    b = bvar;

    % Evaluate F at the candidate beam using the actual squared gains.
    % Check feasibility for every update. The other experiments also
    % check descent at each step when solving (27) numerically.
    ak = Hred' * b;
    Ebs = (p.Tw/p.etaBS) * (Pw_ref * (norm(b)^2));
    Eue = sum( chi ./ (abs(ak).^2 + 1e-18) );
    obj = lambda * Ebs + (1-lambda) * Eue;
    lowerGain = max(p.u_min*ones(K,1),(u/p.beta_max).^2);
    feasible = all(abs(ak).^2 >= lowerGain*(1-1e-5)) && ...
        norm(b)^2 <= p.Pw_max*(1+1e-5) && ...
        (~isfield(p,'a_max') || ~isfinite(p.a_max) || all(abs(ak)<=p.a_max*(1+1e-5)));
    if ~feasible || (~precisionSweep && obj > objHist(end)+1e-7*max(abs(objHist(end)),1e-12))
        b = bPrevious;
        termination = 'numerical_guard';
        break;
    end

    objHist(end+1,1) = obj; %#ok<AGROW>
    EbsHist(end+1,1) = Ebs; %#ok<AGROW>
    EueHist(end+1,1) = Eue; %#ok<AGROW>

    iterWallTime = toc(tIter);
    iterTimeHist(end+1,1) = iterWallTime; %#ok<AGROW>
    timeHist(end+1,1) = timeHist(end) + iterWallTime; %#ok<AGROW>

    % relAk compares |a_k| before and after the update. A common phase
    % rotation of the beam leaves these magnitudes and the objective unchanged.
    relObj = NaN;
    relAk  = NaN;
    if numel(objHist) >= 2
        relObj = abs(objHist(end) - objHist(end-1)) / max(abs(objHist(end-1)), 1e-12);
        relAk  = norm(abs(ak) - abs(zt)) / max(norm(abs(zt)), 1e-12);
    end
    relObjHist(end+1,1) = relObj; %#ok<AGROW>
    relAkHist(end+1,1)  = relAk;  %#ok<AGROW>

    if local_should_stop(stopRule, tolObj, tolAk, minIters, t, relObj, relAk)
        termination = 'stopping_tolerance';
        break;
    end

end

if ~solvedOnce
    f_opt = nan(Nt,1);
    beta_opt = nan(K,1);
    info = struct('status','infeasible','objHist',objHist,'u',u,'method','reduced','Nt',Nt,'K',K,'rankH',r,'runtime',toc(tStart));
    return;
end

% Algorithm 1, line 11. Return to antenna coordinates using (29).
f_opt = U * b;

% Line 12 and (22). The phase of beta_k cancels the phase of a_k.
ak = Hred' * b;
beta_opt = u ./ ak;

info = struct();
info.status  = 'solved';
info.phase1 = phaseInfo;
info.termination = termination;
info.objHist = objHist;
info.EbsHist = EbsHist;
info.EueHist = EueHist;
info.timeHist = timeHist;
info.iterTimeHist = iterTimeHist;
info.iterTotalTime = sum(iterTimeHist);
info.cvxTimeHist = cvxTimeHist;
info.cvxTotalTime = sum(cvxTimeHist);
% Count accepted updates. The starting point contributes one extra sample.
info.nIters = max(0, numel(objHist)-1);
info.nObjSamples = numel(objHist);
info.relObjHist = relObjHist;
info.relAkHist  = relAkHist;
info.stopRule = stopRule;
info.tolObj   = tolObj;
info.tolAk    = tolAk;
info.minIters = minIters;
info.u       = u;
info.lambda  = lambda;
info.Pw_ref  = Pw_ref;
info.method  = 'reduced';
info.Nt      = Nt;
info.K       = K;
info.rankH   = r;
info.runtime = toc(tStart);

% Check C1-C4 in the original antenna coordinates. info.nmse stores
% NMSE_{k,ref} in (14), so the bound is eps_k.^2 for each client.
ak_final = H' * f_opt;
info.snr  = p.kappa_k(:) .* (abs(ak_final).^2) .* (abs(beta_opt).^2);
info.nmse = 1 ./ max(info.snr, 1e-18);
info.originalFeasible = norm(f_opt)^2 <= p.Pw_max*(1+1e-5) && ...
    all(abs(beta_opt) <= p.beta_max*(1+1e-5)) && ...
    (~isfield(p,'a_max') || ~isfinite(p.a_max) || all(abs(ak_final)<=p.a_max*(1+1e-5))) && ...
    all(info.nmse <= eps_k.^2*(1+1e-5));
if ~info.originalFeasible, info.status = 'postcheck_failed'; end

end

function [stopRule, tolObj, tolAk, minIters] = local_parse_stop_settings(p)
% p.tol supplies both defaults. p.tolObj and p.tolAk override them separately.
defaultTol = 0;
if isfield(p,'tol') && ~isempty(p.tol)
    defaultTol = max(real(p.tol), 0);
end

stopRule = 'objective';
if isfield(p,'stopRule') && ~isempty(p.stopRule)
    if isstring(p.stopRule)
        stopRule = lower(char(p.stopRule));
    else
        stopRule = lower(p.stopRule);
    end
end

tolObj = defaultTol;
if isfield(p,'tolObj') && ~isempty(p.tolObj)
    tolObj = max(real(p.tolObj), 0);
end

tolAk = defaultTol;
if isfield(p,'tolAk') && ~isempty(p.tolAk)
    tolAk = max(real(p.tolAk), 0);
end

minIters = 1;
if isfield(p,'minIters') && ~isempty(p.minIters)
    minIters = max(1, round(real(p.minIters)));
end
end

function tf = local_should_stop(stopRule, tolObj, tolAk, minIters, t, relObj, relAk)
% Decide whether to terminate the MM/SCA loop.
if t < minIters
    tf = false;
    return;
end

switch lower(stopRule)
    case {'off','none','fixed','fixed_iters'}
        tf = false;

    case {'objective','obj','legacy'}
        tf = isfinite(relObj) && (tolObj > 0) && (relObj < tolObj);

    case {'ak','a','gain','channel'}
        tf = isfinite(relAk) && (tolAk > 0) && (relAk < tolAk);

    case {'hybrid','obj+ak','ak+obj','both'}
        tf = isfinite(relObj) && isfinite(relAk) && ...
             (tolObj > 0) && (tolAk > 0) && ...
             (relObj < tolObj) && (relAk < tolAk);

    case {'either','obj_or_ak','or'}
        tf = (isfinite(relObj) && (tolObj > 0) && (relObj < tolObj)) || ...
             (isfinite(relAk) && (tolAk > 0) && (relAk < tolAk));

    otherwise
        error('solve_layer_mm_sca:BadStopRule', ...
            'Unknown stopRule="%s". Use objective, ak, hybrid, either, or off.', stopRule);
end
end
