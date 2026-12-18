function [f_opt, beta_opt, info] = solve_layer_mm_sca_full(H, p)
%SOLVE_LAYER_MM_SCA_FULL Solve P2-SCA in the original antenna coordinates.
%   [f_opt,beta_opt,info] = solve_layer_mm_sca_full(H,p) is the full
%   N_t-dimensional comparison for Fig. 4. It solves (27) using CVX.
%   As in Section IV, one call designs one layer and omits the index ell.
%
%   H is an N_t-by-K complex matrix with H(:,k) = h_k. Under C3 the
%   small-signal gain a_k = g_k = h_k^H f. The end-to-end gain after
%   client scaling is a_k*beta_k, with reference NMSE given by (14).
%
%   The full and reduced solvers use the following fields of p.
%     epsilon    Common root NMSE target or K-vector of epsilon_k.
%     kappa_k    K-vector storing the reference SNR constant kappa.
%     c_k        K-vector storing c = T_w*P_{x,0}/rho_radio in J from (20).
%     Tw, etaBS  Layer duration T_w in seconds and BS efficiency eta_BS.
%     Pw_ref     P_{w,0} in W. The paper experiments use 1e-3 W.
%     Pw_max     P_{w,max}/P_{w,0}, the bound on ||f||^2 in C2.
%     a_max      Mixer limit a_max in C3.
%     beta_max   Client limit beta_max in C4.
%     u_min      Numerical floor on the squared gain |a_k|^2.
%     lambda     Weight of BS energy in (24), default 0.5.
%     Tmax       Maximum number of SCA updates I_max.
%     tol        Default relative tolerance for enabled stopping tests.
%     stopRule   'objective', 'ak', 'hybrid', 'either' or 'off'.
%     minIters   Updates before testing the relative tolerances.
%     verbose    Print solver diagnostics when true.
%
%   On success f_opt is the dimensionless N_t-by-1 BS beamformer and
%   beta_opt contains K complex scaling coefficients recovered via (22).
%   Check info.status before using the outputs. info.objHist records
%   F(f) from (24) in J, including its initial value. info.EueHist is
%   the sum of client waveform energies in (23). compute_energy_layer
%   adds the fixed ADC and decoding costs for the energy reported in (16).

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
        error('solve_layer_mm_sca_full:BadEpsilonSize', ...
            'p.epsilon must be a scalar or a Kx1 vector (got %d).', numel(eps_k));
    end
end

if any(eps_k <= 0)
    error('solve_layer_mm_sca_full:BadEpsilon', 'All epsilon values must be positive.');
end

u = zeros(K,1);
for k = 1:K
    u(k) = sqrt(1 / max(p.kappa_k(k) * (eps_k(k)^2), 1e-30));
end

% Eliminating beta_k in (23) leaves chi(k)/|a_k|^2 per client.
chi = p.c_k(:) .* (u.^2);

% Full-coordinate counterpart of the MRT direction in (32).
% sca_feasible_start below recomputes and verifies the actual starting point.
hsum = sum(H, 2);
if norm(hsum) < 1e-12
    hsum = randn(Nt,1) + 1j*randn(Nt,1);
end
f = hsum / norm(hsum);

% Meet C2 by normalizing the transmit power to P_{w,0}.
f = sqrt(p.Pw_max) * f;

% Scale down if needed to enforce the small-signal bound in C3.
ak0 = H' * f;
maxAk = max(abs(ak0));
if maxAk > p.a_max
    f = (p.a_max / maxAk) * f;
end

% C1, C3 and C4 require u_k <= a_max*beta_max for every client.
if isfinite(p.beta_max)
    reqMinAk = max(u ./ p.beta_max);
    if reqMinAk > p.a_max
        if p.verbose
            fprintf('[solve_layer_mm_sca] Infeasible: required min |a_k|=%.3e exceeds a_max=%.3e\n', reqMinAk, p.a_max);
        end
        f_opt = nan(Nt,1);
        beta_opt = nan(K,1);
        info = struct('status','infeasible','objHist',[],'u',u);
        return;
    end
end

% The shared helper checks the lower gain bounds as well. If needed,
% it tries a Phase I feasibility search in the channel subspace.
[f, phaseInfo] = sca_feasible_start(H, p);
if ~strcmpi(phaseInfo.status,'feasible')
    f_opt = nan(Nt,1); beta_opt = nan(K,1);
    info = struct('status','phase1_failed','phase1',phaseInfo,'objHist',[], ...
        'u',u,'method','full','Nt',Nt,'K',K,'runtime',toc(tStart));
    return;
end

% Fig. 4(a) starts at i = 0. Record F from (24) at the feasible seed.
% Eue is the variable client energy summed over K clients, in joules.
ak_init = H' * f;
Ebs_init = (p.Tw/p.etaBS) * (Pw_ref * (norm(f)^2));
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
% zt(k) holds a_k^(i). The CVX variable fvar is the proposed next iterate.
for t = 1:p.Tmax

    tIter = tic;
    zt = H' * f;  % Kx1

    % P2-SCA (27) minimizes Q^(i) by replacing |a_k|^2 in the denominator
    % with its affine lower bound u_aff(k), written as underlined u_k^(i)
    % in (25). The required gain u(k) stays fixed throughout the loop.
    tCvx = tic;
    cvx_begin quiet
        variable fvar(Nt,1) complex
        expressions u_aff(K,1)

        for k = 1:K
            % u_aff(k) = 2 Re{ zt(k)^* h_k^H f } - |zt(k)|^2
            u_aff(k) = 2*real( conj(zt(k)) * (H(:,k)' * fvar) ) - abs(zt(k))^2;
        end

        % inv_pos(u_aff) evaluates 1./u_aff on its positive domain.
        % By (26), this bounds the reciprocal squared gain from above.
        minimize( lambda * (p.Tw/p.etaBS) * (Pw_ref * sum_square_abs(fvar)) + (1-lambda) * sum( chi .* inv_pos(u_aff) ) )

        % C2 limits transmit power and C3 limits each mixer gain. The
        % last two bounds keep inv_pos finite and enforce the inner
        % approximation of |a_k|^2 >= (u_k/beta_max)^2.
        subject to
            sum_square_abs(fvar) <= p.Pw_max;
            for k = 1:K
                if isfield(p,'a_max') && isfinite(p.a_max)
                    abs(H(:,k)' * fvar) <= p.a_max;
                end
                u_aff(k) >= p.u_min;
                if isfinite(p.beta_max)
                    u_aff(k) >= (u(k)^2) / (p.beta_max^2);
                end
            end
    cvx_end
    cvxSolveTime = toc(tCvx);

    if ~(strcmpi(cvx_status,'Solved') || strcmpi(cvx_status,'Inaccurate/Solved'))
        if p.verbose
            fprintf('[solve_layer_mm_sca] CVX status at iter %d: %s\n', t, cvx_status);
        end

        % Record first-iteration solver failure separately from feasibility.
        if ~solvedOnce
            f_opt = nan(Nt,1);
            beta_opt = nan(K,1);
            info = struct('status','sca_failed','phase1',phaseInfo,'objHist',objHist,'u',u);
            return;
        end

        termination = ['cvx_',lower(strrep(cvx_status,'/','_'))];
        % Otherwise, keep the last feasible iterate and stop.
        break;
    end

    solvedOnce = true;
    cvxTimeHist(end+1,1) = cvxSolveTime; %#ok<AGROW>
    fPrevious = f;
    f = fvar;

    % Evaluate F at the candidate beam using the actual squared gains.
    % Reject numerical violations of feasibility or the descent in (28).
    ak = H' * f;
    Ebs = (p.Tw/p.etaBS) * (Pw_ref * (norm(f)^2));
    Eue = sum( chi ./ (abs(ak).^2 + 1e-18) );
    obj = lambda * Ebs + (1-lambda) * Eue;
    lowerGain = max(p.u_min*ones(K,1),(u/p.beta_max).^2);
    feasible = all(abs(ak).^2 >= lowerGain*(1-1e-5)) && ...
        norm(f)^2 <= p.Pw_max*(1+1e-5) && ...
        (~isfield(p,'a_max') || ~isfinite(p.a_max) || all(abs(ak)<=p.a_max*(1+1e-5)));
    if ~feasible || obj > objHist(end)+1e-7*max(abs(objHist(end)),1e-12)
        f = fPrevious;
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
    info = struct('status','infeasible','objHist',objHist,'u',u);
    return;
end

f_opt = f;

% Equation (22) gives a_k*beta_k = u_k and hence equality in C1.

ak = H' * f_opt;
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
info.method = 'full';
info.Nt = Nt;
info.K = K;
info.rankH = rank(H);
info.runtime = toc(tStart);
info.Pw_ref  = Pw_ref;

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
