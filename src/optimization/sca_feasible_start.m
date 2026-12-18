function [f0, info] = sca_feasible_start(H, p)
%SCA_FEASIBLE_START Find a feasible beamformer for Algorithm 1, line 4.
%   H and p follow solve_layer_mm_sca_full. The first trial is the MRT-like
%   b^(0) in (32), scaled to satisfy C2 and C3. Both solvers use the same
%   check and receive f0 = U*b^(0) in the original N_t antenna coordinates.
%
%   If MRT misses a client's minimum gain, an auxiliary Phase I search
%   penalizes the worst fractional shortfall and a small step cost.
%   'positive_slack' means that this local search failed to find a feasible
%   point. Only the separate necessary-bound check can rule out a solution
%   from the power and gain limits alone. p.phase1 overrides search settings.

[Nt, K] = size(H);
opts = struct('maxIters',20,'nStarts',4,'tolSlack',1e-6,'proxWeight',1e-5);
if isfield(p,'phase1')
    fields = fieldnames(p.phase1);
    for i = 1:numel(fields)
        opts.(fields{i}) = p.phase1.(fields{i});
    end
end

% u(k) bounds |a_k*beta_k| in (19). req(k) bounds |a_k| alone after
% imposing C4. The numerical floor p.u_min applies to the squared gain.
eps_k = p.epsilon(:);
if isscalar(eps_k)
    eps_k = repmat(eps_k,K,1);
end
u = sqrt(1./max(p.kappa_k(:).*eps_k.^2,1e-30));
req = sqrt(p.u_min)*ones(K,1);
if isfinite(p.beta_max)
    req = max(req,u/p.beta_max);
end
aMax = inf;
if isfield(p,'a_max')
    aMax = p.a_max;
end

f0 = nan(Nt,1);
info = struct('status','phase1_failed','slack',inf,'iterations',0, ...
    'startsTried',0,'requiredGain',req,'usedPhase1',false);
% C3 gives |a_k| <= a_max. C2 and Cauchy-Schwarz also give
% |a_k| <= ||h_k||*sqrt(P_{w,max}/P_{w,0}), with p.Pw_max already normalized.
if any(req > aMax*(1+opts.tolSlack)) || ...
        any(req > sqrt(p.Pw_max)*vecnorm(H,2,1).'*(1+opts.tolSlack))
    info.status = 'provably_infeasible_bound';
    return;
end

% As in (29)-(30), Hr(:,k) = U'*h_k is the reduced channel tilde h_k.
% The main reduced solver calls this same matrix Hred.
[Q, R, ~] = qr(H,0);
d = abs(diag(R));
if isempty(d)
    r = 0;
else
    r = sum(d > max(size(H))*eps(max(d)));
end
if r == 0
    info.status = 'rank_zero';
    return;
end
U = Q(:,1:r);
Hr = U'*H;
bestSlack = inf;
bestB = [];

for iStart = 1:opts.nStarts
    % Try b_ref first. If needed, use a principal singular vector and
    % phase-weighted sums of the reduced channels as alternative directions.
    if iStart == 1
        direction = sum(Hr,2);
    elseif iStart == 2
        [V, ~, ~] = svd(Hr,'econ');
        direction = V(:,1);
    else
        % Deterministic phase-diverse starts do not change experiment RNG.
        direction = Hr*exp(1j*2*pi*(0:K-1)'*(iStart-2)/(K+1));
    end
    if norm(direction) < 1e-14
        direction = ones(r,1);
    end

    % First meet the BS and mixer upper bounds by scaling the direction.
    b = direction/norm(direction);
    b = min(sqrt(p.Pw_max),aMax/max(max(abs(Hr'*b)),1e-30))*b;
    [ok, slack] = local_check(b,Hr,p,req,aMax,opts.tolSlack);
    if ok
        f0 = U*b;
        info.status = 'feasible';
        info.slack = slack;
        info.startsTried = iStart;
        return;
    end

    info.usedPhase1 = true;
    for it = 1:opts.maxIters
        % q(k) carries the phase of the current gain z(k). Projecting a
        % candidate gain onto this phase gives a lower bound on its magnitude.
        % One common slack relaxes all K lower bounds by the same fraction.
        z = Hr'*b;
        q = z./max(abs(z),1e-12);
        q(abs(z) < 1e-12) = 1;
        bPrev = b;
        cvx_begin quiet
            variable bvar(r,1) complex
            variable slack nonnegative
            minimize(slack+opts.proxWeight*sum_square_abs(bvar-bPrev)/max(p.Pw_max,1))
            subject to
                sum_square_abs(bvar) <= p.Pw_max;
                for k = 1:K
                    real(conj(q(k))*(Hr(:,k)'*bvar)) >= (1-slack)*req(k);
                    if isfinite(aMax)
                        abs(Hr(:,k)'*bvar) <= aMax;
                    end
                end
        cvx_end

        if ~(strcmpi(cvx_status,'Solved') || strcmpi(cvx_status,'Inaccurate/Solved'))
            break;
        end
        b = bvar;
        [ok, actualSlack] = local_check(b,Hr,p,req,aMax,opts.tolSlack);
        if actualSlack < bestSlack
            bestSlack = actualSlack;
            bestB = b;
            info.iterations = it;
            info.startsTried = iStart;
        end
        if ok
            f0 = U*b;
            info.status = 'feasible';
            info.slack = actualSlack;
            return;
        end
    end
end

info.slack = bestSlack;
if ~isempty(bestB)
    info.status = 'positive_slack';
end
end

function [ok, slack] = local_check(b, H, p, req, aMax, tol)
% Here H is Hr and g(k) is the magnitude |tilde h_k^H b| = |g_k|.
% Check the actual gains. slack is the largest relative lower-bound deficit.
g = abs(H'*b);
slack = max([0;1-g./max(req,1e-30)]);
ok = slack <= tol && norm(b)^2 <= p.Pw_max*(1+tol) && ...
    (~isfinite(aMax) || all(g <= aMax*(1+tol)));
end
