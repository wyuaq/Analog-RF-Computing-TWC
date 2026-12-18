function stats = estimate_runtime_per_iteration(Nt, K, p, method, cfg)
%ESTIMATE_RUNTIME_PER_ITERATION Measure seconds per SCA update in Fig. 4(b).
%   Nt and K are the numbers of BS antennas and clients. p contains the
%   per-layer parameters accepted by solve_layer_mm_sca. Set method to
%   'full' or 'reduced'. Use the same cfg.rngSeed for both calls to draw
%   matching channel instances, including the warm-up draws.
%
%   stats.runtimePerIter divides total time in accepted SCA updates by
%   the number of those updates across solved instances. It excludes the
%   warm-up, channel generation, QR decomposition and initialization.
%   The Fig. 4(b) runner checks that both methods solved every instance.
%
%   Optional cfg fields include nWarmup (default 1), nInstances (default
%   100, overridden to 3 in paper mode), rngSeed, sim3gpp (array geometry)
%   and ch3gpp (propagation settings, default InF-SH). Setting rngSeed
%   resets MATLAB's random stream at the start of the call.

if nargin < 5 || isempty(cfg)
    cfg = struct();
end

nWarmup = 1;
if isfield(cfg,'nWarmup') && ~isempty(cfg.nWarmup)
    nWarmup = max(0, round(real(cfg.nWarmup)));
end

nInstances = 100;
if isfield(cfg,'nInstances') && ~isempty(cfg.nInstances)
    nInstances = max(1, round(real(cfg.nInstances)));
end

if isfield(cfg,'rngSeed') && ~isempty(cfg.rngSeed)
    rng(cfg.rngSeed);
end

% Fig. 4(b) disables tolerance-based stopping and sets p.Tmax = 10.
pTimed = p;
pTimed.method = method;

% Warm-up solves: exclude one-time CVX startup and solver caching overhead.
if nWarmup > 0
    pWarm = pTimed;
    pWarm.Tmax = min(max(1, pTimed.Tmax), 2);
    pWarm.tol  = 0.0;
    for iw = 1:nWarmup
        H = sample_3gpp_channel_instance(Nt, K, cfg);
        try
            solve_layer_mm_sca(H, pWarm); %#ok<VUNUS>
        catch
            % Ignore warm-up failures; warm-up is only to trigger CVX setup.
        end
    end
end

totalIterTime = 0;
totalIters = 0;
nSolved = 0;

for ii = 1:nInstances
    H = sample_3gpp_channel_instance(Nt, K, cfg);
    [~,~,info] = solve_layer_mm_sca(H, pTimed);

    if ~isfield(info,'status') || ~strcmpi(info.status,'solved')
        continue;
    end

    if isfield(info,'iterTotalTime') && ~isempty(info.iterTotalTime)
        iterTime = info.iterTotalTime;
    elseif isfield(info,'timeHist') && ~isempty(info.timeHist)
        iterTime = info.timeHist(end);
    else
        iterTime = 0;
    end

    if isfield(info,'nIters') && ~isempty(info.nIters)
        nIters = info.nIters;
    else
        nIters = max(0, numel(info.objHist)-1);
    end

    totalIterTime = totalIterTime + iterTime;
    totalIters = totalIters + nIters;
    nSolved = nSolved + 1;
end

if totalIters <= 0
    error('estimate_runtime_per_iteration:NoValidTiming', ...
        'No valid solved instances were available to estimate runtime/iteration.');
end

stats = struct();
stats.runtimePerIter = totalIterTime / totalIters;
stats.totalIterTime = totalIterTime;
stats.totalIters = totalIters;
stats.nSolvedInstances = nSolved;
stats.nRequestedInstances = nInstances;
stats.nWarmup = nWarmup;
stats.method = method;
stats.Nt = Nt;
stats.K = K;

end

function H = sample_3gpp_channel_instance(Nt, K, cfg)
% Draw H = [h_1,...,h_K] for one layer. The channel generator's sim.L
% counts channel draws, so this timing experiment sets it to one.
if isfield(cfg,'sim3gpp') && ~isempty(cfg.sim3gpp)
    sim = cfg.sim3gpp;
else
    sim = struct();
end
sim.Nt = Nt;
sim.K  = K;
sim.L  = 1;

% Default array geometry (UPA) for 3GPP steering-vector generation
if ~isfield(sim,'array') || isempty(sim.array)
    sim.array = struct();
end
if ~isfield(sim.array,'Nx') || isempty(sim.array.Nx)
    sim.array.Nx = max(1, round(sqrt(Nt)));
end
if ~isfield(sim.array,'Ny') || isempty(sim.array.Ny)
    sim.array.Ny = max(1, round(Nt / sim.array.Nx));
end
if sim.array.Nx * sim.array.Ny ~= Nt
    % Fallback: 1D array if Nt is not factorizable nicely.
    sim.array.Nx = Nt;
    sim.array.Ny = 1;
end
sim.array.dH = 0.5; % half-wavelength spacing (horizontal, wavelengths)
sim.array.dV = 0.5; % half-wavelength spacing (vertical, wavelengths)

if isfield(cfg,'ch3gpp') && ~isempty(cfg.ch3gpp)
    ch = cfg.ch3gpp;
else
    ch = struct();
end
if ~isfield(ch,'scenario') || isempty(ch.scenario), ch.scenario = 'InF-SH'; end
if ~isfield(ch,'fcGHz')    || isempty(ch.fcGHz),    ch.fcGHz    = 2.5;     end
if ~isfield(ch,'hBS')      || isempty(ch.hBS),      ch.hBS      = 8;       end
if ~isfield(ch,'hUT')      || isempty(ch.hUT),      ch.hUT      = 1.5;     end
if ~isfield(ch,'G_BS_dBi') || isempty(ch.G_BS_dBi), ch.G_BS_dBi = 8;       end
if ~isfield(ch,'G_UE_dBi') || isempty(ch.G_UE_dBi), ch.G_UE_dBi = 3;       end
if ~isfield(ch,'d2D_min')  || isempty(ch.d2D_min),  ch.d2D_min  = 10;      end
if ~isfield(ch,'d2D_max')  || isempty(ch.d2D_max),  ch.d2D_max  = 15;      end
if ~isfield(ch,'enableLOS')|| isempty(ch.enableLOS),ch.enableLOS = true;   end
if ~isfield(ch,'enableShadow')|| isempty(ch.enableShadow), ch.enableShadow = true; end
if ~isfield(ch,'enableRician')|| isempty(ch.enableRician), ch.enableRician = true; end
if ~isfield(ch,'K_dB_LOS') || isempty(ch.K_dB_LOS), ch.K_dB_LOS = 9; end

% Draw the K client distances d_2D (m) and azimuths (rad) for this instance.
ch.d2D_vec   = ch.d2D_min + (ch.d2D_max - ch.d2D_min) * rand(K,1);
ch.azim_vec  = -pi + 2*pi*rand(K,1);
% Note: elevation is computed from heights + distance inside gen_3gpp38901_channels.

Hcell = gen_3gpp38901_channels(sim, ch);
H = Hcell{1};
end
