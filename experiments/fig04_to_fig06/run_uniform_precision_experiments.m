function run_uniform_precision_experiments(runMode, outDir, panelList)
%RUN_UNIFORM_PRECISION_EXPERIMENTS Recompute Figs. 4 and 5 (Sections VI-B/C).
%   panelList uses local indices 1, 2, 3, 4 for 4(a), 4(b), 5(a), 5(b).
%
%   The paper suppresses the layer index ell in P1. Here, shared.layers(ell)
%   supplies it when primary_build_layer_problem constructs the input p.
%   epsilon is the root NMSE target. Eq. (19) requires |a_k*beta_k| >= u_k.
%   Algorithm 1 recovers beta_k = u_k/a_k at a feasible beamformer.
%
%   For Fig. 5, EBS and EUE denote the BS and client energies per MAC
%   in Eq. (17). EUEAnalog_perMAC is only e1_bar in Eq. (18).
%   The energy routines keep layer totals in joules until normalization.
%   See also run_primary_experiments, aggregate_energy_metrics.

if nargin < 1 || isempty(runMode), runMode = 'quick'; end
runMode = validatestring(runMode, {'quick','paper'});
if nargin < 2 || isempty(outDir)
    paths = arc_paths();
    outDir = fullfile(paths.results, runMode);
end
if nargin < 3, panelList = 1:4; end
wantFig = false(1,4);
wantFig(panelList) = true;
story = primary_default_config(runMode);
shared = primary_shared_setup();
fprintf('[Primary uniform precision] Mode: %s; output: %s\n', runMode, outDir);

%% Fig. 4(a) — Convergence on the first layer of Table I
% Both solvers use the same H and P1 parameters. The x-axis starts at
% the feasible initial point, stored in objHist(1) before the first update.
if wantFig(1)
    cfg1 = struct();
    cfg1.epsilon = 0.10;
    cfg1.cases = { ...
        struct('Nt',256,'K',10,'lambda',1e-4,'seed',101, ...
               'legendMath','$K=10,\, \lambda=10^{-4}$', 'color',[0.0000 0.4470 0.7410]); ...
        struct('Nt',256,'K',30,'lambda',1e-4,'seed',202, ...
               'legendMath','$K=30,\, \lambda=10^{-4}$', 'color',[0.8500 0.3250 0.0980]); ...
        struct('Nt',256,'K',10,'lambda',0.5,'seed',303, ...
               'legendMath','$K=10,\, \lambda=0.5$', 'color',[0.4940 0.1840 0.5560]) ...
        };

    fprintf('\n[Fig. 4a] Convergence overlay for %d representative settings\n', numel(cfg1.cases));

    res1 = struct();
    res1.cases = cell(size(cfg1.cases));

    for ic = 1:numel(cfg1.cases)
        cc = cfg1.cases{ic};
        fprintf('  Case %d: Nt=%d, K=%d, lambda=%.4g\n', ic, cc.Nt, cc.K, cc.lambda);

        rng(cc.seed);
        ch1 = shared.chLocalBase;
        [Hcell1, ~] = primary_generate_drop(cc.Nt, cc.K, 1, ch1);
        H1 = Hcell1{1};

        p1 = primary_build_layer_problem(H1, shared.layers(1), shared.hw, shared.kappa, ...
            cc.lambda, cfg1.epsilon, shared.algConv);

        p1.method = 'full';
        [~,~,info1Full] = solve_layer_mm_sca(H1, p1);
        if ~strcmpi(info1Full.status,'solved')
            error('Fig. 4a full-dimensional solver did not solve successfully for case %d.', ic);
        end

        p1.method = 'reduced';
        [~,~,info1Red] = solve_layer_mm_sca(H1, p1);
        if ~strcmpi(info1Red.status,'solved')
            error('Fig. 4a reduced-dimensional solver did not solve successfully for case %d.', ic);
        end

        % The objective histories start with the feasible seed at i=0.
        res1.cases{ic} = struct('cfg',cc, ...
            'full',struct('objHist',info1Full.objHist), ...
            'reduced',struct('objHist',info1Red.objHist));
    end

    save_paper_panel('4a',res1,outDir,'fig4a_convergence.fig');
end

%% Fig. 4(b) — Runtime per SCA iteration
% Each pair of timing calls shares a seed and excludes warm-up solves.
% The plotted data are measured seconds per iteration. complexityRatio
% is a separate analytical estimate of the full-to-reduced cost ratio.
if wantFig(2)
    cfg2 = struct();
    cfg2.NtList = [64 128 256 512 1024];
    cfg2.K = 10;
    cfg2.lambda = 0.5;
    cfg2.epsilon = 0.10;
    cfg2.nWarmup = 1;
    cfg2.nInstances = story.runtimeInstances;
    if strcmp(runMode,'quick'), cfg2.NtList = [64 128 256 512]; end

    fprintf('[Fig. 4b] Runtime scaling: K=%d, %d channel realizations per Nt\n', ...
        cfg2.K, cfg2.nInstances);

    rtFull = nan(numel(cfg2.NtList),1);
    rtRed  = nan(numel(cfg2.NtList),1);
    speedup = nan(numel(cfg2.NtList),1);
    complexityRatio = nan(numel(cfg2.NtList),1);

    for iN = 1:numel(cfg2.NtList)
        NtNow = cfg2.NtList(iN);

        p2 = primary_build_layer_problem([], shared.layers(1), shared.hw, shared.kappa, ...
            cfg2.lambda, cfg2.epsilon, shared.algTiming);
        p2.kappa_k = shared.kappa * ones(cfg2.K,1);
        p2.c_k = primary_client_coeff(shared.layers(1), shared.hw, cfg2.K);
        p2.Pw_max = (shared.hw.Pw_ant_max * NtNow) / shared.hw.Pw_ref;

        timingCfg = struct();
        timingCfg.nWarmup = cfg2.nWarmup;
        timingCfg.nInstances = cfg2.nInstances;
        timingCfg.rngSeed = 1000 + 19*iN;
        timingCfg.ch3gpp = shared.chLocalBase;

        stFull = estimate_runtime_per_iteration(NtNow, cfg2.K, p2, 'full', timingCfg);
        stRed  = estimate_runtime_per_iteration(NtNow, cfg2.K, p2, 'reduced', timingCfg);

        assert(stFull.nSolvedInstances == cfg2.nInstances && stRed.nSolvedInstances == cfg2.nInstances, ...
            'ARC:IncompleteTiming','Every timed instance must be solved by both methods.');
        rtFull(iN) = stFull.runtimePerIter;
        rtRed(iN)  = stRed.runtimePerIter;
        speedup(iN) = rtFull(iN) / max(rtRed(iN), 1e-12);

        cplx = compute_complexity_proxy(NtNow, cfg2.K, min(NtNow, cfg2.K), p2.Tmax);
        complexityRatio(iN) = cplx.ratio_full_over_reduced;
    end

    res2 = struct();
    res2.cfg = cfg2;
    res2.runtimePerIter_full = rtFull;
    res2.runtimePerIter_reduced = rtRed;
    res2.speedup = speedup;
    res2.complexityRatio = complexityRatio;

    save_paper_panel('4b',res2,outDir,'fig4b_complexity.fig');
end

%% Fig. 5(a) — Classification accuracy versus client energy
if wantFig(3)
    cfg3 = struct('Nt',256,'K',10,'lambda',0,'nDrops',story.accEnergyDrops);
    cfg3.solvedEps = linspace(0.05,2.0,31);
    extra = [.21 .215 .22 .225 .23 .235 .238];
    if strcmp(runMode,'quick')
        cfg3.solvedEps = cfg3.solvedEps([1 2 3 5 7 9 12 16 22 31]);
        extra = .22;
    end
    cfg3.epsList = sort([cfg3.solvedEps extra]);
    cfg3.dropSeeds = 2000 + 37*(1:cfg3.nDrops);
    cfg3.fixedBeamAnchor = .18;
    % One row per operating point. Repeating epsilon across five columns
    % implements epsilon_k^(ell) = epsilon for every client and layer.
    % Eq. (14) fixes the reference noise level after equalization. Thus
    % each target needs one accuracy estimate shared across channel drops.
    [acc, inference] = arc_evaluate_precision(repmat(cfg3.epsList(:),1,5),runMode,'fig5');
    rf = zeros(cfg3.nDrops,numel(cfg3.epsList));
    % measured and scaled index two ways to compute waveform energy.
    % Accuracy is evaluated by the classifier for every row above.
    [~,measured] = ismember(cfg3.solvedEps,cfg3.epsList);
    [~,scaled] = ismember(extra,cfg3.epsList);
    base = find(abs(cfg3.epsList-cfg3.fixedBeamAnchor)<1e-12,1);
    workers = arc_solver_workers();
    for id = 1:cfg3.nDrops
        % Reuse the same layer channels at every precision.
        rng(cfg3.dropSeeds(id),'twister');
        H = primary_generate_drop(cfg3.Nt,cfg3.K,numel(shared.layers),shared.chLocalBase);
        levels = cfg3.solvedEps;
        row = zeros(1,numel(levels));
        parfor (ie = 1:numel(levels), workers)
            energy = primary_solve_network(H,shared,cfg3.lambda,levels(ie));
            row(ie) = energy.e1_bar;
        end
        rf(id,measured) = row;
        % At the extra points keep the beam found for epsilon=0.18.
        % By (19) and (22), |beta_k| scales as 1/epsilon at fixed a_k.
        rf(id,scaled) = rf(id,base)*(cfg3.fixedBeamAnchor./extra).^2;
    end
    res3 = struct();
    res3.acc = acc(:).';
    % Each rf entry already averages clients and layers. Average over
    % drops, then add the fixed ADC and FFT costs for the total curve.
    res3.EUEAnalog_perMAC = mean(rf,1);
    res3.e2_perMAC = shared.e2Bar;
    res3.e3_perMAC = shared.e3Bar;
    res3.EUE_perMAC = res3.EUEAnalog_perMAC + res3.e2_perMAC + res3.e3_perMAC;
    res3.accDigital = inference.digital;
    res3.eDigital = shared.digitalEnergyPerMAC;

    n = numel(res3.acc);
    curve = table(res3.EUE_perMAC(:),res3.EUEAnalog_perMAC(:), ...
        repmat(res3.eDigital,n,1),repmat(res3.e2_perMAC,n,1), ...
        repmat(res3.e3_perMAC,n,1),res3.acc(:),'VariableNames', ...
        {'total_j_per_real_mac','rf_j_per_real_mac','digital_reference_j_per_real_mac', ...
        'adc_j_per_real_mac','fft_j_per_real_mac','accuracy'});
    save_paper_panel('5a',struct('curve',curve,'digitalAccuracy',res3.accDigital), ...
        outDir,'fig5a_accuracy_energy_tradeoff.fig');
end

%% Fig. 5(b) — BS and client energy at fixed precision
% epsilon=0.20 is the largest tested hundredth that attained 98% accuracy
% in the threshold sweep. Each curve varies lambda in P1 at fixed d_2D.
% lambda=0 minimizes client waveform energy. Larger lambda puts more
% weight on the BS term. Both axes use the averages in Eq. (17).
if wantFig(4)
    cfg6 = struct();
    cfg6.Nt = 256;
    cfg6.K = 10;
    cfg6.epsilon = 0.20;
    cfg6.distList = [10 100];
    cfg6.nDrops = story.tradeoffDrops;
    lamOpts = struct('lamMin',1e-10,'lamUltraMax',1e-6,'lamMicroMax',1e-3, ...
        'lamDenseMax',1e-1,'nUltra',6,'nMicro',6,'nLog',6,'nLin',8);
    cfg6.lambdaList = make_lambda_list_pareto(lamOpts).';
    if strcmp(runMode,'quick')
        cfg6.lambdaList = cfg6.lambdaList([1 5 6 7 8 10 12 17 23 24]);
    end
    % Every weight sees the same channels at each distance and drop.
    workers = arc_solver_workers();
    lambda = cfg6.lambdaList;
    EBS6 = zeros(numel(cfg6.distList),numel(lambda));
    EUE6 = zeros(size(EBS6));
    for idist = 1:numel(cfg6.distList)
        ch = shared.chDistanceBase;
        ch.d2D_vec = cfg6.distList(idist)*ones(cfg6.K,1);
        bs = zeros(cfg6.nDrops,numel(lambda));
        client = zeros(size(bs));
        for id = 1:cfg6.nDrops
            rng(8000 + 113*idist + id,'twister');
            H = primary_generate_drop(cfg6.Nt,cfg6.K,numel(shared.layers),ch);
            ebs = zeros(1,numel(lambda));
            eclient = zeros(1,numel(lambda));
            parfor (il = 1:numel(lambda), workers)
                energy = primary_solve_network(H,shared,lambda(il),cfg6.epsilon);
                ebs(il) = energy.e_bs_bar;
                eclient(il) = energy.e_client_bar;
            end
            bs(id,:) = ebs;
            client(id,:) = eclient;
        end
        EBS6(idist,:) = mean(bs,1);
        EUE6(idist,:) = mean(client,1);
    end

    distances = repmat(cfg6.distList(:),1,numel(cfg6.lambdaList));
    curve = table(distances(:),EBS6(:),EUE6(:),'VariableNames', ...
        {'distance_m','bs_j_per_mac','client_j_per_mac'});
    plotData = struct('curve',curve,'digitalEnergy',shared.digitalEnergyPerMAC);
    save_paper_panel('5b',plotData,outDir,'fig5b_BS_client_tradeoff.fig');
end
end

function story = primary_default_config(mode)
mode = validatestring(mode,{'paper','quick'});
if strcmp(mode,'paper')
    story.accEnergyDrops = 4;
    story.tradeoffDrops = 3;
    story.runtimeInstances = 3;
else
    story.accEnergyDrops = 1;
    story.tradeoffDrops = 1;
    story.runtimeInstances = 1;
end
end

function shared = primary_shared_setup()
metaNet = lenet_meta_from_params([]);
hw = arc_default_hardware();
timing = struct('B',hw.B,'Lfft',4096,'Mprime',hw.Mprime,'theta',hw.theta,'varpi',hw.varpi);
layers = waveform_layer_timing(build_lenet_layer_table(metaNet),timing);
% The readout depends only on the dimensions and hardware. Setting f
% and beta to zero isolates e2_bar and e3_bar for Fig. 5(a).
readout = cell(size(layers));
for ell = 1:numel(layers)
    readout{ell} = compute_energy_layer(0,0,1,layers(ell),hw);
end
readout = aggregate_energy_metrics(readout);
% Tmax plays the role of I_max in Algorithm 1. For Fig. 4(a) and (b)
% turn off early stopping to compare equal numbers of iterations.
% Fig. 5 uses algFast. Its hybrid test requires small relative changes
% in both F and the gain magnitudes, in place of one absolute tolerance.
algConv = struct('u_min',1e-8,'Tmax',30,'tol',0,'tolObj',0,'tolAk',0, ...
    'minIters',1,'stopRule','off','verbose',false);
algFast = struct('u_min',1e-8,'Tmax',20,'tol',5e-4,'tolObj',5e-4,'tolAk',5e-4, ...
    'minIters',3,'stopRule','hybrid','verbose',false);
algTiming = struct('u_min',1e-8,'Tmax',10,'tol',0,'tolObj',0,'tolAk',0, ...
    'minIters',1,'stopRule','off','verbose',false);

chLocalBase = struct();
chLocalBase.scenario      = 'InF-SH';
chLocalBase.fcGHz         = 2.5;
chLocalBase.hBS           = 8;
chLocalBase.hUT           = 1.5;
chLocalBase.d2D_min       = 10;
chLocalBase.d2D_max       = 15;
chLocalBase.enableLOS     = true;
chLocalBase.enableShadow  = true;
chLocalBase.enableRician  = true;
chLocalBase.K_dB_LOS      = 9;
chLocalBase.G_BS_dBi      = 8;
chLocalBase.G_UE_dBi      = 3;

% In Fig. 5(b), fix the horizontal distance and disable shadowing.
% The other primary experiments use the random distances from Table II.
chDistanceBase = struct();
chDistanceBase.scenario      = 'InF-SH';
chDistanceBase.fcGHz         = 2.5;
chDistanceBase.hBS           = 8;
chDistanceBase.hUT           = 1.5;
chDistanceBase.enableLOS     = true;
chDistanceBase.enableShadow  = false;
chDistanceBase.enableRician  = true;
chDistanceBase.K_dB_LOS      = 9;
chDistanceBase.G_BS_dBi      = 8;
chDistanceBase.G_UE_dBi      = 3;

shared = struct();
shared.layers = layers;
shared.hw = hw;
shared.kappa = hw.kappa;
shared.digitalEnergyPerMAC = hw.e_digital;
shared.e2Bar = readout.e2_bar;
shared.e3Bar = readout.e3_bar;
shared.algConv = algConv;
shared.algFast = algFast;
shared.algTiming = algTiming;
shared.chLocalBase = chLocalBase;
shared.chDistanceBase = chDistanceBase;

end

function [Hcell, geom] = primary_generate_drop(Nt, K, L, ch)
sim = struct();
sim.Nt = Nt;
sim.K  = K;
% sim.L counts channel matrices. Fig. 4 uses one. For Fig. 5 each
% layer has a separate small-scale fading draw with shared geometry.
sim.L  = L;
sim.array = primary_factor_array(Nt);

chNow = ch;
if ~isfield(chNow,'d2D_vec') || isempty(chNow.d2D_vec)
    if ~isfield(chNow,'d2D_min') || ~isfield(chNow,'d2D_max')
        error('primary_generate_drop:MissingDistanceInfo', ...
            'Provide either d2D_vec or d2D_min/d2D_max.');
    end
    chNow.d2D_vec = chNow.d2D_min + (chNow.d2D_max - chNow.d2D_min) * rand(K,1);
end
if ~isfield(chNow,'azim_vec') || isempty(chNow.azim_vec)
    % Azimuth phi_k spans a full circle, represented here in [-pi,pi).
    chNow.azim_vec = -pi + 2*pi*rand(K,1);
end

[Hcell, geom] = gen_3gpp38901_channels(sim, chNow);
end

function arr = primary_factor_array(Nt)
Nx = floor(sqrt(Nt));
while Nx > 1 && mod(Nt, Nx) ~= 0
    Nx = Nx - 1;
end
Ny = Nt / Nx;
if Nx * Ny ~= Nt
    Nx = Nt;
    Ny = 1;
end
arr = struct('Nx',Nx,'Ny',Ny,'dH',0.5,'dV',0.5);
end

function p = primary_build_layer_problem(H, layer, hw, kappa, lambda, epsSpec, alg)
% Construct P1, Eq. (21), for one layer. In the timing sweep H is drawn
% inside the benchmark, which sets the trial's Nt-dependent power limit.
if nargin < 1 || isempty(H)
    K = 10;
    Nt = 256;
else
    [Nt, K] = size(H);
end
p = struct();
p.epsilon  = epsSpec;
p.Tw       = layer.Tw;
p.etaBS    = hw.etaBS;
p.Pw_ref   = hw.Pw_ref;
% C2 is implemented as ||f||^2 <= p.Pw_max = P_{w,max}/P_{w,0}.
p.Pw_max   = (hw.Pw_ant_max * Nt) / hw.Pw_ref;
p.a_max    = hw.a_max;
p.beta_max = hw.beta_max;
% The paper uses one kappa and one c^(ell), Eqs. (14) and (20).
% The solver accepts one value per client, so repeat each scalar K times.
p.kappa_k  = kappa * ones(K,1);
p.c_k      = primary_client_coeff(layer, hw, K);
p.u_min    = alg.u_min;
p.Tmax     = alg.Tmax;
p.tol      = alg.tol;
p.tolObj   = alg.tolObj;
p.tolAk    = alg.tolAk;
p.minIters = alg.minIters;
p.stopRule = alg.stopRule;
p.verbose  = alg.verbose;
p.lambda   = lambda;
end

function c_k = primary_client_coeff(layer, hw, K)
c_k = client_waveform_energy_coefficient(layer,hw)*ones(K,1);
end

function metrics = primary_solve_network(channels,shared,lambda,epsilon)
% For each layer, solve P1 via the reduced SCA update (Algorithm 1),
% then restore the constant readout costs omitted from the objective.
% compute_energy_layer returns (15)-(16), aggregate_energy_metrics (17)-(18).
energies = cell(size(shared.layers));
for ell = 1:numel(shared.layers)
    H = channels{ell};
    layer = shared.layers(ell);
    p = primary_build_layer_problem(H,layer,shared.hw,shared.kappa,lambda,epsilon,shared.algFast);
    p.allowApproximate = false;
    p.method = 'reduced';
    [f,beta,info] = solve_layer_mm_sca(H,p);
    assert(strcmpi(info.status,'solved') && all(isfinite(f)) && all(isfinite(beta)), ...
        'ARC:EnergySolve','Layer %d failed at lambda=%g, epsilon=%g: %s',ell,lambda,epsilon,info.status);
    energies{ell} = compute_energy_layer(f,beta,H,layer,shared.hw);
end
metrics = aggregate_energy_metrics(energies);
end
