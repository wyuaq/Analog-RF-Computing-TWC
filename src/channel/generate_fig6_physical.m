function physical = generate_fig6_physical(mode,calibrate)
%GENERATE_FIG6_PHYSICAL Generate the channel-dependent quantities for Fig. 6.
% Each draw of H is shared by all five layers. Offline calibration uses
% seeds 1:100 only when fitting new precision profiles. Evaluation always
% solves for new beams on disjoint held-out draws (seeds 101:110).
% The classifier uses all 18 uniform targets in both modes. Quick mode
% reduces the number of test drops and candidate beams per layer.

mode = validatestring(mode,{'quick','paper'});
assert(exist('cvx_begin','file')~=0,'ARC:MissingCVX','Fig. 6 physical designs require CVX.');
previous = rng; restore = onCleanup(@()rng(previous)); %#ok<NASGU>
trainingSeeds = 1:100;
heldoutSeeds = 101:110;
uniform = logspace(log10(.06),log10(.95),18);
probes = logspace(log10(.06),log10(.60),6);
if strcmp(mode,'quick')
    trainingSeeds = trainingSeeds(1);
    heldoutSeeds = heldoutSeeds(1:2);
    candidates = uniform([1 2 9 end]);
else
    candidates = uniform;
end
hw = arc_default_hardware();
timing = struct('B',hw.B,'Lfft',4096,'Mprime',hw.Mprime,'theta',hw.theta,'varpi',hw.varpi);
meta = lenet_meta_from_params([]);
layers = waveform_layer_timing(build_lenet_layer_table(meta),timing);
macs = lenet_total_macs(meta);
% sim.L counts channel draws per request. numel(layers) is the paper's L.
sim = struct('K',6,'Nt',256,'L',1,'array',struct('Nx',16,'Ny',16,'dH',.5,'dV',.5));
ch = struct('scenario','InF-SH','fcGHz',2.5,'hBS',8,'hUT',1.5, ...
    'd2D_min',10,'d2D_max',15,'enableLOS',true,'enableShadow',true, ...
    'enableRician',true,'K_dB_LOS',9,'G_BS_dBi',8,'G_UE_dBi',3);
workers = arc_solver_workers();
physical = struct('n_clients',sim.K,'real_mac_count',macs, ...
    'uniform',uniform,'test_uniform_eps',candidates,'tw',[layers.Tw], ...
    'px_ref',hw.Px_ref,'rho',hw.rho_radio,'beta_max',hw.beta_max);
if calibrate
    cost = zeros(numel(layers),numel(trainingSeeds));
    bounds = zeros(numel(trainingSeeds),2);
    % For lambda = 0, relaxing epsilon enlarges the feasible set and
    % decreases the RF cost for a fixed beam. Only the two endpoints of the
    % uniform sweep determine a training drop's energy interval. The first
    % endpoint is also the first probe. Keep all 18 test candidates below.
    levels = [probes uniform(end)];
    gamma = 1./probes(:).^2;
    parfor (j = 1:numel(trainingSeeds), workers)
        joules = solve_drop(trainingSeeds(j),sim,ch,layers,hw,levels)/(sim.K*macs);
        bounds(j,:) = sum(joules(:,[end 1]),1);
        % Fit each layer's energy against gamma through the origin using
        % all six probes, in units of J/MAC per unit precision.
        cost(:,j) = joules(:,1:end-1)*gamma/(gamma.'*gamma);
    end
    % Intersect the achievable ranges before selecting normalized budgets
    % Gamma_0/(K*macs), ordered from the highest budget to the lowest.
    low = max(bounds(:,1)); high = min(bounds(:,2));
    assert(low>0 && high>low && all(cost(:)>0),'ARC:EnergyRange','No common energy interval.');
    physical.costs_geomean = exp(mean(log(cost),2));
    physical.budgets = logspace(log10(high),log10(low),14).';
end

% Both policies select from the same held-out beam candidates. Store
% energy in joules until fig6_common_energy applies each target profile.
heldout = zeros(numel(heldoutSeeds),numel(layers),numel(candidates));
parfor (j = 1:numel(heldoutSeeds), workers)
    heldout(j,:,:) = solve_drop(heldoutSeeds(j),sim,ch,layers,hw,candidates);
end
physical.test_rf_layer_joules_all_clients = heldout;
end

function joules = solve_drop(seed,sim,ch,layers,hw,levels)
rng(seed,'twister');
draw = gen_3gpp38901_channels(sim,ch);
H = draw{1}; % The same quasi-static channel serves every layer in an image.
% The solver bounds ||f||^2, so p.Pw_max is P_w,max/P_w,0.
% At lambda = 0 all K clients have the same objective coefficient.
p = struct('method','reduced','lambda',0,'etaBS',hw.etaBS,'Pw_ref',hw.Pw_ref, ...
    'Pw_max',hw.Pw_ant_max*sim.Nt/hw.Pw_ref,'a_max',hw.a_max,'beta_max',hw.beta_max, ...
    'kappa_k',hw.kappa*ones(sim.K,1),'u_min',1e-8,'Tmax',30,'tol',1e-4, ...
    'precisionSweep',true,'verbose',false);
joules = zeros(numel(layers),numel(levels));
for ell = 1:numel(layers)
    p.Tw = layers(ell).Tw;
    % With lambda = 0 a positive common factor does not change the
    % beam design problem. Keep the numerical scaling of the Fig. 6
    % sweep for CVX. Actual RF joules below always use T_w in (15).
    L = layers(ell);
    scale = ((1+hw.theta)*(1+hw.varpi)/(4*hw.B)) * (1/hw.rho_radio) ...
        * (L.M*L.N*L.P) * hw.Px_ref;
    p.c_k = scale*ones(sim.K,1);
    for j = 1:numel(levels)
        p.epsilon = levels(j);
        [f,beta,info] = solve_layer_mm_sca(H,p);
        assert(strcmpi(info.status,'solved'),'ARC:Fig6Design', ...
            'Fig. 6 design failed (seed %d, layer %d, epsilon %.6g).',seed,ell,p.epsilon);
        e = compute_energy_layer(f,beta,H,layers(ell),hw);
        % Only the waveform term sum_k c^(ell)*|beta_k^(ell)|^2 enters
        % the precision budget. ADC and decoding costs are fixed here.
        joules(ell,j) = sum(e.E_rf);
    end
end
fprintf('[Fig. 6] seed %d, %d layer/precision designs\n',seed,numel(joules));
end
