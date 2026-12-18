function pool = generate_csi_channel_pool(mode)
%GENERATE_CSI_CHANNEL_POOL Design the Fig. 7 beamformers and client scales.
% Each drop d has an estimated channel Hhat(:,:,d) shared by L layers.
% Algorithm 1 solves the layer problems using this estimate. The returned
% projections let run_csi_robustness evaluate many true channels with the
% same f^(ell) and beta_k^(ell). All channel data stay in memory.
%
% For K clients, D drops and R independent innovations per drop,
%   aHat(k,ell,d)            = hhat_k' * f^(ell)
%   aInnovation(k,r,ell,d)   = E(:,k)' * f^(ell) for innovation r
%   beta(k,ell,d)            = beta_k^(ell) designed on Hhat
% With the nominal small-signal constraint, aHat equals the estimated g_k.
% Paper mode uses D=10 and R=200, quick mode D=3 and R=80. Both use
% L=5, the trained classifier, MNIST test data and a configured CVX solver.

if nargin < 1 || isempty(mode), mode = 'quick'; end
mode = validatestring(mode, {'quick','paper'});
assert(exist('cvx_begin','file')~=0, 'ARC:MissingCVX', ...
    'Building CSI designs requires CVX and a configured convex solver.');
previousRNG = rng; restoreRNG = onCleanup(@()rng(previousRNG));

hw = arc_default_hardware();
context = arc_mnist_context(mode);
metaNet = lenet_meta_from_params(context.params);
cfg = struct('seed',260903,'innovationSeed',260904,'selectionSeed',260905, ...
    'noiseSeed',500014,'nDrops',10,'nInnovations',200,'nLayers',5, ...
    'nImages',context.nEvaluation,'nCalibration',context.nCalibration, ...
    'batchSize',100,'epsilon',0.18,'lambda',0.5,'mode',mode);
if strcmp(mode,'quick'), cfg.nDrops = 3; cfg.nInnovations = 80; end
fprintf('[CSI generation] %s mode: %d layer solves; channels remain in memory.\n', ...
    mode,cfg.nDrops*cfg.nLayers);
sim = struct('Nt',256,'K',10,'L',1, ...
    'array',struct('Nx',16,'Ny',16,'dH',0.5,'dV',0.5));
% sim.L=1 means one physical channel draw is shared by all five NN layers.
channel = struct('scenario','InF-SH','fcGHz',2.5,'hBS',8,'hUT',1.5, ...
    'd2D_min',10,'d2D_max',15,'enableLOS',true,'enableShadow',true, ...
    'enableRician',true,'K_dB_LOS',9,'G_BS_dBi',8,'G_UE_dBi',3);
waveform = struct('B',hw.B,'Lfft',4096,'Mprime',hw.Mprime, ...
    'theta',hw.theta,'varpi',hw.varpi);
layers = waveform_layer_timing(build_lenet_layer_table(metaNet),waveform);
serialTiming = [layers.Tw].';
K = sim.K; L = numel(layers); D = cfg.nDrops; R = cfg.nInnovations;
assert(L==cfg.nLayers, 'ARC:CSILayers','The model must have five linear layers.');

rng(cfg.seed,'twister');
Hhat = complex(zeros(sim.Nt,K,D));
for drop = 1:D
    H = gen_3gpp38901_channels(sim,channel);
    Hhat(:,:,drop) = H{1};
end
f = complex(zeros(sim.Nt,L,D)); beta = complex(zeros(K,L,D));
kappa = zeros(K,L,D); aMax = kappa;
runtime_s = zeros(D,L); iterations = zeros(D,L);
for drop = 1:D
    for ell = 1:L
        layer = layers(ell);
        % p.Tw is T_w^(ell) in seconds. P_w,0 is factored out of C2,
        % so p.Pw_max limits ||f||^2 in units of the reference power.
        p = struct('epsilon',cfg.epsilon,'Tw',layer.Tw,'etaBS',hw.etaBS, ...
            'Pw_ref',hw.Pw_ref,'Pw_max',hw.Pw_ant_max*sim.Nt/hw.Pw_ref, ...
            'a_max',hw.a_max,'beta_max',hw.beta_max, ...
            'kappa_k',hw.kappa*ones(K,1),'u_min',1e-10, ...
            'Tmax',12,'tol',8e-4,'lambda',cfg.lambda,'phase1', ...
            struct('maxIters',15,'nStarts',4,'tolSlack',1e-5, ...
            'proxWeight',1e-5,'verbose',false));
        % p.c_k repeats the layer coefficient c^(ell) in Sec. III-C for
        % all clients. Each client spends c^(ell)*|beta_k^(ell)|^2 joules.
        coefficient = client_waveform_energy_coefficient(layer,hw);
        p.c_k = coefficient*ones(K,1);
        rng(cfg.seed+100*drop+ell,'twister'); timer = tic;
        [beam,clientScale,info] = solve_layer_mm_sca(Hhat(:,:,drop),p);
        runtime_s(drop,ell) = toc(timer);
        assert(strcmpi(info.status,'solved'), 'ARC:CSIUnsolved', ...
            'CSI design for channel %d, layer %d failed: %s.',drop,ell,info.status);
        f(:,ell,drop) = beam; beta(:,ell,drop) = clientScale;
        kappa(:,ell,drop) = p.kappa_k; aMax(:,ell,drop) = p.a_max;
        iterations(drop,ell) = info.nIters;
        fprintf('[CSI pool] channel=%d/%d, layer=%d/%d, iterations=%d, %.1f s\n', ...
            drop,D,ell,L,info.nIters,runtime_s(drop,ell));
    end
end

% A projected channel has K rows and L columns. Real mixing coefficients
% let us form Htrue'*beams directly from Hhat'*beams and E'*beams for
% every eta_CSI without reconstructing Htrue.
rng(cfg.innovationSeed,'twister');
aHat = complex(zeros(K,L,D)); aInnovation = complex(zeros(K,R,L,D));
for drop = 1:D
    H = Hhat(:,:,drop); beams = f(:,:,drop);
    aHat(:,:,drop) = H'*beams;
    columnPower = sum(abs(H).^2,1).';
    for innovation = 1:R
        % Each complex entry starts with unit expected power. The scale
        % makes the expected squared norm of E(:,k) equal ||hhat_k||^2.
        E = (randn(sim.Nt,K)+1j*randn(sim.Nt,K))/sqrt(2);
        E = E.*sqrt(columnPower.'/sim.Nt);
        aInnovation(:,innovation,:,drop) = reshape(E'*beams,K,1,L);
    end
end
pool = struct('aHat',aHat,'aInnovation',aInnovation,'beta',beta, ...
    'kappa',kappa,'aMax',aMax,'referencePower',context.referencePower, ...
    'cfg',cfg,'sim',sim,'channel',channel,'designTiming_s',serialTiming, ...
    'designRuntime_s',runtime_s,'designIterations',iterations);
fprintf('[CSI generation] Completed %d layer designs; no channel files written.\n',D*L);
end
