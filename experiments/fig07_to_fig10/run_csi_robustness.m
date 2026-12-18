function result = run_csi_robustness(mode)
%RUN_CSI_ROBUSTNESS Evaluate Fig. 7 on the channel designs of Sec. VI-E.
% Paper mode uses 30 paired trials on 3000 images, quick mode uses 12 on 1200.
% Each design needs one CVX solve per layer. The designs and innovations
% stay in memory while each trial resamples assignments and output noise.
%
% etaCSI is the paper's normalized channel error eta_CSI. Conditional on
% Hhat, the zero-mean innovation E has the same expected power as Hhat.
% For eta = etaCSI, the model
%   Htrue = (1-eta/2)*Hhat + sqrt(eta-eta^2/4)*E
% gives E[||Htrue||_F^2] = ||Hhat||_F^2 and
% E[||Htrue-Hhat||_F^2] = eta*||Hhat||_F^2. This realizes the ratio of
% expectations in Sec. VI-E. CSIErrorNMSE in the summary stores eta_CSI.
%
% The design uses Hhat. The receiver refreshes its scalar equalizer from
% the actual gain on Htrue while the beamformer and client scales stay fixed.
% MeanAccuracy is the fraction of images classified correctly over all trials.

if nargin < 1 || isempty(mode), mode = 'quick'; end
mode = validatestring(mode, {'quick','paper'});
previousRNG = rng; restoreRNG = onCleanup(@()rng(previousRNG));
pool = generate_csi_channel_pool(mode);
% The first two dimensions follow client k and layer ell. D counts
% nominal channel designs, R counts independent innovations per design.
[K,L,D] = size(pool.beta); R = size(pool.aInnovation,2);
cfg = pool.cfg;
cfg.Nt = pool.sim.Nt;
cfg.nClients = K;
cfg.designSeed = cfg.seed;
cfg.etaCSI = 0:0.1:0.5;
cfg.nRepeats = 12;
if strcmp(mode,'paper'), cfg.nRepeats = 30; end
cfg.scenarioSeeds = cfg.selectionSeed + 1000*(0:cfg.nRepeats-1);
cfg.noiseSeeds = cfg.noiseSeed + (0:cfg.nRepeats-1);
perDrop = cfg.nImages/D;
assert(mod(perDrop,1)==0 && perDrop<=K*R, 'ARC:CSISelection', ...
    'Each nominal design needs an equal number of distinct assignments.');
dropIndex = repelem(1:D,perDrop);
nErrors = numel(cfg.etaCSI);
% Step 1. For each eta_CSI, compute the MVM error power relative to
% Sbar_ref^(ell) in Sec. III-A. Store one value per (k,r,ell,d).
nmsePool = zeros(K,R,L,D,nErrors);
poolMean = zeros(nErrors,1); poolP95 = poolMean;
gainExceedance = poolMean; maximumGain = poolMean;
for ix = 1:nErrors
    eta = cfg.etaCSI(ix);
    % gain is g_k^(ell) = h_true,k' * f^(ell). The small-signal model
    % uses a_k^(ell) = g_k^(ell) in the reference NMSE nu. Gain-limit
    % exceedances are counted separately below, without clipping gain.
    gain = (1-eta/2)*reshape(pool.aHat,K,1,L,D) + ...
        sqrt(eta-eta^2/4)*pool.aInnovation;
    nu = 1./(reshape(pool.kappa.*abs(pool.beta).^2,K,1,L,D).*abs(gain).^2);
    assert(all(isfinite(nu(:))) && all(nu(:)>0), 'ARC:CSINMSE', ...
        'The fixed channel pool produced nonfinite output NMSE.');
    nmsePool(:,:,:,:,ix) = nu;
    poolMean(ix) = mean(nu(:)); poolP95(ix) = local_percentile(nu(:),95);
    exceeded = abs(gain)>reshape(pool.aMax,K,1,L,D)*(1+1e-9);
    gainExceedance(ix) = mean(exceeded(:)); maximumGain(ix) = max(abs(gain(:)));
end

% Step 2. Assign each image one (client,innovation) pair within its drop.
% All five layers and all error levels use the same assignment in a trial.
assignedMeanNMSE = zeros(cfg.nRepeats,nErrors);
appliedNmse = zeros(cfg.nImages,L,nErrors,cfg.nRepeats,'single');
for trial = 1:cfg.nRepeats
    rng(cfg.scenarioSeeds(trial),'twister'); assignment = zeros(2,cfg.nImages);
    for drop = 1:D
        selected = randperm(K*R,perDrop);
        [clients,innovations] = ind2sub([K R],selected);
        images = (drop-1)*perDrop + (1:perDrop);
        assignment(:,images) = [clients;innovations];
    end
    % Linear indexing maps a K-by-R-by-L-by-D pool to L-by-image order.
    map = assignment(1,:) + K*(assignment(2,:)-1) + ...
        K*R*(0:L-1).' + K*R*L*(dropIndex-1);
    for ix = 1:nErrors
        nu = nmsePool(:,:,:,:,ix);
        imageNMSE = reshape(nu(map),L,cfg.nImages);
        appliedNmse(:,:,ix,trial)=single(imageNMSE.');
        assignedMeanNMSE(trial,ix) = mean(imageNMSE(:));
    end
end

% Step 3. appliedNmse supplies NMSE values, indexed by image, layer, CSI
% level and trial. It overrides the usual root-NMSE targets, so the ones
% array only specifies how many settings and layers to evaluate.
[~,evaluation]=arc_evaluate_precision(ones(nErrors,L),mode,'fig7',appliedNmse,cfg.nRepeats);
correctCounts=evaluation.correct.'; accuracy=correctCounts/cfg.nImages;
crossEntropy=evaluation.loss.';
% Rows now index trials. The first column is perfect CSI. Taking the
% difference within each trial preserves the paired design when computing
% the Monte Carlo standard error (MCSE) of the accuracy change.
paired = accuracy-accuracy(:,1);
summary = table(cfg.etaCSI(:),mean(accuracy,1).', ...
    std(accuracy,0,1).'/sqrt(cfg.nRepeats),sum(correctCounts,1).', ...
    repmat(cfg.nImages*cfg.nRepeats,nErrors,1),repmat(cfg.nRepeats,nErrors,1), ...
    mean(paired,1).',std(paired,0,1).'/sqrt(cfg.nRepeats),poolMean, ...
    mean(assignedMeanNMSE,1).',poolP95,gainExceedance,maximumGain, ...
    mean(crossEntropy,1).','VariableNames',{'CSIErrorNMSE','MeanAccuracy', ...
    'AccuracyMCSE','TotalCorrect','ClassificationRealizations','NRepeats', ...
    'MeanDifferenceFromPerfectCSI','PairedDifferenceMCSE','FixedPoolMeanReferenceNMSE', ...
    'MeanAssignedReferenceNMSE','FixedPoolP95ReferenceNMSE', ...
    'GainLimitExceedanceFraction','MaximumGain','MeanCrossEntropy'});
result = struct('cfg',cfg,'summary',summary,'accuracy',accuracy, ...
    'correctCounts',correctCounts,'crossEntropy',crossEntropy, ...
    'assignedMeanNMSE',assignedMeanNMSE, ...
    'referencePower',pool.referencePower(:),'designRuntime_s',pool.designRuntime_s, ...
    'designIterations',pool.designIterations,'channelConfiguration',pool.channel, ...
    'designTiming_s',pool.designTiming_s);
end

function q = local_percentile(values, percentile)
values = sort(values(:)); position = 1+(numel(values)-1)*percentile/100;
lo = floor(position); hi = ceil(position);
q = values(lo) + (position-lo)*(values(hi)-values(lo));
end
