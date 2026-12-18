function result = run_mvm_scaling(mode)
%RUN_MVM_SCALING Compute the three client energy terms in Fig. 10 (Sec. VI-H).
% One column of X represents one complex M-by-N MVM with M = 6 and P = 1.
% cfg.nVectors counts independent samples for estimating NMSE. Energy per
% MVM is divided by 4*M*N MACs, independently of this sample count.
%
% Paper mode uses N = 2.^(4:12) and 2000 vectors per N. Quick mode uses
% 200 vectors per N. Both set |a| = 0.5 and epsilon = 0.18.

if nargin < 1 || isempty(mode), mode = 'quick'; end
mode = validatestring(mode, {'quick','paper'});
hw = arc_default_hardware();
cfg = struct('mode',mode,'seed',260906,'M',6,'Mprime',6,'Mtilde',8, ...
    'N',2.^(4:12),'nVectors',200,'batchSize',100,'epsilon',0.18, ...
    'gain',0.5,'B',hw.B,'fixedFFT',4096);
if strcmp(mode,'paper'), cfg.nVectors = 2000; end
% cfg.gain is |a|, fixed for this single-client study. Setting |beta| to
% u/|a| meets |a*beta| >= u at equality (Sec. III-C). Px_W is P_RF in W.
cfg.beta = 1/(sqrt(hw.kappa)*cfg.epsilon*cfg.gain);
cfg.Px_W = hw.Px_ref*cfg.beta^2;
nSizes = numel(cfg.N); e1 = zeros(nSizes,1); e2 = e1; e3 = e1;
measuredNMSE = e1; outputPower = e1; noisePower = e1; duration = e1;
adcFixedFFT = e1; fftFixedFFT = e1; fixedFFTDuration = e1;
previousRNG = rng; restoreRNG = onCleanup(@()rng(previousRNG));
rng(cfg.seed,'twister');
for index = 1:nSizes
    % Mprime = M = 6. Mtilde reserves eight IF bins including guards.
    % L_fft = 8*N fits one complete MVM per symbol. T_w and the MAC count
    % both grow with N, so e1 stays constant while e2 and e3 fall as 1/N.
    N = cfg.N(index); fftLength = cfg.Mtilde*N;
    timing = struct('B',hw.B,'Lfft',fftLength,'Mprime',cfg.Mprime, ...
        'theta',hw.theta,'varpi',hw.varpi);
    layer = waveform_layer_timing(struct('M',cfg.M,'N',N,'P',1),timing);
    duration(index) = layer.Tw;
    % Only client terms are needed. H=1 sets K=1 and f=0 leaves BS
    % energy unused. The chosen |a| already enters through cfg.beta.
    energy = compute_energy_layer(0,cfg.beta,1,layer,hw);
    e1(index) = energy.e1; e2(index) = energy.e2; e3(index) = energy.e3;
    % The extra fixed-4096 columns count tiled readouts for comparison.
    % Fig. 10 and the NMSE check below use only the adaptive FFT schedule.
    nTiles = ceil(N/(cfg.fixedFFT/cfg.Mtilde));
    adcFixedFFT(index) = nTiles*e2(index);
    fftFixedFFT(index) = nTiles*e3(index);
    fixedFFTDuration(index) = nTiles*(1+hw.varpi)*cfg.fixedFFT/hw.B;

    % Unit-norm rows and x ~ CN(0,I) give E[|y_m|^2]=1. Split epsilon^2
    % equally between the real and imaginary parts of the output error Z.
    W = (randn(cfg.M,N)+1j*randn(cfg.M,N))/sqrt(2);
    W = W./sqrt(sum(abs(W).^2,2));
    Y = zeros(cfg.M,cfg.nVectors); noisyY = Y;
    for first = 1:cfg.batchSize:cfg.nVectors
        indices = first:min(first+cfg.batchSize-1,cfg.nVectors);
        X = (randn(N,numel(indices))+1j*randn(N,numel(indices)))/sqrt(2);
        Y(:,indices) = W*X;
        Z = cfg.epsilon*(randn(cfg.M,numel(indices))+ ...
            1j*randn(cfg.M,numel(indices)))/sqrt(2);
        noisyY(:,indices) = Y(:,indices)+Z;
    end
    outputPower(index) = mean(abs(Y(:)).^2);
    noisePower(index) = mean(abs(noisyY(:)-Y(:)).^2);
    measuredNMSE(index) = noisePower(index)/outputPower(index);
    fprintf('[fig10] N=%d, measured NMSE=%.6f, client energy=%.6g pJ/MAC\n', ...
        N,measuredNMSE(index),(e1(index)+e2(index)+e3(index))*1e12);
end
% The summary reports pJ/MAC and microseconds. draw_paper_panel converts
% the energy columns back to J/MAC for the figure.
summary = table(cfg.N(:),cfg.Mtilde*cfg.N(:),duration*1e6, ...
    e1*1e12,e2*1e12,e3*1e12,(e1+e2+e3)*1e12,measuredNMSE, ...
    outputPower,noisePower,adcFixedFFT*1e12,fftFixedFFT*1e12, ...
    fixedFFTDuration*1e6,'VariableNames',{'N','AdaptiveFFTLength', ...
    'AdaptiveAirtime_us','E1_pJ_per_real_MAC','E2_pJ_per_real_MAC', ...
    'E3_pJ_per_real_MAC','UsefulTotal_pJ_per_real_MAC','MeasuredNMSE', ...
    'MeasuredOutputPower','MeasuredNoisePower','Fixed4096FFT_ADC_pJ_per_real_MAC', ...
    'Fixed4096FFT_OutputFFT_pJ_per_real_MAC','Fixed4096FFT_Airtime_us'});
result = struct('cfg',cfg,'hw',hw,'summary',summary, ...
    'digitalReference_J_per_real_MAC',hw.e_digital);
end
