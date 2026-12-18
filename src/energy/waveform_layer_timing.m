function layers = waveform_layer_timing(layers, cfg)
%WAVEFORM_LAYER_TIMING Compute T_w^(ell) in seconds before Eq. (15).
% Mprime is M', theta is vartheta and varpi is the cyclic prefix fraction.
% Integer IF bins give Mtilde=8 for the nominal width 1.33*6 in Table II.

Mtilde = ceil((1+cfg.theta)*cfg.Mprime);
Tsymbol = (1+cfg.varpi)*cfg.Lfft/cfg.B;
for ell = 1:numel(layers)
    M = layers(ell).M;
    N = layers(ell).N;
    P = layers(ell).P;
    Q = ceil(M/cfg.Mprime);
    symbolsPerBlock = ceil(N*Mtilde/cfg.Lfft);
    layers(ell).Q = Q;
    layers(ell).Mtilde = Mtilde;
    layers(ell).nSymbols = P*Q*symbolsPerBlock;
    layers(ell).Tw = layers(ell).nSymbols*Tsymbol;
end
end
