function resources = layer_energy_resources(layer)
%LAYER_ENERGY_RESOURCES Count useful MACs, ADC samples and FFT operations.
% Each row block fits in one OFDM symbol in the paper experiments.

assert(layer.nSymbols == layer.P*layer.Q, 'ARC:ColumnTiling', ...
    'The readout model requires one OFDM symbol per row block.');
resources.macReal = 4*layer.M*layer.N*layer.P;

% Each readout includes I and Q for all bins, even on a partial last block.
% Dividing the sample count by 4*M*N*P gives Q*Mtilde/(2*M*N).
% For M=Q*M' and nominal Mtilde=(1+vartheta)*M', this is the simplified
% factor (1+vartheta)/(2*N) following Eq. (15).
resources.adcSamples = 2*layer.nSymbols*layer.Mtilde;
resources.fftRealMacs = resources.adcSamples*log2(layer.Mtilde);
end
