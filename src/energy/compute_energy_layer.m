function E = compute_energy_layer(f, beta, H, layer, hw)
%COMPUTE_ENERGY_LAYER Compute layer energies in Eqs. (15)–(16).
% H has one column per client. f is the BS beamformer and beta(k) is
% client k's scaling coefficient. E_* fields are joules, e1–e3 are J/MAC.

resources = layer_energy_resources(layer);
E.K = size(H,2);
E.macReal = resources.macReal;

% Eq. (15). Px is the RF-port power in watts. ADC and FFT costs are
% shared constants per client, independent of the beamformer.
Px = abs(beta(:)).^2 * hw.Px_ref;
E.E_rf = layer.Tw*Px/hw.rho_radio;
E.E_adc = resources.adcSamples*hw.e_adc;
E.E_fft = resources.fftRealMacs*hw.e_dig;
E.e1 = E.E_rf/E.macReal;
E.e2 = E.E_adc/E.macReal;
E.e3 = E.E_fft/E.macReal;

% Eq. (16). Pw_ref is P_{w,0} and Px_ref is P_{x,0}.
E.E_client = E.E_rf + E.E_adc + E.E_fft;
E.E_bs = (layer.Tw/hw.etaBS) * (hw.Pw_ref*norm(f)^2);
end
