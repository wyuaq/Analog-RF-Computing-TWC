function coefficient = client_waveform_energy_coefficient(layer, hw)
%CLIENT_WAVEFORM_ENERGY_COEFFICIENT Return c^(ell) from Eq. (20) in joules.
% Multiplying by abs(beta(k))^2 gives client k's waveform energy in P1.
% Divide that product by 4*M*N*P only when reporting e1 in Eq. (15).
% Tw already includes P input vectors, Q row blocks and the cyclic prefix.
coefficient = layer.Tw*hw.Px_ref/hw.rho_radio;
end
