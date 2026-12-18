function hw = arc_default_hardware()
%ARC_DEFAULT_HARDWARE Physical constants and nominal settings from Table II.
% Powers are watts, bandwidth is Hz, temperature is kelvin, and energies
% are joules. Power limits in Table II are rounded to the nearest dBm.
% Pw_ref and Px_ref correspond to P_{w,0} and P_{x,0} in the paper.
hw.B = 25e6;
hw.T0 = 300;
hw.kB = 1.38064852e-23;

% The paper's vartheta^(ell), M'^(ell) and varpi^(ell) are shared by
% all five layers. varpi is the cyclic prefix fraction, 0.125 here.
hw.theta = 0.33;
hw.Mprime = 6;
hw.varpi = 1/(hw.Mprime+2);

% e_adc is per real ADC sample. e_dig is the FFT decoding cost per MAC.
% The separate digital inference baseline e_digital is 3 pJ/MAC in Fig. 5.
hw.e_adc = 1e-12;
hw.e_dig = 1e-12;
hw.e_digital = 3e-12;
hw.rho_radio = 0.30;
% Convert the two 6 dB losses to linear power coefficients.
hw.rho_mixer = 10^(-6/10);
hw.rho_nf = 10^(-6/10);
hw.etaBS = 0.36;
hw.Pw_ref = 1e-3;
hw.Px_ref = 1e-3;

% P_{w,max} = Nt * Pw_ant_max. At Nt=256, 64 W is about 48 dBm.
% The solver divides this limit by Pw_ref to constrain ||f||^2 (C2).
hw.Pw_ant_max = 0.25;
% Convert the LO threshold and client power limit to amplitude bounds
% using Eq. (11) and C4 in P1, respectively.
hw.P_LO_th = 5e-4;
hw.a_max = sqrt(hw.P_LO_th/hw.Pw_ref);
hw.Px_max = 0.2;
hw.beta_max = sqrt(hw.Px_max/hw.Px_ref);

% Reference SNR constant in Eq. (14). The calibrated output power
% cancels because sigma_0^2 = S_ref/kappa in the baseband model.
hw.kappa = hw.rho_mixer*hw.rho_nf*hw.Pw_ref*hw.Px_ref / ...
    (hw.kB*hw.T0*hw.B);
end
