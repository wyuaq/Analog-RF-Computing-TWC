function [Hcell, geom] = gen_3gpp38901_channels(sim, ch)
%GEN_3GPP38901_CHANNELS Draw the downlink channel H = [h_1 ... h_K].
% In Sec. VI-A, h_k = sqrt(zeta_k) * h_breve_k. For draw j, Hcell{j}(:,k)
% is this N_t-by-1 column. Hcell{j}'*f gives all K beamforming gains g_k.
%
% sim.Nt and sim.K are N_t and K. Here sim.L counts small-scale fading
% draws sharing one geometry, LoS state and shadowing realization. In Fig. 5
% there is one draw per layer. Figs. 6 and 7 reuse one draw for all layers.
% To reproduce a drop, set the RNG seed in the calling experiment.
%
% Channel settings in Table II
%   ch.scenario                'InF-SH' for the paper
%   ch.fcGHz                   f_w in GHz
%   ch.hBS, ch.hUT             h_BS, h_client in m
%   ch.G_BS_dBi, ch.G_UE_dBi   G_BS, G_client in dBi (optional)
%   ch.K_dB_LOS                Rician factor K_R in dB
%   ch.d2D_vec, ch.azim_vec    optional K-vectors of d_2D,k (m) and phi_k (rad)
%   ch.d2D_min, ch.d2D_max     bounds for uniform distances if d2D_vec is absent
%   ch.enableLOS, ch.enableShadow, ch.enableRician select propagation effects.
%
% geom contains the sampled distances, angles, path losses and power gains.
% See also threegpp38901_pathloss, upa_steering_vector.

Nt = sim.Nt;
K  = sim.K;
L  = sim.L;

% Draw one horizontal distance and departure azimuth per client.

if isfield(ch,'d2D_vec') && ~isempty(ch.d2D_vec)
    d2D = ch.d2D_vec(:);
else
    if ~isfield(ch,'d2D_min') || ~isfield(ch,'d2D_max')
        error('gen_3gpp38901_channels:MissingDistances', 'Provide d2D_min/max or d2D_vec.');
    end
    d2D = ch.d2D_min + (ch.d2D_max - ch.d2D_min) * rand(K,1);
end

if numel(d2D) ~= K
    error('gen_3gpp38901_channels:BadDistanceSize', 'd2D must be Kx1.');
end

if isfield(ch,'azim_vec') && ~isempty(ch.azim_vec)
    azim = ch.azim_vec(:);
else
    azim = 2*pi*rand(K,1);
end

if numel(azim) ~= K
    error('gen_3gpp38901_channels:BadAzimSize', 'azim_vec must be Kx1.');
end

% Apply the antenna gains to the path loss returned in dB.

pl = threegpp38901_pathloss(d2D, ch.fcGHz, ch.hBS, ch.hUT, ch.scenario, ch.enableShadow, ch.enableLOS);

Gbs = 0; Gue = 0;
if isfield(ch,'G_BS_dBi') && ~isempty(ch.G_BS_dBi)
    Gbs = ch.G_BS_dBi;
end
if isfield(ch,'G_UE_dBi') && ~isempty(ch.G_UE_dBi)
    Gue = ch.G_UE_dBi;
end
PL_eff_dB = pl.PL_dB - (Gbs + Gue);

% gain_lin(k) is zeta_k. Channel amplitudes scale with its square root.
gain_lin = 10.^(-PL_eff_dB/10);        % power gain
gain_amp = sqrt(gain_lin);             % amplitude scaling

Hcell = cell(L,1);

% Choose a nearly square N_x-by-N_y UPA unless its dimensions are given.
if isfield(sim,'array') && isfield(sim.array,'Nx') && isfield(sim.array,'Ny') && ...
        ~isempty(sim.array.Nx) && ~isempty(sim.array.Ny)
    Nx = sim.array.Nx; Ny = sim.array.Ny;
else
    Nx = floor(sqrt(Nt));
    while Nx > 1 && mod(Nt, Nx) ~= 0
        Nx = Nx - 1;
    end
    Ny = Nt / Nx;
end
if Nx*Ny ~= Nt
    error('gen_3gpp38901_channels:BadUPADims', 'UPA dims must satisfy Nx*Ny=Nt.');
end

dH = 0.5; dV = 0.5;  % element spacing in wavelengths (default half-lambda)
if isfield(sim,'array')
    if isfield(sim.array,'dH') && ~isempty(sim.array.dH), dH = sim.array.dH; end
    if isfield(sim.array,'dV') && ~isempty(sim.array.dV), dV = sim.array.dV; end
end

% elev(k) is theta_k, the elevation from the BS to client k in radians.
elev = atan2((ch.hUT - ch.hBS), d2D);

% aLOS(:,k) is the steering vector a(theta_k,phi_k) in Sec. VI-A.
aLOS = zeros(Nt, K);
for k = 1:K
    aLOS(:,k) = upa_steering_vector(Nx, Ny, azim(k), elev(k), dH, dV);
end

% Klin is the linear Rician factor K_R. K counts the clients.
Klin = 10^(ch.K_dB_LOS/10);

for ell = 1:L
    H = zeros(Nt, K);
    for k = 1:K
        if pl.isLOS(k) && ch.enableRician
            % h_ss is h_breve_k in the Rician model. g_scatt is r_k.
            % phi0 is the common LoS phase varphi_k, independent of azim(k).
            g_scatt = (randn(Nt,1) + 1j*randn(Nt,1)) / sqrt(2);
            phi0 = 2*pi*rand; % common random phase on the LOS component
            h_ss = sqrt(Klin/(Klin+1))*(exp(1j*phi0)*aLOS(:,k)) + sqrt(1/(Klin+1))*g_scatt;
        else
            % Rayleigh fading
            h_ss = (randn(Nt,1) + 1j*randn(Nt,1)) / sqrt(2);
        end

        H(:,k) = gain_amp(k) * h_ss;
    end
    Hcell{ell} = H;
end

geom = struct();
geom.d2D    = pl.d2D_m;
geom.d3D    = pl.d3D_m;
geom.dBP    = pl.dBP_m;
geom.PL_dB  = pl.PL_dB;
geom.PL0_dB = pl.PL0_dB;
geom.SF_dB  = pl.SF_dB;
geom.pLOS   = pl.pLOS;
geom.isLOS  = pl.isLOS;
geom.gain_lin = gain_lin;
geom.azim   = azim;
geom.elev   = elev;
geom.Nx     = Nx;
geom.Ny     = Ny;
geom.G_BS_dBi = Gbs;
geom.G_UE_dBi = Gue;
geom.PL_eff_dB = PL_eff_dB;

end
