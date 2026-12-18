function a = upa_steering_vector(Nx, Ny, azim, elev, dH, dV)
%UPA_STEERING_VECTOR Unit-norm BS array response a(theta_k,phi_k) in Sec. VI-A.
% The arguments follow the code's azimuth-first order. azim is phi_k and
% elev is theta_k, both in radians. Positive elevation points upward from
% the horizontal x-y plane containing the array. dH and dV are the x and
% y element spacings in wavelengths, both 0.5 by default.
%
% The output a is an N_t-by-1 vector with N_t = Nx*Ny. Its phase varies
% across antennas. gen_3gpp38901_channels applies the common LoS phase
% varphi_k separately. The scalar a_k^(ell) in the mixer model denotes
% the effective gain after beamforming and clipping.

if nargin < 5 || isempty(dH)
    dH = 0.5; % half-wavelength spacing
end
if nargin < 6 || isempty(dV)
    dV = 0.5;
end

% Direction cosines (horizontal plane components)
ux = cos(elev) * cos(azim);
uy = cos(elev) * sin(azim);

mx = (0:Nx-1).';
my = (0:Ny-1).';

ax = exp(1j*2*pi*dH*mx*ux);
ay = exp(1j*2*pi*dV*my*uy);

% Stack Ny blocks of Nx elements so the x index changes fastest.
a = kron(ay, ax);

% Normalize to unit norm
a = a / max(norm(a), 1e-12);

end
