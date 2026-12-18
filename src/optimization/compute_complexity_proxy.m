function C = compute_complexity_proxy(Nt, K, r, Tmax)
%COMPUTE_COMPLEXITY_PROXY Leading per-layer cost terms of Section IV-C.
%   Nt = N_t BS antennas, K = number of clients, r = rank(H), and
%   Tmax = I_max SCA iterations. Each complex variable contributes two
%   real variables. The dimension changes from N_t to r in the QR basis.
%
%   C.full.perIter and C.reduced.perIter use the cubic interior-point
%   scaling in the paper. The reduced total also includes one QR step.
%   The ratio compares these dimension-based estimates over one layer.
%   Fig. 4(b) uses elapsed seconds from estimate_runtime_per_iteration.

Nt = double(Nt);
K  = double(K);
r  = double(r);
Tmax = double(Tmax);

C = struct();

C.full = struct();
C.full.perIter = (2*Nt + K)^3;
C.full.total   = Tmax * C.full.perIter;

C.reduced = struct();
C.reduced.qr     = Nt * (K^2);
C.reduced.perIter = (2*r + K)^3;
C.reduced.total   = C.reduced.qr + Tmax * C.reduced.perIter;

C.ratio_full_over_reduced = C.full.total / max(1, C.reduced.total);

end
