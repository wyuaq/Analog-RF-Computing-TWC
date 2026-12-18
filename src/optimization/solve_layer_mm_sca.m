function [f_opt, beta_opt, info] = solve_layer_mm_sca(H, p)
%SOLVE_LAYER_MM_SCA Design one layer's BS beamformer and client scales.
%   [f_opt,beta_opt,info] = solve_layer_mm_sca(H,p) implements Algorithm 1.
%   H is N_t-by-K with H(:,k) = h_k. As in Section IV, the layer index
%   ell is implicit. A prime in MATLAB, e.g. H'*f, denotes Hermitian transpose.
%
%   P1 (21) -> P2 (24): eliminate beta_k using (22). Each SCA iteration
%   solves the convex approximation (27). On success the solver returns
%   f_opt (N_t-by-1) and beta_opt (K-by-1) with beta_k = u_k/(h_k^H f).
%   Check info.status before using either output. For the objective trace
%   in Fig. 4(a), info.objHist(1) is F at the feasible initialization.
%
%   p.method = 'reduced' (default) uses f = U*b from (29), with r = rank(H).
%   p.method = 'full' uses the N_t antenna coefficients directly. Projecting
%   f onto col(H) preserves all K gains and can only decrease its norm, so
%   the two problems have the same minimum value (Lemma 2).
%
%   See solve_layer_mm_sca_full for the fields of p and their units.

method = 'reduced';
if isfield(p,'method') && ~isempty(p.method)
    if isstring(p.method)
        method = lower(char(p.method));
    else
        method = lower(p.method);
    end
end

switch method
    case {'reduced','lowdim','subspace','qr'}
        [f_opt, beta_opt, info] = solve_layer_mm_sca_reduced(H, p);
    case {'full','original'}
        [f_opt, beta_opt, info] = solve_layer_mm_sca_full(H, p);
    otherwise
        error('solve_layer_mm_sca:BadMethod', 'Unknown p.method="%s". Use "reduced" or "full".', method);
end

end
