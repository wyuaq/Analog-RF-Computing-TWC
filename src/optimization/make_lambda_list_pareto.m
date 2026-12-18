function lamList = make_lambda_list_pareto(opts)
%MAKE_LAMBDA_LIST_PARETO Construct the P2 weight grid for Fig. 5(b).
%   lamList is a sorted column vector of distinct lambda values in [0,1].
%   In (24), lambda weights BS transmission energy and 1-lambda weights
%   the sum of client waveform energies. At lambda = 0 the BS power limit
%   still applies. Small positive weights can move the operating point
%   appreciably, so the grid is denser near this endpoint.
%
%   opts.lamMin, lamUltraMax, lamMicroMax and lamDenseMax delimit three
%   logarithmic intervals with nUltra, nMicro and nLog points. A linear
%   tail of nLin points reaches 1. Shared endpoints are included once.
%   run_uniform_precision_experiments sets the Fig. 5(b) grid explicitly.

if nargin < 1 || isempty(opts)
    opts = struct();
end

lamMin = 1e-16;
if isfield(opts,'lamMin') && ~isempty(opts.lamMin)
    lamMin = max(real(opts.lamMin), 0);
end

lamUltraMax = 1e-8;
if isfield(opts,'lamUltraMax') && ~isempty(opts.lamUltraMax)
    lamUltraMax = min(max(real(opts.lamUltraMax), 0), 1);
end

lamMicroMax = 1e-4;
if isfield(opts,'lamMicroMax') && ~isempty(opts.lamMicroMax)
    lamMicroMax = min(max(real(opts.lamMicroMax), 0), 1);
end

lamDenseMax = 1e-1;
if isfield(opts,'lamDenseMax') && ~isempty(opts.lamDenseMax)
    lamDenseMax = min(max(real(opts.lamDenseMax), 0), 1);
end

nUltra = 25;
if isfield(opts,'nUltra') && ~isempty(opts.nUltra)
    nUltra = max(0, round(real(opts.nUltra)));
end

nMicro = 25;
if isfield(opts,'nMicro') && ~isempty(opts.nMicro)
    nMicro = max(0, round(real(opts.nMicro)));
end

nLog = 25;
if isfield(opts,'nLog') && ~isempty(opts.nLog)
    nLog = max(0, round(real(opts.nLog)));
end

nLin = 15;
if isfield(opts,'nLin') && ~isempty(opts.nLin)
    nLin = max(0, round(real(opts.nLin)));
end

% Enforce ordering
lamUltraMax = max(lamUltraMax, lamMin);
lamMicroMax = max(lamMicroMax, lamUltraMax);
lamDenseMax = max(lamDenseMax, lamMicroMax);

lam = 0;  % always include 0 exactly

% Ultra-dense region
if lamMin > 0 && nUltra > 0
    lam = [lam; logspace(log10(lamMin), log10(lamUltraMax), nUltra).'];
elseif nUltra > 0
    t = linspace(0,1,nUltra).';
    lam = [lam; (t.^4) * lamUltraMax];
end

% Micro-dense region
if lamUltraMax > 0 && nMicro > 0
    lam = [lam; logspace(log10(lamUltraMax), log10(lamMicroMax), nMicro).'];
elseif nMicro > 0
    t = linspace(0,1,nMicro).';
    lam = [lam; lamUltraMax + (t.^3) * (lamMicroMax - lamUltraMax)];
end

% Dense log region
if lamMicroMax > 0 && nLog > 0
    lam = [lam; logspace(log10(lamMicroMax), log10(lamDenseMax), nLog).'];
elseif nLog > 0
    t = linspace(0,1,nLog).';
    lam = [lam; lamMicroMax + (t.^2) * (lamDenseMax - lamMicroMax)];
end

% Linear tail
if nLin > 0
    lam = [lam; linspace(lamDenseMax, 1, nLin).'];
end

lam = unique(lam(:));
lam = lam(lam >= 0 & lam <= 1);

if isempty(lam) || lam(end) < 1
    lam = [lam; 1];
end

lamList = lam(:);

end
