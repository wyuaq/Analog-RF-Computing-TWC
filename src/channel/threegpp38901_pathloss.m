function out = threegpp38901_pathloss(d2D_m, fcGHz, hBS_m, hUT_m, scenario, enableShadow, enableLOS)
%THREEGPP38901_PATHLOSS Evaluate scenario loss and draw LOS/shadowing.
% Large-scale pathloss + LOS probability + (optional) shadow fading from
% 3GPP TR 38.901 (Release 16), Table 7.4.1-1 and Table 7.4.2-1.
%
% To follow Sec. VI-A, use scenario 'InF-SH'. For client k, d2D_m(k)
% is d_2D,k, fcGHz is f_w and hUT_m is h_client. The indoor model uses
% horizontal distance for the LoS probability and 3D distance for path loss.
% gen_3gpp38901_channels converts PL_dB to zeta_k after antenna gains.
%
% INPUTS:
%   d2D_m         : Kx1 or 1xK 2D BS-UE distances in meters.
%   fcGHz         : carrier frequency in GHz.
%   hBS_m, hUT_m  : BS/UE antenna heights in meters.
%   scenario      : 'UMi', 'UMa', or 'InF-*' (e.g., 'InF-SH').
%   enableShadow  : true/false. If true, add log-normal shadow fading.
%   enableLOS     : sample the LoS state when true, force NLoS when false.
%
% OUTPUT (struct 'out') fields:
%   out.PL_dB     : pathloss in dB (including shadowing if enabled)
%   out.PL0_dB    : deterministic pathloss (no shadow fading)
%   out.SF_dB     : shadow fading realization in dB (0 if disabled)
%   out.sigmaSF_dB: shadow fading std in dB
%   out.pLOS      : LOS probability
%   out.isLOS     : logical LOS indicator
%   out.d2D_m     : d2D input (clipped to >= 10 m outdoors, >= 1 m for InF)
%   out.d3D_m     : 3D distance
%   out.dBP_m     : outdoor LoS breakpoint, unused in InF-SH
%
% References:
%   3GPP TR 38.901 v16.1.0 (2020-11), Tables 7.4.1-1 and 7.4.2-1.

% Basic checks
if nargin < 7
    error('threegpp38901_pathloss:NotEnoughInputs', 'Need 7 inputs.');
end

d2D_m = d2D_m(:);
K = numel(d2D_m);

% Clip horizontal distances to the minimum supported by each scenario.
scUp = upper(strrep(scenario,' ',''));
isInF = strncmp(scUp,'INF',3);
if isInF
    d2D_m = max(d2D_m, 1);
else
    d2D_m = max(d2D_m, 10);
end

% 3D distance
d3D_m = sqrt(d2D_m.^2 + (hBS_m - hUT_m).^2);

% Breakpoint distance d'BP (Note 1 in Table 7.4.1-1)
% d'BP = 4 h'_BS h'_UT f_c / c, where effective heights h' are computed via
% h'_BS = hBS - hE, h'_UT = hUT - hE. For UMi, hE=1 m. For UMa, if hUT<=13 m,
% hE=1 m with probability 1.
c0 = 3e8;
fcHz = fcGHz * 1e9;

switch scUp
    case 'UMI'
        hE = 1.0;
    case 'UMA'
        % For hUT <= 13 m, TR 38.901 yields hE = 1 m w.p. 1.
        % We keep a lightweight implementation and set hE=1 m.
        hE = 1.0;
    otherwise
        % InF does not use the outdoor breakpoint formula; keep placeholders.
        hE = 1.0;
end

hBS_eff = hBS_m - hE;
hUT_eff = hUT_m - hE;
hUT_eff = max(hUT_eff, 0.1); % avoid degenerate values if user changes heights

dBP_m = (4 * hBS_eff * hUT_eff * fcHz) / c0;

% LOS probability (Table 7.4.2-1)
if isInF
    % Indoor Factory (InF) LOS probability (Table 7.4.2-1):
    %   P_LOS,subsce(d2D) = exp(-d2D / k_subsce)
    % with k_subsce depending on clutter parameters.
    %
    % We adopt the numerical clutter parameters used in TR 38.901 for
    % large-scale calibration (Table 7.8-7):
    %   low clutter density : r=0.2, h_c=2 m,  d_clutter=10 m
    %   high clutter density: r=0.6, h_c=6 m,  d_clutter=2 m
    % and map them to the InF variants (SL/DL/SH/DH).
    sc = strrep(scUp,'-',''); % e.g., 'INFSL'
    if strcmp(sc,'INF')
        sc = 'INFSH'; % safe default
    end
    tail2 = sc(max(1,end-1):end);
    if strcmp(tail2,'HH')
        pLOS = ones(K,1);
    else
        if strcmp(tail2,'DL') || strcmp(tail2,'DH')
            r = 0.6; d_clutter = 2;  h_c = 6;
        else
            r = 0.2; d_clutter = 10; h_c = 2;
        end
        % For InF-SH, r is r_clutter. The height factor below gives
        % k_subsce = k_InF-SH = 582.6 m with the paper's geometry.
        k0 = -d_clutter / log(max(1-r, 1e-6));
        if strcmp(tail2,'SH') || strcmp(tail2,'DH')
            denom = max(h_c - hUT_m, 0.1);
            k_subsce = k0 * max((hBS_m - hUT_m)/denom, 1);
        else
            k_subsce = k0;
        end
        pLOS = exp(-d2D_m ./ max(k_subsce, 1e-6));
    end
else
    switch scUp
        case 'UMI'
            pLOS = min(18./d2D_m, 1) .* (1 - exp(-d2D_m/36)) + exp(-d2D_m/36);
        case 'UMA'
            pLOS = min(18./d2D_m, 1) .* (1 - exp(-d2D_m/63)) + exp(-d2D_m/63);
        otherwise
            error('threegpp38901_pathloss:BadScenario', 'Unsupported scenario: %s', scenario);
    end
end

if enableLOS
    isLOS = rand(K,1) < pLOS;
else
    isLOS = false(K,1);
end

% Deterministic pathloss (Table 7.4.1-1)
PL_LOS  = zeros(K,1);
PL_NLOS = zeros(K,1);

switch scUp
    case 'UMI'
        % LOS (two-slope)
        idx1 = d2D_m <= dBP_m;
        idx2 = ~idx1;
        PL_LOS(idx1) = 32.4 + 21*log10(d3D_m(idx1)) + 20*log10(fcGHz);
        PL_LOS(idx2) = 32.4 + 40*log10(d3D_m(idx2)) + 20*log10(fcGHz) ...
            - 9.5*log10(dBP_m.^2 + (hBS_m - hUT_m).^2);

        % NLOS: max(LOS, NLOS')
        PLp = 22.4 + 35.3*log10(d3D_m) + 21.3*log10(fcGHz) - 0.3*(hUT_m - 1.5);
        PL_NLOS = max(PL_LOS, PLp);

        sigmaSF_LOS  = 4.0;
        sigmaSF_NLOS = 7.82;

    case 'UMA'
        % LOS (two-slope)
        idx1 = d2D_m <= dBP_m;
        idx2 = ~idx1;
        PL_LOS(idx1) = 28.0 + 22*log10(d3D_m(idx1)) + 20*log10(fcGHz);
        PL_LOS(idx2) = 28.0 + 40*log10(d3D_m(idx2)) + 20*log10(fcGHz) ...
            - 9.0*log10(dBP_m.^2 + (hBS_m - hUT_m).^2);

        % NLOS: max(LOS, NLOS')
        PLp = 13.54 + 39.08*log10(d3D_m) + 20*log10(fcGHz) - 0.6*(hUT_m - 1.5);
        PL_NLOS = max(PL_LOS, PLp);

        sigmaSF_LOS  = 4.0;
        sigmaSF_NLOS = 6.0;
    otherwise
        % -------------------- Indoor Factory (InF) ----------------------
        % Table 7.4.1-1, InF.
        if ~isInF
            error('threegpp38901_pathloss:BadScenario', 'Unsupported scenario: %s', scenario);
        end

        % LOS pathloss (valid for 1 <= d3D <= 600 m)
        PL_LOS = 31.84 + 21.50*log10(d3D_m) + 19.00*log10(fcGHz);
        sigmaSF_LOS = 4.0;

        sc = strrep(scUp,'-','');
        if strcmp(sc,'INF')
            sc = 'INFSH';
        end
        tail2 = sc(max(1,end-1):end);

        % NLOS candidate per variant
        if strcmp(tail2,'SL')
            PLp = 33.00 + 25.5*log10(d3D_m) + 20.0*log10(fcGHz);
            PL_NLOS = max(PLp, PL_LOS);
            sigmaSF_NLOS = 5.7;
        elseif strcmp(tail2,'DL')
            PL_DL = 18.60 + 35.7*log10(d3D_m) + 20.0*log10(fcGHz);
            PL_SL = 33.00 + 25.5*log10(d3D_m) + 20.0*log10(fcGHz);
            PL_NLOS = max(max(PL_DL, PL_LOS), PL_SL);
            sigmaSF_NLOS = 7.2;
        elseif strcmp(tail2,'SH')
            % Sec. VI-A takes the larger of the LoS loss and this NLoS
            % candidate. Both use d_3D,k in metres and f_w in GHz.
            PLp = 32.40 + 23.0*log10(d3D_m) + 20.0*log10(fcGHz);
            PL_NLOS = max(PLp, PL_LOS);
            sigmaSF_NLOS = 5.9;
        elseif strcmp(tail2,'DH')
            PLp = 33.63 + 21.9*log10(d3D_m) + 20.0*log10(fcGHz);
            PL_NLOS = max(PLp, PL_LOS);
            sigmaSF_NLOS = 4.0;
        elseif strcmp(tail2,'HH')
            % High Tx/Rx: LOS only (Table 7.4.2-1). We keep a consistent
            % placeholder for NLOS.
            PL_NLOS = PL_LOS;
            sigmaSF_NLOS = 4.0;
        else
            error('threegpp38901_pathloss:BadScenario', 'Unknown InF variant: %s', scenario);
        end
end

% Select LOS/NLOS pathloss for each user
PL0_dB = PL_NLOS;
PL0_dB(isLOS) = PL_LOS(isLOS);

% SF_k is Gaussian in dB, giving a log-normal multiplier in linear power.
sigmaSF_dB = sigmaSF_NLOS * ones(K,1);
sigmaSF_dB(isLOS) = sigmaSF_LOS;

if enableShadow
    SF_dB = sigmaSF_dB .* randn(K,1);
else
    SF_dB = zeros(K,1);
end

PL_dB = PL0_dB + SF_dB;

% Pack output
out = struct();
out.PL_dB      = PL_dB;
out.PL0_dB     = PL0_dB;
out.SF_dB      = SF_dB;
out.sigmaSF_dB = sigmaSF_dB;
out.pLOS       = pLOS;
out.isLOS      = isLOS;
out.d2D_m      = d2D_m;
out.d3D_m      = d3D_m;
out.dBP_m      = dBP_m;

end
