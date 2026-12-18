function [rf,power] = run_rf_robustness(mode,panels)
%RUN_RF_ROBUSTNESS Paired inference for RF errors and power mismatch.
% panels selects Fig. '8', '9' or both ('89'). The two sweeps use the
% same images and noise, so identical root NMSEs share one prediction.
if nargin < 1 || isempty(mode), mode = 'quick'; end
mode = validatestring(mode, {'quick','paper'});
if nargin < 2, panels = '8'; end
epsilon = 0.18;
rf = []; power = [];

% Fig. 8 (Sec. VI-F). Thermal noise and RF residuals add in power.
% xi is the RMS magnitude of d_RF relative to the clean output.
xi = (0:0.05:0.20).';
effectiveRootNMSE = sqrt(epsilon^2 + xi.^2);

% Fig. 9 (Sec. VI-G). powerRatio is Sbar_k^(ell)/Sbar_ref^(ell).
% A margin m dB tightens NMSE_ref to epsilon^2 * 10^(-m/10).
% The numerical sweep includes a -6 dB stress point. Fig. 9 starts at -3 dB.
mismatch_dB = (-6:3:6).'; powerRatio = 10.^(mismatch_dB/10);
margin_dB = [0 3];
% Each row selects a power ratio, each column a margin. At -3 dB with
% a 3 dB margin the two factors cancel, restoring root NMSE epsilon.
rootNMSE = epsilon./sqrt(powerRatio*10.^(margin_dB/10));

% Round only for matching equivalent targets from different formulas.
targets = [];
if contains(panels,'8'), targets = effectiveRootNMSE; end
if contains(panels,'9'), targets = [targets; rootNMSE(:)]; end
levels = unique(round(targets,11));
[acc,stats] = arc_evaluate_precision(repmat(levels,1,5),mode,'fig89');

if contains(panels,'8')
    [accuracy,evaluation] = select_rows(effectiveRootNMSE,levels,acc,stats);
    summary = table(xi,effectiveRootNMSE,accuracy, ...
        evaluation.correctCount,evaluation.crossEntropy, ...
        'VariableNames',{'AggregateRF_EVM','EffectiveRootNMSE', ...
        'ClassificationAccuracy','CorrectCount','CrossEntropy'});
    rf = struct('mode',mode,'epsilon',epsilon,'xi',xi, ...
        'effectiveRootNMSE',effectiveRootNMSE,'accuracy',accuracy, ...
        'summary',summary,'evaluation',evaluation);
end
if contains(panels,'9')
    [accuracy,evaluation] = select_rows(rootNMSE,levels,acc,stats);
    nRatios = numel(powerRatio); nDesigns = numel(margin_dB);
    summary = table(repmat(mismatch_dB,nDesigns,1),repmat(powerRatio,nDesigns,1), ...
        repelem(margin_dB(:),nRatios),rootNMSE(:),accuracy(:), ...
        (rootNMSE(:)/epsilon).^2, ...
        'VariableNames',{'ActualToReferencePower_dB','ActualToReferencePowerRatio', ...
        'DesignMargin_dB','RealizedRootNMSE','ClassificationAccuracy','NMSEToTargetRatio'});
    power = struct('mode',mode,'epsilon',epsilon,'mismatch_dB',mismatch_dB, ...
        'powerRatio',powerRatio,'margin_dB',margin_dB,'rootNMSE',rootNMSE, ...
        'accuracy',accuracy,'summary',summary,'evaluation',evaluation);
end
end

function [accuracy,details] = select_rows(targets,levels,acc,details)
% Per-trial rows follow targets(:), in MATLAB column order.
[~,idx] = ismember(round(targets(:),11),levels);
accuracy = reshape(acc(idx),size(targets));
details.correctCount = details.correctCount(idx);
details.crossEntropy = details.crossEntropy(idx);
details.correct = details.correct(idx,:);
details.loss = details.loss(idx,:);
details.rootNMSE = targets(:);
end
