function curves = run_mixed_precision_experiments(mode,outputDir,panelList)
%RUN_MIXED_PRECISION_EXPERIMENTS Compare precision profiles in Fig. 6.
%   Load the offline profiles or fit one allocation per energy budget.
%   Evaluate both methods on the same held-out draws.
%
%   Section V uses lambda=0 and a shared target per layer. The network
%   weights stay fixed. The allocation changes epsilon^(ell) by updating
%   z^(ell) through the budget shares in Eqs. (37)-(39).
%   See also generate_fig6_physical, fit_complex_precision, fig6_common_energy.

if nargin<1 || isempty(mode), mode='quick'; end
mode=validatestring(mode,{'quick','paper'});
paths=arc_paths();
if nargin<2 || isempty(outputDir), outputDir=fullfile(paths.results,mode); end
if nargin<3 || isempty(panelList), panelList={'6a','6b'}; end
% The checkpoint stores 14 learned five-layer targets and their model key.
% It never replaces the held-out beam designs or the MNIST trials.
if ~isfile(paths.model), arc_load_model(); end
file=fullfile(paths.data,'models','fig6_precision.mat');
key=fig6_model_key(paths);
mixed=[];
if isfile(file)
    saved=load(file);
    if isequal(saved.key,key)
        mixed=saved.mixed;
        fprintf('[Fig. 6] Loaded the offline precision profiles.\n');
    end
end
physical=generate_fig6_physical(mode,isempty(mixed));
if isempty(mixed)
    download_mnist('all');
    mixed=fit_complex_precision(physical,mode);
    % A quick fit must never replace the full offline model.
    if strcmp(mode,'paper'), save(file,'mixed','key'); end
end

% Uniform rows repeat epsilon_sh in all five columns. Each mixed row
% contains one fitted epsilon^(ell) per layer at a given offline budget.
uniform=physical.uniform(:);
targets=[repmat(uniform,1,5);mixed];
[accuracy,evaluation]=arc_evaluate_precision(targets,mode,'fig6');
method=[repmat("uniform",numel(uniform),1);repmat("mixed",size(mixed,1),1)];

% profiles records the raw results of evaluating each precision vector.
% The eps1 through eps5 fields use the layer order in Table I.
profiles=table(method);
for ell=1:5, profiles.(sprintf('eps%d',ell))=targets(:,ell); end
profiles.accuracy=accuracy;
profiles.cross_entropy=evaluation.crossEntropy;

% The x-axis is realized e1_bar (J/MAC) on the held-out channels. A given
% fitting budget Gamma_0 can yield different realized costs on each draw.
% Match the two methods on the common energy interval before averaging.
curves=fig6_common_energy(profiles,physical);
if any(strcmp(panelList,'6a'))
    save_paper_panel('6a',curves,outputDir,'fig6a_mixed_cross_entropy.fig');
end
if any(strcmp(panelList,'6b'))
    save_paper_panel('6b',curves,outputDir,'fig6b_mixed_classification_accuracy.fig');
end
end
