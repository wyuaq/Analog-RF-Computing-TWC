function run_experiments(figureId, mode)
%RUN_EXPERIMENTS Run all simulations or select one figure or panel.
%   run_experiments                Figs. 4–10 in quick mode (default)
%   run_experiments('all','paper') Figs. 4–10 with the paper settings
%   run_experiments(4)             Both panels of Fig. 4 in quick mode
%   run_experiments('5a','paper')  Fig. 5(a) with the paper settings
% Figs. 4–6 use Algorithm 1. Figs. 7–9 vary the inference error.
% Fig. 10 isolates the energy of one MVM.

if nargin < 1 || isempty(figureId), figureId = 'all'; end
if nargin < 2 || isempty(mode), mode = 'quick'; end
mode = validatestring(mode, {'quick','paper'});
if isnumeric(figureId)
    validateattributes(figureId, {'numeric'}, {'scalar','integer','>=',4,'<=',10});
    figureId = num2str(figureId);
end
figureId = lower(char(string(figureId)));
validIds = {'4','4a','4b','5','5a','5b','6','6a','6b','7','8','9','89','10','all'};
assert(isrow(figureId) && any(strcmp(figureId,validIds)), ...
    'ARC:FigureId','Use ''all'', a figure number (4–10), or a panel such as ''4a''.');

root = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(root,'src')),genpath(fullfile(root,'experiments')), ...
    fullfile(root,'tools'));
if ~ismember(figureId,{'4','4a','4b','5b','10'})
    download_mnist('test');
end

if strcmp(figureId,'all')
    run_figure('4',mode);  % Measure runtime before starting workers.
    poolCleanup = start_workers(mode); %#ok<NASGU>
    run_figure('5',mode);
    run_figure('6',mode);
    clear poolCleanup
    run_figure('7',mode);
    run_figure('89',mode);  % Paired trials shared by Figs. 8 and 9.
    run_figure('10',mode);
else
    if ismember(figureId,{'5','5a','5b','6','6a','6b'})
        poolCleanup = start_workers(mode); %#ok<NASGU>
    end
    run_figure(figureId,mode);
end
end

function run_figure(figureId,mode)
paths = arc_paths();
outDir = fullfile(paths.results,mode);
switch figureId
    case {'4','5','6'}
        run_primary_experiments(mode, outDir, str2double(figureId));
        return;
    case {'4a','4b','5a','5b','6a','6b'}
        run_primary_experiments(mode, outDir, {figureId});
        return;
    case '7'
        result = run_csi_robustness(mode);
    case {'8','9','89'}
        [rf,power] = run_rf_robustness(mode,figureId);
        if ~isempty(rf), save_paper_panel('8',rf,outDir); end
        if ~isempty(power), save_paper_panel('9',power,outDir); end
        return;
    case '10'
        result = run_mvm_scaling(mode);
end

save_paper_panel(figureId,result,outDir);
end

function cleanup = start_workers(mode)
% CVX uses process-local state. Close only a pool started by this call.
cleanup = [];
if exist('gcp','file') && ...
        license('test','Distrib_Computing_Toolbox') && isempty(gcp('nocreate'))
    try
        cluster = parcluster('Processes');
        limit = 10;
        if strcmp(mode,'quick'), limit = 5; end
        pool = parpool(cluster,min(limit,cluster.NumWorkers));
        cleanup = onCleanup(@() delete(pool));
    catch err
        warning('ARC:Pool','Running serially. %s',err.message);
    end
end
end
