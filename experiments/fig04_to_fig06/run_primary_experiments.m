function run_primary_experiments(mode, outputDir, figureList)
%RUN_PRIMARY_EXPERIMENTS Run the selected panels of Figs. 4–6.
% Uniform precision covers Figs. 4 and 5. Both panels of Fig. 6 share
% the same channel designs, fitted precision targets and inference trials.

if nargin < 1 || isempty(mode), mode = 'quick'; end
mode = validatestring(mode, {'quick','paper'});
if nargin < 2 || isempty(outputDir)
    paths = arc_paths();
    outputDir = fullfile(paths.results, mode);
end
if nargin < 3 || isempty(figureList), figureList = 'all'; end
panels = normalize_panels(figureList);

% The uniform driver accepts local indices 1:4 in this order.
uniformPanels = {'4a','4b','5a','5b'};
selected = find(ismember(uniformPanels, panels));
if ~isempty(selected)
    run_uniform_precision_experiments(mode, outputDir, selected);
end
mixedPanels = panels(ismember(panels, {'6a','6b'}));
if ~isempty(mixedPanels)
    run_mixed_precision_experiments(mode, outputDir, mixedPanels);
end
fprintf('[Primary experiments] Saved selected figures to %s\n', outputDir);
end

function panels = normalize_panels(selection)
allPanels = {'4a','4b','5a','5b','6a','6b'};
if isnumeric(selection)
    if any(~ismember(selection(:), [4 5 6]))
        error('run_primary_experiments:Figures', 'Numeric figure groups must be 4, 5, or 6.');
    end
    panels = {};
    for number = unique(selection(:).')
        panels = [panels, {sprintf('%da',number), sprintf('%db',number)}]; %#ok<AGROW>
    end
else
    if ischar(selection), selection = {selection}; end
    if isstring(selection), selection = cellstr(selection); end
    if ~iscellstr(selection)
        error('run_primary_experiments:Figures', 'Use panel labels such as {''4a'',''6b''}.');
    end
    selection = cellfun(@lower, selection, 'UniformOutput', false);
    if isscalar(selection) && strcmp(selection{1}, 'all')
        panels = allPanels;
    else
        if any(~ismember(selection, allPanels))
            error('run_primary_experiments:Figures', 'Valid panel labels are 4a, 4b, 5a, 5b, 6a, and 6b.');
        end
        panels = allPanels(ismember(allPanels, selection));
    end
end
end
