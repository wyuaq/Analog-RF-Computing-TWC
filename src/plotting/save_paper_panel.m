function save_paper_panel(id,data,outDir,filename)
%SAVE_PAPER_PANEL Save one editable figure in the selected mode's folder.
if nargin < 4, filename = ['fig' id '.fig']; end
if ~isfolder(outDir), mkdir(outDir); end
fig = draw_paper_panel(id,data);
cleanup = onCleanup(@() close(fig));
% Apply the fixed paper dimensions after MATLAB creates the visible window.
fig.Visible = 'on';
drawnow;
fig.Resize = 'off';
fig.Position = [50 50 fig.PaperSize];
savefig(fig,fullfile(outDir,filename));
end
