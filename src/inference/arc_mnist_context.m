function context = arc_mnist_context(mode,panel,mnistDir,params)
%ARC_MNIST_CONTEXT Select MNIST images and calibrate the five MVM layers.
% panel selects the test split indices for fig5, fig6, fig7 or fig89.
% cm indexes calibration images and ids indexes evaluation images.
% Figs. 5 and 6 share calibration. Figs. 7-9 also share evaluation images.
% Quick runs keep the full Fig. 5–6 cohorts and shorten the robustness tests.

if nargin<1, mode='quick'; end
if nargin<2, panel='fig7'; end
mode=validatestring(mode,{'quick','paper'});
panel=validatestring(panel,{'fig5','fig6','fig7','fig89'});
paths=arc_paths();
if nargin<3 || isempty(mnistDir), mnistDir=paths.mnist; end
if nargin<4, params=arc_load_model(); end
cohorts=arc_cohorts();
if any(strcmp(panel,{'fig7','fig89'}))
    cm=cohorts.fig7cal; ids=cohorts.fig7index;
else
    cm=cohorts.fig5cal; ids=cohorts.([panel 'index']);
end
if strcmp(mode,'quick') && any(strcmp(panel,{'fig7','fig89'}))
    ids=ids(1:1200);
end
X=read_idx_images(fullfile(mnistDir,'t10k-images-idx3-ubyte'));
labels=read_idx_labels(fullfile(mnistDir,'t10k-labels-idx1-ubyte'));
% referencePower(ell) stores S_bar_ref^(ell) from Sec. III-A in Table I
% order: conv1, conv2, fc1, fc2, fc3. Only cm contributes to this estimate.
power=estimate_layer_signal_powers(X,params,cm);
context=struct('XEval',single(X(:,:,:,ids)),'YEval',double(labels(ids(:))), ...
    'referencePower',power,'calibrationIndices',double(cm(:)), ...
    'evaluationIndices',double(ids(:)),'nCalibration',numel(cm),'nEvaluation',numel(ids), ...
    'batchSize',100,'params',params);
end
