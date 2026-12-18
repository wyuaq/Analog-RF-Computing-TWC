function [params,metaNet] = arc_load_model(file)
%ARC_LOAD_MODEL Load the supplied LeNet weights. Train once if missing.
% At each Table I layer, wr and wi hold the real and imaginary weights.
% Each bias vector stores the real half first. arc_pack_weights converts
% these complex parameters into real block matrices for batched inference.

paths = arc_paths();
if nargin < 1, file = paths.model; end
if ~isfile(file)
    download_mnist('all');
    folder = fileparts(file);
    if ~isempty(folder) && ~isfolder(folder), mkdir(folder); end
    train_complex_lenet(paths.mnist,file,5);
end
p = load(file);
names = {'conv1','conv2','fc1','fc2','fc3'};
for ell = 1:5
    r = p.(sprintf('wr%d',ell)); q = p.(sprintf('wi%d',ell));
    b = p.(sprintf('bias%d',ell)); n = numel(b)/2;
    params.(names{ell}) = struct('W',complex(r,q),'b',complex(b(1:n),b(n+1:end)));
end
metaNet = lenet_meta_from_params(params);
end
