function paths = arc_paths()
%ARC_PATHS Project-relative locations; no user-specific paths are required.
% Set ARC_MNIST_DIR to reuse an existing directory of uncompressed MNIST IDX
% files. Otherwise, download_mnist writes them to data/mnist in this project.
paths.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
paths.data = fullfile(paths.root, 'data');
paths.results = fullfile(paths.root, 'results');
paths.model = fullfile(paths.data,'models','lenet_mnist_weights.mat');
paths.mnist = getenv('ARC_MNIST_DIR');
if isempty(paths.mnist)
    paths.mnist = fullfile(paths.data, 'mnist');
end
end
