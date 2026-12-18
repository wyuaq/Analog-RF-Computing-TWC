function download_mnist(split)
%DOWNLOAD_MNIST Explicitly download MNIST to the configured dataset folder.
% download_mnist('test') gets only the two test files for classifier evaluation.
% download_mnist('all') gets both splits for training and evaluation.
% The dataset is obtained separately and is not included in this source tree.
if nargin < 1, split = 'test'; end
split = validatestring(split, {'test','all'});
paths = arc_paths();
if ~isfolder(paths.mnist), mkdir(paths.mnist); end
files = {'t10k-images-idx3-ubyte','t10k-labels-idx1-ubyte'};
if strcmp(split,'all')
    files = [{'train-images-idx3-ubyte','train-labels-idx1-ubyte'},files];
end
baseURL = 'https://storage.googleapis.com/cvdf-datasets/mnist/';
for i = 1:numel(files)
    file = fullfile(paths.mnist,files{i});
    isImage = contains(files{i},'images');
    if valid_idx(file,isImage), continue; end
    fprintf('Downloading %s ...\n',files{i});
    % Extract privately so an interrupted download cannot leave a partial
    % IDX file that a later call mistakes for a completed download.
    stagingDir = tempname(paths.mnist);
    mkdir(stagingDir);
    cleanup = onCleanup(@() rmdir(stagingDir,'s'));
    gzipFile = fullfile(stagingDir,[files{i} '.gz']);
    websave(gzipFile,[baseURL files{i} '.gz']);
    gunzip(gzipFile,stagingDir);
    extractedFile = fullfile(stagingDir,files{i});
    assert(valid_idx(extractedFile,isImage), 'ARC:InvalidMNISTDownload', ...
        'The downloaded IDX file is incomplete or invalid: %s',files{i});
    movefile(extractedFile,file,'f');
    clear cleanup;
end
fprintf('MNIST IDX files: %s\n',paths.mnist);
end

function valid = valid_idx(file,isImage)
% Verify the IDX header and byte count without loading the image tensor.
valid = false;
if ~isfile(file), return; end
fid = fopen(file,'r','ieee-be');
if fid < 0, return; end
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
header = fread(fid,2,'uint32');
if numel(header)~=2 || header(2)<1, return; end
info = dir(file);
if isImage && header(1)==2051
    shape = fread(fid,2,'uint32');
    valid = numel(shape)==2 && all(shape==28) && ...
        info.bytes==16+header(2)*prod(shape);
elseif ~isImage && header(1)==2049
    valid = info.bytes==8+header(2);
end
end
