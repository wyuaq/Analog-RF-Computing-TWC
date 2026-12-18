function X = read_idx_images(path)
%READ_IDX_IMAGES Read big-endian MNIST IDX images as doubles in [0,1].
% Returns columns-by-rows-by-1-by-n, preserving the raw IDX ordering
% used to train the supplied network. Reject truncated or non-image files.
fid = fopen(path,'rb');
assert(fid>0, 'Cannot open %s', path);
cleanup = onCleanup(@()fclose(fid));
magic = fread(fid,1,'int32','ieee-be');
assert(isequal(magic,2051),'ARC:IDXFormat','Expected an IDX image file: %s',path);
num = fread(fid,1,'int32','ieee-be');
rows = fread(fid,1,'int32','ieee-be');
cols = fread(fid,1,'int32','ieee-be');
X = fread(fid, rows*cols*num, 'uint8');
assert(numel(X)==rows*cols*num,'ARC:IDXSize','Truncated IDX file: %s',path);
X = reshape(X, [cols, rows, 1, num]);
X = double(X) / 255;
end

